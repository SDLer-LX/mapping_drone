"""
Checks and times the GPU paths: the CUDA tile kernel (gpu_preprocess.py) and calling
TensorRT directly (trt_detector.py). Run on the Jetson:
    ./imaging/run.sh python3 check_gpu.py
    ./imaging/run.sh python3 check_gpu.py --photo /photos/flight_003/shot_5.jpg \
        --model /models/yolo11n.engine

1. Correctness: the kernel's output must equal the numpy reference bit for bit.
2. Speed: kernel time per batch and the memory bandwidth it reaches, vs numpy on the CPU.
3. With --photo: detect_tiles() three ways - Ultralytics with CPU prep, Ultralytics with GPU
   prep, and TensorRT direct (.engine models only) - time per photo, and whether the boxes
   match the first.
"""
import argparse
import time

import cupy as cp
import numpy as np

from detection import BATCH_SIZE, TILE_OVERLAP, TILE_SIZE
from gpu_preprocess import preprocess_tiles, reference_tiles, upload
from tiling import tile_grid

# Orin Nano 8 GB: 68 GB/s (102 GB/s in the JetPack 6.2 "Super" power modes). 4 GB: 34 GB/s.
PEAK_GBPS = 68


def check_correctness():
    print("1. Correctness (kernel vs numpy reference, must be bit-identical)")
    rng = np.random.default_rng(0)
    cases = [
        ("full a6000 photo", 4000, 6000),
        ("odd size", 700, 1000),
        ("smaller than a tile (padding)", 500, 600),
    ]
    all_ok = True
    for name, h, w in cases:
        image = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        origins = tile_grid(w, h, TILE_SIZE, TILE_OVERLAP)
        image_gpu = upload(image)
        # first and last batch: covers the top-left corner and the tiles flush with the far edges
        for chunk in (origins[:BATCH_SIZE], origins[-BATCH_SIZE:]):
            got = preprocess_tiles(image_gpu, chunk, TILE_SIZE).get()
            want = reference_tiles(image, chunk, TILE_SIZE)
            ok = np.array_equal(got.view(np.uint16), want.view(np.uint16))   # compare bits
            all_ok &= ok
            detail = ""
            if not ok:
                diff = np.abs(got.astype(np.float32) - want.astype(np.float32))
                detail = f" - {np.count_nonzero(diff)} values differ, max diff {diff.max():.2e}"
            print(f"   {name:32s} {len(chunk)} tiles: {'OK' if ok else 'MISMATCH'}{detail}")
    return all_ok


def bench_kernel():
    print("\n2. Speed, one batch of tiles")
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (4000, 6000, 3), dtype=np.uint8)
    origins = tile_grid(6000, 4000, TILE_SIZE, TILE_OVERLAP)[:BATCH_SIZE]
    n = len(origins)
    image_gpu = upload(image)
    origins_gpu = cp.asarray(np.array(origins, np.int32))
    out = cp.empty((n, 3, TILE_SIZE, TILE_SIZE), cp.float16)

    for _ in range(3):      # warm-up (the first call also compiles the kernel)
        preprocess_tiles(image_gpu, origins_gpu, TILE_SIZE, out)
    reps = 100
    start, end = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(reps):
        preprocess_tiles(image_gpu, origins_gpu, TILE_SIZE, out)
    end.record()
    end.synchronize()
    gpu_ms = cp.cuda.get_elapsed_time(start, end) / reps

    bytes_moved = n * TILE_SIZE * TILE_SIZE * 3 * (1 + 2)   # read 1 byte, write 2 bytes per value
    gbps = bytes_moved / (gpu_ms / 1000) / 1e9
    print(f"   GPU kernel:  {gpu_ms:6.2f} ms   {gbps:5.1f} GB/s "
          f"= {100 * gbps / PEAK_GBPS:.0f}% of the {PEAK_GBPS} GB/s memory peak")

    t0 = time.perf_counter()
    cpu_reps = 5
    for _ in range(cpu_reps):
        reference_tiles(image, origins, TILE_SIZE)
    cpu_ms = (time.perf_counter() - t0) * 1000 / cpu_reps
    print(f"   numpy (CPU): {cpu_ms:6.2f} ms   ({cpu_ms / gpu_ms:.0f}x slower)")
    n_batches = -(-len(tile_grid(6000, 4000, TILE_SIZE, TILE_OVERLAP)) // BATCH_SIZE)
    print(f"   A full photo is {n_batches} batches: ~{n_batches * gpu_ms:.0f} ms GPU "
          f"vs ~{n_batches * cpu_ms:.0f} ms CPU")


def compare_detection(photo, model_path):
    import cv2
    from ultralytics import YOLO
    from detection import detect_tiles

    print(f"\n3. detect_tiles() on {photo}")
    image = cv2.imread(photo)
    if image is None:
        raise SystemExit(f"could not read {photo}")
    yolo = YOLO(model_path, task="detect")
    paths = [("Ultralytics, CPU prep", yolo, False),
             ("Ultralytics, GPU prep", yolo, True)]
    if model_path.endswith(".engine"):
        from trt_detector import TensorRTDetector
        paths.append(("TensorRT direct", TensorRTDetector(model_path, TILE_SIZE, BATCH_SIZE), False))
    else:
        print("   (TensorRT direct skipped: needs an .engine model)")

    # All classes at a low confidence, so there are plenty of boxes to compare
    # (a COCO model often finds no bears at all in an overhead photo).
    conf, classes = 0.1, None
    results, times = [], []
    for label, model, gpu in paths:
        detect_tiles(model, classes, image, conf, gpu_preprocess=gpu)    # warm-up
        runs = []
        for _ in range(5):
            t0 = time.perf_counter()
            out = detect_tiles(model, classes, image, conf, gpu_preprocess=gpu)
            runs.append((time.perf_counter() - t0) * 1000)
        results.append(out)
        times.append(float(np.median(runs)))
        print(f"   {label:22s} median {times[-1]:5.0f} ms per photo "
              f"({times[0] / times[-1]:.2f}x), {len(out[0])} boxes")

    print("   Compared with the first:")
    for (label, _, _), res in zip(paths[1:], results[1:]):
        print(f"   {label:22s} {compare_boxes(results[0], res, conf)}")


def compare_boxes(a, b, conf):
    (b0, s0, c0), (b1, s1, c1) = a, b
    if len(b0) != len(b1):
        return (f"box counts differ ({len(b0)} vs {len(b1)}): look for scores right at "
                f"conf={conf}, or boxes overlapping right at the NMS IoU")
    if not len(b0):
        return "no boxes to compare"
    o0, o1 = np.lexsort((b0[:, 1], b0[:, 0])), np.lexsort((b1[:, 1], b1[:, 0]))
    return (f"same {len(b0)} boxes: max coordinate diff {np.abs(b0[o0] - b1[o1]).max():.2f} px, "
            f"max score diff {np.abs(s0[o0] - s1[o1]).max():.4f}, "
            f"classes equal: {np.array_equal(c0[o0], c1[o1])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--photo", help="a flight photo, to compare full detection")
    parser.add_argument("--model", default="/models/yolo11n.engine")
    args = parser.parse_args()

    ok = check_correctness()
    if not ok:
        raise SystemExit("\nKernel output doesn't match the reference - fix that before timing.")
    bench_kernel()
    if args.photo:
        compare_detection(args.photo, args.model)


if __name__ == "__main__":
    main()
