import argparse
import glob
import os
import time
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO

from detection import (BATCH_SIZE, CLASS_GROUPS, CONFIDENCE, TARGET_CLASSES, TILE_SIZE, annotate,
                       class_ids_for, detect, parse_classes)

# Runs tiled bear detection on a photo or a folder of photos.
#   python3 detect_images.py /photos/flight_003
#   python3 detect_images.py photo.jpg --model /models/yolo11n.engine
#   python3 detect_images.py /photos/flight_003 --classes animals,person
# Annotated copies (full resolution) go to <folder>/annotated/.
# Default classes and confidence come from detection.py.


def find_images(path):
    if os.path.isfile(path):
        return [path]
    return sorted(f for f in glob.glob(os.path.join(path, "*"))
                  if f.lower().endswith((".jpg", ".jpeg", ".png")))


def per_class(counts):
    """Counter -> ' (bear 2, dog 1)', or '' when empty."""
    return f" ({', '.join(f'{n} {k}' for k, n in counts.most_common())})" if counts else ""


def main():
    parser = argparse.ArgumentParser(description="Run tiled detection on photos")
    parser.add_argument("path", help="a photo, or a folder of photos")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--gpu-preprocess", action="store_true",
                        help="prepare tiles with the CUDA kernel in gpu_preprocess.py (needs CuPy)")
    parser.add_argument("--tensorrt", action="store_true",
                        help="run the .engine with TensorRT directly instead of model.predict() "
                             "(trt_detector.py; tiles always prepared on the GPU)")
    parser.add_argument("--classes", default=",".join(TARGET_CLASSES),
                        help="what to look for: comma-separated names (e.g. bear,dog), groups "
                             f"({', '.join(CLASS_GROUPS)}), or 'all'. Default: {','.join(TARGET_CLASSES)}")
    args = parser.parse_args()
    targets = parse_classes(args.classes)

    images = find_images(args.path)
    if not images:
        print(f"No images found at {args.path}")
        return

    if args.tensorrt:
        from trt_detector import TensorRTDetector
        model = TensorRTDetector(args.model, TILE_SIZE, BATCH_SIZE)
        model.warmup()
    else:
        model = YOLO(args.model, task="detect")
        model.predict(np.zeros((TILE_SIZE, TILE_SIZE, 3), np.uint8), verbose=False)  # warm-up, so timings are fair
    class_ids = class_ids_for(model, targets)
    out_dir = os.path.join(os.path.dirname(images[0]), "annotated")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Looking for {targets or 'all classes'} in {len(images)} image(s), conf >= {CONFIDENCE}")

    timings_ms = []
    totals = Counter()
    for path in images:
        name = os.path.basename(path)
        image = cv2.imread(path)
        if image is None:
            print(f"{name}: could not read")
            continue

        t0 = time.perf_counter()
        boxes, scores, classes = detect(model, class_ids, image, gpu_preprocess=args.gpu_preprocess)
        timings_ms.append((time.perf_counter() - t0) * 1000)
        counts = Counter(model.names[int(c)] for c in classes)
        totals.update(counts)
        print(f"{name}: {len(boxes)} found{per_class(counts)}, {timings_ms[-1]:.0f} ms")

        out_path = os.path.join(out_dir, os.path.splitext(name)[0] + ".jpg")
        with open(out_path, "wb") as f:
            f.write(annotate(image, boxes, scores, classes, model.names, max_width=None))

    print(f"\nTotal: {sum(totals.values())} found{per_class(totals)}")
    print(f"Annotated copies in {out_dir}")
    if timings_ms:
        print(f"Time per photo: median {np.median(timings_ms):.0f} ms, "
              f"p95 {np.percentile(timings_ms, 95):.0f} ms")


if __name__ == "__main__":
    main()
