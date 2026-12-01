# imaging: bear detection on the Jetson

Tiled YOLO bear detection for the flight photos `trigger.py` saves, running on the Jetson Orin Nano with TensorRT. This is a trimmed copy of the `bear_detection` package from the `drones` repo, without the ROS nodes and the evaluation/scoring code.

| File | Does |
|---|---|
| `tiling.py` | Splits a ~6000 px photo into overlapping 640 px tiles and merges boxes across tile seams. |
| `detection.py` | Runs YOLO on the tiles. **Tuning lives here:** target classes, confidence, tile size, overlap, batch size. |
| `detect_images.py` | Runs detection on a photo or folder, prints timings, and writes annotated copies to `<folder>/annotated/`. |
| `gpu_preprocess.py` | Hand-written CUDA kernel (via CuPy) that prepares the tiles on the GPU instead of the CPU: crop, BGR→RGB, HWC→CHW, ÷255, FP16. |
| `trt_detector.py` | Runs the `.engine` with TensorRT directly instead of `model.predict()`: kernel → TensorRT → decode + NMS, all on the GPU. Same results as Ultralytics, less overhead. |
| `check_gpu.py` | Checks the kernel against a numpy reference (bit for bit), times it, and with `--photo` compares full detection: Ultralytics CPU prep vs GPU prep vs TensorRT direct. |
| `setup.sh` / `run.sh` / `Dockerfile` | Install Docker and build our image (Ultralytics' Jetson image + CuPy) once, then start the container. |

Don't use plain `yolo predict` on flight photos: it shrinks the whole frame to 640 px, so the bears disappear.

## Setup on the Jetson (JetPack 6)

Everything runs inside Ultralytics' Jetson Docker image, which already has the GPU builds of PyTorch and TensorRT. **Don't `pip install ultralytics` on the Jetson itself**: it pulls in a CPU-only PyTorch, and everything quietly runs on the CPU.

1. **Install (once).** From the repo root: `./imaging/setup.sh`. It should end with `GPU OK: Orin`. Log out and back in afterwards so `docker` works without `sudo`. The image is an ~8 GB download, so use the NVMe drive if possible.
2. **Full power (after every reboot).**
   ```bash
   sudo nvpmodel -m <id of MAXN>    # find the IDs with: grep -i POWER_MODEL /etc/nvpmodel.conf
   sudo jetson_clocks               # does not persist across reboots
   ```
3. **Build the TensorRT engine** (once per Jetson, and again after pulling a new image):
   ```bash
   ./imaging/run.sh bash -c "cd /models && yolo export model=yolo11n.pt format=engine half=True imgsz=640 batch=8 dynamic=True"
   ```
   `batch=8` must be at least `BATCH_SIZE` in `detection.py`. The engine only works on the Jetson and image version it was built with.

## Run

`/photos` inside the container is this repo's `output/photos`, so each flight is `/photos/flight_NNN`:
```bash
./imaging/run.sh python3 detect_images.py /photos/flight_003 --model /models/yolo11n.engine
```
`--classes` picks what to look for: names (`bear,dog`), groups from `CLASS_GROUPS` in `detection.py` (`animals`, `people`, `vehicles`), or `all`. Asking for more classes barely changes the time: the model scores all 80 COCO classes for every candidate anyway, and the list only filters the results.

Faster GPU paths: `--gpu-preprocess` prepares the tiles with the CUDA kernel, and `--tensorrt` (for `.engine` models) also skips `model.predict()` and runs TensorRT directly. Check them first with:
```bash
./imaging/run.sh python3 check_gpu.py --photo /photos/flight_003/shot_5.jpg --model /models/yolo11n.engine
```

Running `./imaging/run.sh` with no arguments opens a shell in the container. The container runs as root, so if the `annotated/` folders end up root-owned, run `sudo chown -R $USER output/photos`.

On a laptop, `pip install ultralytics` and run `python3 imaging/detect_images.py <photo or folder>` directly (it uses CPU or MPS).

**Time budget:** detection plus ~0.3 to 0.5 s to read the JPEG has to stay under the camera interval (~1.5 to 1.9 s per shot).

## Troubleshooting

| Problem | Likely cause |
|---|---|
| `GPU not visible inside the container` | NVIDIA runtime isn't configured. Re-run `setup.sh`, then `sudo systemctl restart docker`. |
| `permission denied ... docker.sock` | You haven't logged out and back in since running `setup.sh`. |
| Export gets `Killed` | Out of memory (the 8 GB is shared between CPU and GPU). Close the desktop with `sudo systemctl isolate multi-user.target` and try again. |
| Engine fails to load after an image update | The engine was built with an older TensorRT. Rebuild it (step 3). |

## Notes on the model

- **Tile sizing:** At 100 m with a 24 MP APS-C body and a 24 mm lens, the GSD is ~1.6 cm/px, so a bear is ~100 px across. `TILE_OVERLAP = 128` keeps every bear whole in at least one tile. If you fly higher or use a wider lens, bears get smaller and detection gets harder.
- **The default `yolo11n.pt` is COCO-trained.** COCO's `bear` class is photographed from ground level, so expect poor recall from straight overhead. The plan to fix this: collect overhead photos, pre-label them with an open-vocabulary detector (YOLO-World / NanoOWL, prompt "bear"), correct the labels by hand, then fine-tune with `yolo train data=bears.yaml model=yolo11n.pt imgsz=640`.
