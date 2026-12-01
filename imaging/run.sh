#!/usr/bin/env bash
# Starts the Ultralytics container with the detector code, photos and models mounted.
#   ./imaging/run.sh              # shell inside the container
#   ./imaging/run.sh <command>    # run one command, e.g. python3 detect_images.py /photos/flight_003
# Inside: /work = imaging/, /photos = output/photos (trigger.py's flight folders),
# /models = ~/models (models and TensorRT engines live there so they survive the container).
set -euo pipefail
IMAGE=mapping-drone-imaging   # Ultralytics' image + CuPy, built by setup.sh from imaging/Dockerfile

HERE="$(cd "$(dirname "$0")" && pwd)"
PHOTOS="$(dirname "$HERE")/output/photos"
mkdir -p "$PHOTOS" ~/models
if [ $# -eq 0 ]; then
    set -- bash
fi

# CUPY_CACHE_DIR: keep compiled CUDA kernels in ~/models so they aren't recompiled every run
exec docker run -it --rm --runtime=nvidia --ipc=host \
    -v "$HERE":/work -v "$PHOTOS":/photos -v ~/models:/models -w /work \
    -e CUPY_CACHE_DIR=/models/cupy_cache \
    "$IMAGE" "$@"
