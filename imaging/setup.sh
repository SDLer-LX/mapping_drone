#!/usr/bin/env bash
# One-time setup on a freshly flashed Jetson Orin Nano (JetPack 6): Docker with GPU
# access, plus Ultralytics' Jetson image (CUDA PyTorch + TensorRT already inside).
#   ./imaging/setup.sh
# Safe to re-run. Log out and back in afterwards so `docker` works without sudo.
set -euo pipefail
BASE=ultralytics/ultralytics:latest-jetson-jetpack6   # keep in sync with Dockerfile
IMAGE=mapping-drone-imaging                           # keep in sync with run.sh
HERE="$(cd "$(dirname "$0")" && pwd)"

# JetPack 6 = L4T R36. JetPack 5 (R35) needs the -jetpack5 image instead.
if ! grep -q "R36" /etc/nv_tegra_release; then
    echo "Expected JetPack 6 (L4T R36), found: $(head -1 /etc/nv_tegra_release)"
    exit 1
fi

# NVIDIA container runtime: lets containers use the GPU
sudo apt-get update
sudo apt-get install -y nvidia-container curl

if ! command -v docker >/dev/null; then
    curl -fsSL https://get.docker.com | sudo sh
fi
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl enable docker
sudo systemctl restart docker
sudo usermod -aG docker "$USER"

# Several GB: takes a while, especially on microSD
sudo docker pull "$BASE"
# Adds CuPy (for the CUDA kernel in gpu_preprocess.py) on top of the Ultralytics image
sudo docker build -t "$IMAGE" "$HERE"

sudo docker run --rm --runtime=nvidia "$IMAGE" python3 -c "
import torch, cupy
assert torch.cuda.is_available(), 'GPU not visible inside the container'
assert int(cupy.arange(4).sum()) == 6, 'CuPy cannot run on the GPU'
print('GPU OK:', torch.cuda.get_device_name(0))"

echo "Done. Log out and back in, then: ./imaging/run.sh"
