#!/usr/bin/env bash
# Install TensorRT C++ dev packages + OpenCV on Google Colab (Ubuntu 22.04, CUDA 12.x).
# This is the step most likely to need adjusting when Colab updates its image.
set -euo pipefail

echo "== GPU and CUDA =="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
/usr/local/cuda/bin/nvcc --version | tail -n 2

echo "== NVIDIA apt repo =="
if ! apt-cache policy 2>/dev/null | grep -q developer.download.nvidia.com; then
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
  dpkg -i cuda-keyring_1.1-1_all.deb
fi
apt-get update -qq

echo "== TensorRT (pick newest build for CUDA 12) =="
VER=$(apt-cache madison libnvinfer-dev | awk '{print $3}' | grep '+cuda12' | head -n 1)
if [ -z "$VER" ]; then echo "no TensorRT build for CUDA 12 found"; exit 1; fi
echo "TensorRT package version: $VER"
# All TensorRT packages must have the SAME version, so pin each one.
apt-get install -y -qq \
  libnvinfer10="$VER" libnvinfer-dev="$VER" libnvinfer-headers-dev="$VER" \
  libnvonnxparsers10="$VER" libnvonnxparsers-dev="$VER"

echo "== OpenCV =="
apt-get install -y -qq libopencv-dev

echo "== done =="
ls /usr/include/x86_64-linux-gnu/NvInfer.h
