#!/usr/bin/env bash
# Install TensorRT 10.x C++ dev packages + OpenCV on Google Colab.
#
# Why TensorRT 10 and not 11: TensorRT 11 removed the "weak typing" APIs this
# project uses (BuilderFlag::kFP16, the INT8 calibrator). We stay on 10.x for
# stages 1-3 and treat the move to 11.x as a later learning step.
#
# The script adapts to Colab's Ubuntu version and CUDA major version, and pins
# every TensorRT package to the same version.
set -euo pipefail

echo "== GPU and CUDA =="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
NVCC=/usr/local/cuda/bin/nvcc
$NVCC --version | tail -n 2
CUDA_MAJOR=$($NVCC --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
CUDA_MM=$($NVCC --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')   # e.g. 13.0
. /etc/os-release
UBU="ubuntu${VERSION_ID//./}"          # e.g. ubuntu2404
echo "CUDA major: $CUDA_MAJOR, OS: $UBU"

echo "== NVIDIA apt repo for $UBU =="
# Installing the keyring for the MATCHING Ubuntu release also repairs the
# repo if an earlier run installed the wrong one (ubuntu2204 on 24.04).
wget -q -O /tmp/cuda-keyring.deb \
  "https://developer.download.nvidia.com/compute/cuda/repos/${UBU}/x86_64/cuda-keyring_1.1-1_all.deb"
dpkg -i /tmp/cuda-keyring.deb >/dev/null
for f in /etc/apt/sources.list.d/cuda-ubuntu*-x86_64.list; do
  [[ "$f" == *"cuda-${UBU}-x86_64.list" ]] || { echo "removing stale $f"; rm -f "$f"; }
done
apt-get update -qq 2>&1 | grep -v -e '^W:' || true   # ignore unrelated PPA warnings

echo "== TensorRT 10.x for CUDA $CUDA_MAJOR =="
echo "available TensorRT 10 builds (newest first):"
apt-cache madison libnvinfer-dev | awk '{print $3}' | grep -E '^10\.' | sort -rV | head -n 5 || true
# Prefer a build for exactly this CUDA version (e.g. +cuda13.0), so TensorRT and
# the CUDA runtime on the machine match; otherwise take the newest for this major.
ALL=$(apt-cache madison libnvinfer-dev | awk '{print $3}' | grep -E '^10\.' || true)
VER=$(echo "$ALL" | grep "+cuda${CUDA_MM}\$" | sort -V | tail -n 1 || true)
[ -n "${VER:-}" ] || VER=$(echo "$ALL" | grep "+cuda${CUDA_MAJOR}\." | sort -V | tail -n 1 || true)
if [ -z "${VER:-}" ]; then
  echo "ERROR: no TensorRT 10 build for CUDA ${CUDA_MAJOR} in the repo. Paste this output to Claude."
  exit 1
fi
echo "installing TensorRT $VER"
apt-get install -y -qq --allow-downgrades \
  libnvinfer10="$VER" libnvinfer-dev="$VER" libnvinfer-headers-dev="$VER" \
  libnvonnxparsers10="$VER" libnvonnxparsers-dev="$VER"
apt-mark hold libnvinfer10 libnvinfer-dev libnvinfer-headers-dev \
  libnvonnxparsers10 libnvonnxparsers-dev >/dev/null   # stop apt from upgrading to 11

echo "== OpenCV =="
apt-get install -y -qq libopencv-dev

echo "== FFmpeg dev libraries (Stage 4b: NVDEC decoding) =="
apt-get install -y -qq libavformat-dev libavcodec-dev libavutil-dev pkg-config

echo "== done =="
ls /usr/include/x86_64-linux-gnu/NvInfer.h
grep -m1 'define NV_TENSORRT_MAJOR' /usr/include/x86_64-linux-gnu/NvInferVersion.h || true
