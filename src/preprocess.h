// preprocess.h - GPU preprocessing for YOLO.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "common.h"

// One fused CUDA kernel doing all of:
//   letterbox resize (bilinear) + gray padding (114)
//   BGR -> RGB
//   uint8 [0,255] -> float [0,1]
//   HWC (OpenCV layout) -> CHW (network layout)
//
// d_src : device pointer, BGR uint8, size src_h * src_w * 3 (tightly packed)
// d_dst : device pointer, float, size 3 * dst_h * dst_w
void preprocess_gpu(const uint8_t* d_src, int src_w, int src_h,
                    float* d_dst, int dst_w, int dst_h,
                    const LetterboxInfo& lb, cudaStream_t stream);
