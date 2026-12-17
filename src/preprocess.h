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

// Stage 4b: same letterbox/normalize/CHW output, but the input is an NV12
// frame already in GPU memory (from NVDEC). Color conversion YUV -> RGB is
// fused into the same kernel, so the RGB image never exists as a separate buffer.
//
// matrix:     0 = BT.601 (SD video, and what OpenCV/swscale assume when the
//             stream has no tag), 1 = BT.709 (HD video)
// full_range: false = Y in 16..235, UV in 16..240 (normal for video)
void preprocess_nv12_gpu(const uint8_t* d_y, int y_pitch, const uint8_t* d_uv, int uv_pitch,
                         int src_w, int src_h, int matrix, bool full_range,
                         float* d_dst, int dst_w, int dst_h,
                         const LetterboxInfo& lb, cudaStream_t stream);
