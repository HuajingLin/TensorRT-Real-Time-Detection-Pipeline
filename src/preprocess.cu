// preprocess.cu - fused letterbox + color convert + normalize + HWC->CHW.
#include "preprocess.h"

namespace {

constexpr float kPadValue = 114.f / 255.f;  // Ultralytics default padding color

// One thread computes one OUTPUT pixel (all 3 channels).
// Thinking "per output pixel" is the standard pattern for resize kernels:
// every output is written exactly once, no races, no atomics.
__global__ void letterbox_kernel(const uint8_t* __restrict__ src, int src_w, int src_h,
                                 float* __restrict__ dst, int dst_w, int dst_h,
                                 float scale, float pad_x, float pad_y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    const int plane = dst_w * dst_h;  // size of one channel in CHW
    const int out_idx = y * dst_w + x;

    // Map output pixel center back into the source image.
    float sx = (x + 0.5f - pad_x) / scale - 0.5f;
    float sy = (y + 0.5f - pad_y) / scale - 0.5f;

    // Outside the resized image area -> padding.
    float new_w = src_w * scale, new_h = src_h * scale;
    if (x < pad_x || x >= pad_x + new_w || y < pad_y || y >= pad_y + new_h) {
        dst[0 * plane + out_idx] = kPadValue;
        dst[1 * plane + out_idx] = kPadValue;
        dst[2 * plane + out_idx] = kPadValue;
        return;
    }

    // Bilinear interpolation between the 4 nearest source pixels.
    sx = fminf(fmaxf(sx, 0.f), src_w - 1.f);
    sy = fminf(fmaxf(sy, 0.f), src_h - 1.f);
    int x0 = static_cast<int>(sx), y0 = static_cast<int>(sy);
    int x1 = min(x0 + 1, src_w - 1), y1 = min(y0 + 1, src_h - 1);
    float ax = sx - x0, ay = sy - y0;
    float w00 = (1 - ax) * (1 - ay), w01 = ax * (1 - ay);
    float w10 = (1 - ax) * ay,       w11 = ax * ay;

    const uint8_t* p00 = src + (y0 * src_w + x0) * 3;
    const uint8_t* p01 = src + (y0 * src_w + x1) * 3;
    const uint8_t* p10 = src + (y1 * src_w + x0) * 3;
    const uint8_t* p11 = src + (y1 * src_w + x1) * 3;

    // Source is BGR (c=0 is B). Output channel order is RGB, so
    // output channel k reads source channel (2 - k).
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        int c = 2 - k;
        float v = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
        dst[k * plane + out_idx] = v * (1.f / 255.f);
    }
}

}  // namespace

void preprocess_gpu(const uint8_t* d_src, int src_w, int src_h,
                    float* d_dst, int dst_w, int dst_h,
                    const LetterboxInfo& lb, cudaStream_t stream) {
    dim3 block(32, 8);  // 256 threads; 32 wide = one warp per row segment
    dim3 grid((dst_w + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);
    letterbox_kernel<<<grid, block, 0, stream>>>(d_src, src_w, src_h, d_dst, dst_w, dst_h,
                                                 lb.scale, lb.pad_x, lb.pad_y);
    CUDA_CHECK(cudaGetLastError());
}
