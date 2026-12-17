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

// ---- Stage 4b: NV12 input ---------------------------------------------------

struct YuvToRgb {
    float y_off, y_mul, c_mul;           // range expansion
    float rv, gu, gv, bu;                // matrix: R = Y + rv*V, G = Y + gu*U + gv*V, B = Y + bu*U
};

__device__ __forceinline__ float sample_y(const uint8_t* y, int pitch, int w, int h, float sx, float sy) {
    sx = fminf(fmaxf(sx, 0.f), w - 1.f);
    sy = fminf(fmaxf(sy, 0.f), h - 1.f);
    int x0 = static_cast<int>(sx), y0 = static_cast<int>(sy);
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float ax = sx - x0, ay = sy - y0;
    float top = y[y0 * pitch + x0] * (1 - ax) + y[y0 * pitch + x1] * ax;
    float bot = y[y1 * pitch + x0] * (1 - ax) + y[y1 * pitch + x1] * ax;
    return top * (1 - ay) + bot * ay;
}

// Chroma plane: (w/2) x (h/2) pairs of (U, V) bytes.
__device__ __forceinline__ void sample_uv(const uint8_t* uv, int pitch, int cw, int ch, float cx, float cy,
                                          float& u, float& v) {
    cx = fminf(fmaxf(cx, 0.f), cw - 1.f);
    cy = fminf(fmaxf(cy, 0.f), ch - 1.f);
    int x0 = static_cast<int>(cx), y0 = static_cast<int>(cy);
    int x1 = min(x0 + 1, cw - 1), y1 = min(y0 + 1, ch - 1);
    float ax = cx - x0, ay = cy - y0;
    const uint8_t* r0 = uv + y0 * pitch;
    const uint8_t* r1 = uv + y1 * pitch;
    u = (r0[2 * x0] * (1 - ax) + r0[2 * x1] * ax) * (1 - ay) + (r1[2 * x0] * (1 - ax) + r1[2 * x1] * ax) * ay;
    v = (r0[2 * x0 + 1] * (1 - ax) + r0[2 * x1 + 1] * ax) * (1 - ay) +
        (r1[2 * x0 + 1] * (1 - ax) + r1[2 * x1 + 1] * ax) * ay;
}

__global__ void letterbox_nv12_kernel(const uint8_t* __restrict__ yp, int y_pitch,
                                      const uint8_t* __restrict__ uvp, int uv_pitch, int src_w, int src_h,
                                      YuvToRgb k, float* __restrict__ dst, int dst_w, int dst_h,
                                      float scale, float pad_x, float pad_y) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;
    const int plane = dst_w * dst_h;
    const int out_idx = y * dst_w + x;

    float new_w = src_w * scale, new_h = src_h * scale;
    if (x < pad_x || x >= pad_x + new_w || y < pad_y || y >= pad_y + new_h) {
        dst[out_idx] = dst[plane + out_idx] = dst[2 * plane + out_idx] = kPadValue;
        return;
    }
    // Same mapping as the BGR kernel: output pixel center -> source pixel coordinates.
    float sx = (x + 0.5f - pad_x) / scale - 0.5f;
    float sy = (y + 0.5f - pad_y) / scale - 0.5f;

    float Y = sample_y(yp, y_pitch, src_w, src_h, sx, sy);
    // Chroma has half resolution: source pixel (sx, sy) sits at ((sx+0.5)/2 - 0.5)
    // in chroma coordinates (center-sited 2x2 blocks).
    float U, V;
    sample_uv(uvp, uv_pitch, src_w / 2, src_h / 2, (sx + 0.5f) * 0.5f - 0.5f, (sy + 0.5f) * 0.5f - 0.5f, U, V);

    float yf = (Y - k.y_off) * k.y_mul;
    float uf = (U - 128.f) * k.c_mul;
    float vf = (V - 128.f) * k.c_mul;
    float r = fminf(fmaxf(yf + k.rv * vf, 0.f), 255.f);
    float g = fminf(fmaxf(yf + k.gu * uf + k.gv * vf, 0.f), 255.f);
    float b = fminf(fmaxf(yf + k.bu * uf, 0.f), 255.f);
    // Network wants RGB order, 0..1, CHW.
    dst[out_idx] = r * (1.f / 255.f);
    dst[plane + out_idx] = g * (1.f / 255.f);
    dst[2 * plane + out_idx] = b * (1.f / 255.f);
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

void preprocess_nv12_gpu(const uint8_t* d_y, int y_pitch, const uint8_t* d_uv, int uv_pitch,
                         int src_w, int src_h, int matrix, bool full_range,
                         float* d_dst, int dst_w, int dst_h,
                         const LetterboxInfo& lb, cudaStream_t stream) {
    YuvToRgb k;
    // Range: limited (TV) range stores Y in 16..235 and U,V in 16..240.
    k.y_off = full_range ? 0.f : 16.f;
    k.y_mul = full_range ? 1.f : 255.f / 219.f;
    k.c_mul = full_range ? 1.f : 255.f / 224.f;
    if (matrix == 1) {  // BT.709
        k.rv = 1.5748f; k.gu = -0.187324f; k.gv = -0.468124f; k.bu = 1.8556f;
    } else {            // BT.601
        k.rv = 1.402f;  k.gu = -0.344136f; k.gv = -0.714136f; k.bu = 1.772f;
    }
    dim3 block(32, 8);
    dim3 grid((dst_w + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);
    letterbox_nv12_kernel<<<grid, block, 0, stream>>>(d_y, y_pitch, d_uv, uv_pitch, src_w, src_h, k, d_dst,
                                                      dst_w, dst_h, lb.scale, lb.pad_x, lb.pad_y);
    CUDA_CHECK(cudaGetLastError());
}
