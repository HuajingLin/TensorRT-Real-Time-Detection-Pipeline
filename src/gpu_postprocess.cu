// gpu_postprocess.cu - YOLO output decode + confidence filter, one thread per anchor.
#include "gpu_postprocess.h"

namespace {

// Header in front of the detection list. 16 bytes keeps the Detection array
// aligned. Count and list live in ONE buffer so a single copy brings both back.
struct alignas(16) ListHeader {
    int count;
};

// Memory layout of the network output is [84][8400] ("channel-major").
// On the CPU that layout was bad: the class loop jumped 8400 floats per step.
// On the GPU it is ideal: at each step of the class loop, the 32 threads of a
// warp read 32 NEIGHBORING anchors, i.e. 32 consecutive floats -> one
// coalesced 128-byte memory transaction.
__global__ void decode_filter_kernel(const float* __restrict__ out, int num_classes, int num_anchors,
                                     float conf, float scale, float pad_x, float pad_y,
                                     float max_x, float max_y, ListHeader* header,
                                     Detection* list, int capacity) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= num_anchors) return;

    const float* scores = out + 4 * num_anchors + a;
    int best_c = 0;
    float best_s = scores[0];
    for (int c = 1; c < num_classes; ++c) {
        float s = scores[c * num_anchors];
        if (s > best_s) { best_s = s; best_c = c; }
    }
    if (best_s < conf) return;  // most threads end here

    float cx = out[a], cy = out[num_anchors + a];
    float w = out[2 * num_anchors + a], h = out[3 * num_anchors + a];
    Detection d;
    d.x1 = fminf(fmaxf((cx - 0.5f * w - pad_x) / scale, 0.f), max_x);
    d.y1 = fminf(fmaxf((cy - 0.5f * h - pad_y) / scale, 0.f), max_y);
    d.x2 = fminf(fmaxf((cx + 0.5f * w - pad_x) / scale, 0.f), max_x);
    d.y2 = fminf(fmaxf((cy + 0.5f * h - pad_y) / scale, 0.f), max_y);
    d.score = best_s;
    d.class_id = best_c;

    // Stream compaction: each survivor reserves a unique slot in the list.
    // atomicAdd returns the OLD value, so two threads never get the same index.
    // The order of the list is therefore random; NMS sorts by score anyway.
    int idx = atomicAdd(&header->count, 1);
    if (idx < capacity) list[idx] = d;
}

}  // namespace

GpuPostprocessor::GpuPostprocessor(int num_classes, int num_anchors, int capacity)
    : num_classes_(num_classes), num_anchors_(num_anchors),
      capacity_(capacity > 0 ? capacity : num_anchors) {
    buffer_bytes_ = sizeof(ListHeader) + sizeof(Detection) * capacity_;
    CUDA_CHECK(cudaMalloc(&d_buf_, buffer_bytes_));
    CUDA_CHECK(cudaMallocHost(&h_buf_, buffer_bytes_));
}

GpuPostprocessor::~GpuPostprocessor() {
    cudaFree(d_buf_);
    cudaFreeHost(h_buf_);
}

void GpuPostprocessor::enqueue(const float* d_output, const LetterboxInfo& lb, int orig_w, int orig_h,
                               float conf_threshold, cudaStream_t stream, cudaEvent_t after_filter) {
    auto* header = static_cast<ListHeader*>(d_buf_);
    auto* list = reinterpret_cast<Detection*>(header + 1);
    CUDA_CHECK(cudaMemsetAsync(header, 0, sizeof(ListHeader), stream));  // count = 0
    const int block = 256;
    const int grid = (num_anchors_ + block - 1) / block;
    decode_filter_kernel<<<grid, block, 0, stream>>>(d_output, num_classes_, num_anchors_, conf_threshold,
                                                     lb.scale, lb.pad_x, lb.pad_y, float(orig_w), float(orig_h),
                                                     header, list, capacity_);
    CUDA_CHECK(cudaGetLastError());
    if (after_filter) CUDA_CHECK(cudaEventRecord(after_filter, stream));
    // Simple choice: copy the whole list buffer (count + capacity slots).
    // At capacity 1024 (pipelines) that is ~25 KB, at 8400 (mAP evaluation)
    // ~200 KB, vs 2.8 MB before. An even smaller copy
    // would need the count first, which costs an extra GPU->CPU round trip.
    CUDA_CHECK(cudaMemcpyAsync(h_buf_, d_buf_, buffer_bytes_, cudaMemcpyDeviceToHost, stream));
}

std::vector<Detection> GpuPostprocessor::finish(const PostprocessConfig& cfg) {
    const auto* header = static_cast<const ListHeader*>(h_buf_);
    const auto* list = reinterpret_cast<const Detection*>(header + 1);
    last_candidates_ = header->count;
    const int n = header->count < capacity_ ? header->count : capacity_;
    std::vector<Detection> candidates(list, list + n);
    return finalize_candidates(std::move(candidates), cfg);
}
