// gpu_postprocess.h - Stage 4a: decode + confidence filter on the GPU.
//
// CPU path (Stage 1-3):
//   copy 84 x 8400 floats (2.8 MB) to the CPU -> scan 672,000 scores on the CPU -> NMS
// GPU path (this file):
//   one thread per anchor finds its best class and filters by confidence ON THE GPU,
//   appends survivors to a compact list with atomicAdd -> copy only that list
//   (a few KB) -> NMS on the CPU over a handful of boxes.
//
// Why NMS stays on the CPU: after the confidence filter only tens of boxes are
// left (0.6 per frame on the street video). That is a few microseconds of CPU
// work; a GPU NMS kernel would cost more in launch overhead than it saves.
#pragma once

#include <cuda_runtime.h>

#include <vector>

#include "common.h"
#include "postprocess.h"

class GpuPostprocessor {
public:
    // capacity = max candidates the GPU may write per frame. Default (<= 0) uses
    // num_anchors, so the list can never overflow, even at conf 0.001.
    GpuPostprocessor(int num_classes, int num_anchors, int capacity = -1);
    ~GpuPostprocessor();
    GpuPostprocessor(const GpuPostprocessor&) = delete;
    GpuPostprocessor& operator=(const GpuPostprocessor&) = delete;

    // Enqueue on `stream`: reset counter, run the filter kernel, copy the
    // compact list into pinned host memory. Asynchronous.
    // If `after_filter` is given, it is recorded between the kernel and the copy,
    // so callers can time the two parts separately.
    void enqueue(const float* d_output, const LetterboxInfo& lb, int orig_w, int orig_h,
                 float conf_threshold, cudaStream_t stream, cudaEvent_t after_filter = nullptr);

    // Call AFTER the stream has finished (synchronize / event). Reads the copied
    // list and runs candidate cap + NMS on the CPU.
    std::vector<Detection> finish(const PostprocessConfig& cfg);

    int last_candidates() const { return last_candidates_; }  // survivors of the GPU filter
    bool last_overflowed() const { return last_candidates_ > capacity_; }
    size_t copy_bytes() const { return buffer_bytes_; }       // bytes copied back per frame

private:
    int num_classes_, num_anchors_, capacity_;
    size_t buffer_bytes_;
    void* d_buf_ = nullptr;  // [int count][pad][Detection x capacity]
    void* h_buf_ = nullptr;  // pinned mirror of d_buf_
    int last_candidates_ = 0;
};
