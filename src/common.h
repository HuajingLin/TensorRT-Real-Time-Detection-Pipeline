// common.h - shared types and error-check helpers.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <vector>

// Files that use CUDA_CHECK must include <cuda_runtime.h> first.
// (postprocess.cpp includes this header but stays CUDA-free, so it can be
// unit-tested on any machine.)

// Abort with file/line if a CUDA call fails. Every CUDA API call in this
// project goes through this macro so errors never pass silently.
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call,       \
                         __FILE__, __LINE__, cudaGetErrorString(err__));      \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

// How the original frame was fitted into the 640x640 network input.
// Needed to map boxes back to original-image coordinates.
struct LetterboxInfo {
    float scale = 1.f;  // network pixels per original pixel
    float pad_x = 0.f;  // left padding in network pixels
    float pad_y = 0.f;  // top padding in network pixels
};

// One detection in ORIGINAL image coordinates.
struct Detection {
    float x1, y1, x2, y2;
    float score;
    int class_id;
};

LetterboxInfo compute_letterbox(int src_w, int src_h, int dst_w, int dst_h);
