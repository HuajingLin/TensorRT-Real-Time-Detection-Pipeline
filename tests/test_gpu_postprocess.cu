// test_gpu_postprocess.cu - GPU filter + CPU NMS must equal the pure CPU path.
// Needs a GPU. Random network outputs, several thresholds, including conf 0.001.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "gpu_postprocess.h"
#include "postprocess.h"

static bool same_dets(std::vector<Detection> a, std::vector<Detection> b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        // Both lists are sorted by score; tolerance covers GPU fused multiply-add rounding.
        if (a[i].class_id != b[i].class_id || std::fabs(a[i].score - b[i].score) > 1e-6f) return false;
        if (std::fabs(a[i].x1 - b[i].x1) > 1e-2f || std::fabs(a[i].y1 - b[i].y1) > 1e-2f ||
            std::fabs(a[i].x2 - b[i].x2) > 1e-2f || std::fabs(a[i].y2 - b[i].y2) > 1e-2f)
            return false;
    }
    return true;
}

int main() {
    const int C = 80, N = 8400, W = 1280, H = 720;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> pos(0, 640), sz(4, 200), u(0, 1);
    std::vector<float> out((4 + C) * N);
    for (int a = 0; a < N; ++a) {
        out[0 * N + a] = pos(rng); out[1 * N + a] = pos(rng);
        out[2 * N + a] = sz(rng);  out[3 * N + a] = sz(rng);
        for (int c = 0; c < C; ++c) {
            float s = u(rng);
            out[(4 + c) * N + a] = s * s * s * s * s * s;  // mostly tiny, a few large scores
        }
    }
    float* d_out = nullptr;
    cudaMalloc(&d_out, out.size() * sizeof(float));
    cudaMemcpy(d_out, out.data(), out.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    LetterboxInfo lb = compute_letterbox(W, H, 640, 640);

    int failures = 0;
    GpuPostprocessor gp(C, N);  // capacity = all anchors
    for (float conf : {0.9f, 0.5f, 0.25f, 0.001f}) {
        PostprocessConfig cfg;
        cfg.conf_threshold = conf;
        auto cpu = postprocess_yolo(out.data(), C, N, lb, W, H, cfg);
        gp.enqueue(d_out, lb, W, H, conf, stream);
        cudaStreamSynchronize(stream);
        auto gpu = gp.finish(cfg);
        bool ok = same_dets(cpu, gpu);
        std::printf("%s conf %.3f: GPU candidates %d, CPU %zu dets, GPU %zu dets\n", ok ? "ok:  " : "FAIL:",
                    conf, gp.last_candidates(), cpu.size(), gpu.size());
        failures += !ok;
    }

    // Overflow handling: tiny capacity must not crash and must be reported.
    GpuPostprocessor small(C, N, 16);
    PostprocessConfig cfg;
    cfg.conf_threshold = 0.001f;
    small.enqueue(d_out, lb, W, H, cfg.conf_threshold, stream);
    cudaStreamSynchronize(stream);
    auto r = small.finish(cfg);
    bool ok = small.last_overflowed() && r.size() <= 16;
    std::printf("%s capacity 16 at conf 0.001: overflow reported, %zu dets\n", ok ? "ok:  " : "FAIL:", r.size());
    failures += !ok;

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { std::printf("FAIL: CUDA error %s\n", cudaGetErrorString(err)); ++failures; }
    std::printf(failures ? "\n%d test(s) FAILED\n" : "\nall tests passed\n", failures);
    cudaFree(d_out);
    cudaStreamDestroy(stream);
    return failures ? 1 : 0;
}
