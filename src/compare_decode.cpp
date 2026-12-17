// compare_decode.cpp - Stage 4b check: does the NVDEC path feed the network the
// same picture as the CPU path?
//
// For the first N frames, decode each frame twice:
//   CPU:   OpenCV/FFmpeg software decode -> BGR -> preprocess_gpu
//   NVDEC: hardware decode -> NV12 on GPU -> preprocess_nv12_gpu
// then compare (1) the 640x640x3 network input tensors and (2) the detections.
//
// Small differences are expected: the CPU path's color conversion (swscale)
// uses fixed-point math and simpler chroma upsampling than our kernel.
// Large differences mean a bug: wrong color matrix, swapped planes, wrong pitch...
//
// Usage: compare_decode --engine E --input VIDEO [--frames 100]
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <string>
#include <vector>

#include "common.h"
#include "nvdec_reader.h"
#include "postprocess.h"
#include "preprocess.h"
#include "trt_detector.h"

int main(int argc, char** argv) {
    std::string engine, input;
    int frames = 100;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        if (k == "--engine") engine = argv[i + 1];
        else if (k == "--input") input = argv[i + 1];
        else if (k == "--frames") frames = std::atoi(argv[i + 1]);
    }
    if (engine.empty() || input.empty()) {
        std::fprintf(stderr, "usage: %s --engine E --input VIDEO [--frames N]\n", argv[0]);
        return 1;
    }

    TrtDetector det(engine);
    const int num_classes = det.num_channels_out() - 4;
    cv::VideoCapture cap(input);
    NvdecReader nv(input, 2);
    const int W = nv.width(), H = nv.height();
    if (!cap.isOpened() || W != static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH))) {
        std::fprintf(stderr, "cannot open %s with both decoders (or sizes differ)\n", input.c_str());
        return 1;
    }

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    uint8_t* d_bgr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bgr, size_t(W) * H * 3));
    const size_t n_in = det.input_count();
    float *d_a = nullptr, *d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, n_in * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, n_in * sizeof(float)));
    std::vector<float> a(n_in), b(n_in), out(det.output_count());
    const LetterboxInfo lb = compute_letterbox(W, H, det.input_w(), det.input_h());
    PostprocessConfig cfg;

    auto detect = [&](const float* d_input) {
        CUDA_CHECK(cudaMemcpyAsync(det.input_device(), d_input, n_in * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        det.infer_async(stream);
        CUDA_CHECK(cudaMemcpyAsync(out.data(), det.output_device(), out.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return postprocess_yolo(out.data(), num_classes, det.num_anchors(), lb, W, H, cfg);
    };

    cv::Mat bgr;
    GpuFrame f;
    double sum_abs = 0, max_abs = 0;
    long dets_cpu = 0, dets_nv = 0, matched = 0;
    int n = 0;
    for (; n < frames; ++n) {
        if (!cap.read(bgr) || !nv.read(f)) break;
        if (!bgr.isContinuous()) bgr = bgr.clone();
        if (n == 0)
            std::printf("NVDEC frame: pitch Y %d / UV %d bytes (width %d), color matrix %s, %s range\n",
                        f.y_pitch(), f.uv_pitch(), W, f.matrix() ? "BT.709" : "BT.601",
                        f.full_range() ? "full" : "limited");
        CUDA_CHECK(cudaMemcpyAsync(d_bgr, bgr.data, size_t(W) * H * 3, cudaMemcpyHostToDevice, stream));
        preprocess_gpu(d_bgr, W, H, d_a, det.input_w(), det.input_h(), lb, stream);
        preprocess_nv12_gpu(f.y(), f.y_pitch(), f.uv(), f.uv_pitch(), W, H, f.matrix(), f.full_range(), d_b,
                            det.input_w(), det.input_h(), lb, stream);
        CUDA_CHECK(cudaMemcpyAsync(a.data(), d_a, n_in * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(b.data(), d_b, n_in * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (size_t i = 0; i < n_in; ++i) {
            double d = std::fabs(a[i] - b[i]) * 255.0;  // in 0..255 pixel units
            sum_abs += d;
            if (d > max_abs) max_abs = d;
        }

        auto da = detect(d_a), db = detect(d_b);
        dets_cpu += static_cast<long>(da.size());
        dets_nv += static_cast<long>(db.size());
        for (const auto& x : da)
            for (const auto& y : db)
                if (x.class_id == y.class_id && iou(x, y) > 0.5f) { ++matched; break; }
    }
    if (n == 0) { std::fprintf(stderr, "no frames decoded\n"); return 1; }

    std::printf("\nframes compared: %d\n", n);
    std::printf("input tensor difference: mean %.2f, max %.1f  (pixel levels, 0..255)\n",
                sum_abs / (double(n) * n_in), max_abs);
    std::printf("detections: CPU decode %ld, NVDEC %ld, matched (same class, IoU > 0.5) %ld\n", dets_cpu,
                dets_nv, matched);
    std::printf("\nExpect: mean difference around 1-2 levels, nearly all detections matched.\n"
                "A mean above ~10 or few matches points to a color-conversion bug.\n");

    cudaFree(d_bgr);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaStreamDestroy(stream);
    return 0;
}
