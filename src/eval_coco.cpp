// eval_coco.cpp - run an engine over a list of COCO images and write the
// detections in COCO results format, for scoring with pycocotools.
//
// Usage: eval_coco --engine E --list eval_list.txt --out dets.json
//                  [--conf 0.001] [--iou 0.7] [--max-det 300] [--limit N] [--gpu-post]
//
// --gpu-post runs the Stage 4a GPU filter. Its mAP must match the CPU path:
// that is how we verify the GPU code on 4500 real images.
//
// Why conf 0.001 and not 0.25: mAP averages precision over ALL recall levels.
// It needs low-score detections too, to trace the whole precision-recall
// curve. A 0.25 threshold cuts the curve off and under-reports mAP.
// (0.001 / iou 0.7 / max 300 match the Ultralytics validation settings.)
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <vector>

#include "coco_ids.h"
#include "common.h"
#include "gpu_postprocess.h"
#include "int8_calibrator.h"  // read_list
#include "postprocess.h"
#include "preprocess.h"
#include "stage_timer.h"
#include "trt_detector.h"

// "coco/val2017/000000000139.jpg" -> 139
static long image_id_from_path(const std::string& p) {
    size_t slash = p.find_last_of('/');
    std::string name = p.substr(slash == std::string::npos ? 0 : slash + 1);
    return std::atol(name.c_str());
}

int main(int argc, char** argv) {
    std::string engine_path, list_path, out_path = "dets.json";
    PostprocessConfig cfg;
    cfg.conf_threshold = 0.001f;
    cfg.iou_threshold = 0.7f;
    cfg.max_detections = 300;
    int limit = -1;
    bool use_gpu_post = false;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (k == "--engine") engine_path = next();
        else if (k == "--list") list_path = next();
        else if (k == "--out") out_path = next();
        else if (k == "--conf") cfg.conf_threshold = static_cast<float>(std::atof(next().c_str()));
        else if (k == "--iou") cfg.iou_threshold = static_cast<float>(std::atof(next().c_str()));
        else if (k == "--max-det") cfg.max_detections = std::atoi(next().c_str());
        else if (k == "--limit") limit = std::atoi(next().c_str());
        else if (k == "--gpu-post") use_gpu_post = true;
        else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); return 1; }
    }
    if (engine_path.empty() || list_path.empty()) {
        std::fprintf(stderr, "usage: %s --engine E --list LIST --out dets.json [--conf C] [--iou I] "
                             "[--max-det N] [--limit N]\n", argv[0]);
        return 1;
    }

    TrtDetector det(engine_path);
    const int num_classes = det.num_channels_out() - 4;
    if (num_classes != 80) std::fprintf(stderr, "warning: model has %d classes, COCO mapping expects 80\n", num_classes);
    std::vector<std::string> images = read_list(list_path, limit);
    std::printf("evaluating %zu images, conf %.3f, iou %.2f, max_det %d\n", images.size(),
                cfg.conf_threshold, cfg.iou_threshold, cfg.max_detections);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    float* h_output = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_output, sizeof(float) * det.output_count()));
    uint8_t* d_image = nullptr;
    size_t d_image_bytes = 0;
    // Capacity = all 8400 anchors: at conf 0.001 thousands of anchors survive.
    std::unique_ptr<GpuPostprocessor> gpu_post;
    if (use_gpu_post) gpu_post = std::make_unique<GpuPostprocessor>(num_classes, det.num_anchors());
    std::printf("postprocess: %s\n", use_gpu_post ? "GPU filter + CPU NMS" : "CPU");
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    FILE* out = std::fopen(out_path.c_str(), "w");
    if (!out) { std::fprintf(stderr, "cannot write %s\n", out_path.c_str()); return 1; }
    std::fprintf(out, "[");
    bool first = true;
    size_t n_dets = 0;
    int done = 0;
    double infer_ms_total = 0;

    for (const auto& path : images) {
        cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
        if (img.empty()) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); continue; }
        if (!img.isContinuous()) img = img.clone();
        const size_t bytes = img.total() * img.elemSize();
        if (bytes > d_image_bytes) {
            if (d_image) CUDA_CHECK(cudaFree(d_image));
            CUDA_CHECK(cudaMalloc(&d_image, bytes));
            d_image_bytes = bytes;
        }
        // Same preprocessing as the video pipeline: letterbox to 640x640.
        LetterboxInfo lb = compute_letterbox(img.cols, img.rows, det.input_w(), det.input_h());
        CUDA_CHECK(cudaMemcpyAsync(d_image, img.data, bytes, cudaMemcpyHostToDevice, stream));
        preprocess_gpu(d_image, img.cols, img.rows, det.input_device(), det.input_w(), det.input_h(), lb, stream);
        CUDA_CHECK(cudaEventRecord(e0, stream));
        det.infer_async(stream);
        CUDA_CHECK(cudaEventRecord(e1, stream));
        if (gpu_post)
            gpu_post->enqueue(det.output_device(), lb, img.cols, img.rows, cfg.conf_threshold, stream);
        else
            CUDA_CHECK(cudaMemcpyAsync(h_output, det.output_device(), sizeof(float) * det.output_count(),
                                       cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (done >= 10) infer_ms_total += ms;  // skip warm-up

        auto dets = gpu_post ? gpu_post->finish(cfg)
                             : postprocess_yolo(h_output, num_classes, det.num_anchors(), lb, img.cols, img.rows, cfg);
        const long image_id = image_id_from_path(path);
        for (const auto& d : dets) {
            // COCO bbox format is [x, y, width, height] in original pixels.
            std::fprintf(out, "%s{\"image_id\":%ld,\"category_id\":%d,\"bbox\":[%.2f,%.2f,%.2f,%.2f],\"score\":%.5f}",
                         first ? "" : ",\n", image_id, kCoco80to91[d.class_id % 80], d.x1, d.y1, d.x2 - d.x1,
                         d.y2 - d.y1, d.score);
            first = false;
        }
        n_dets += dets.size();
        if (++done % 500 == 0) std::printf("  %d / %zu\n", done, images.size());
    }
    std::fprintf(out, "]\n");
    std::fclose(out);

    std::printf("done: %d images, %zu detections -> %s\n", done, n_dets, out_path.c_str());
    if (done > 10) std::printf("mean inference time: %.3f ms\n", infer_ms_total / (done - 10));

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_image);
    cudaFreeHost(h_output);
    cudaStreamDestroy(stream);
    return 0;
}
