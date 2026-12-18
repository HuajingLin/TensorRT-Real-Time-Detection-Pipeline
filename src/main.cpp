// main.cpp - stage-1 SERIAL detection pipeline with per-stage timing.
//
//   [decode] -> [H2D] -> [preprocess] -> [inference] -> [D2H] -> [postprocess] -> [draw+write]
//     CPU       copy        GPU             GPU          copy        CPU              CPU
//
// "Serial" means frame N+1 starts only after frame N is completely done.
// This is the baseline: latency per frame = sum of all stages.
// Stage 2 will overlap stages across frames to raise throughput.
//
// Usage:
//   det_pipeline --engine yolo11n_fp16.engine --input video.mp4
//                [--output out.mp4] [--csv timings.csv]
//                [--max-frames N] [--warmup 30] [--conf 0.25] [--gpu-post]
//
//   --nvdec    (Stage 4b): hardware decode with NVDEC straight into GPU memory
//              (NV12), fused NV12->RGB preprocess, no h2d copy of the frame.
//   --track    (Stage 4c): ByteTrack multi-object tracking; boxes get stable IDs.
//              Detection threshold drops to 0.1 so the tracker gets low-score boxes.
//   --gpu-post (Stage 4a): decode + confidence filter on the GPU, copy back only
//              the surviving boxes, NMS on the CPU. Default: everything on the CPU.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <memory>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <string>
#include <vector>

#include "common.h"
#include "byte_tracker.h"
#include "draw.h"
#ifdef HAVE_NVDEC
#include "nvdec_reader.h"
#endif
#include "gpu_postprocess.h"
#include "postprocess.h"
#include "preprocess.h"
#include "stage_timer.h"
#include "trt_detector.h"

struct Args {
    std::string engine, input, output, csv = "timings.csv";
    int max_frames = -1, warmup = 30;
    float conf = 0.25f;
    bool gpu_post = false;
    bool nvdec = false;
    bool track = false;
};

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (k == "--engine") a.engine = next();
        else if (k == "--input") a.input = next();
        else if (k == "--output") a.output = next();
        else if (k == "--csv") a.csv = next();
        else if (k == "--max-frames") a.max_frames = std::atoi(next().c_str());
        else if (k == "--warmup") a.warmup = std::atoi(next().c_str());
        else if (k == "--conf") a.conf = static_cast<float>(std::atof(next().c_str()));
        else if (k == "--gpu-post") a.gpu_post = true;
        else if (k == "--nvdec") a.nvdec = true;
        else if (k == "--track") a.track = true;
        else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); std::exit(1); }
    }
#ifndef HAVE_NVDEC
    if (a.nvdec) { std::fprintf(stderr, "--nvdec: built without FFmpeg dev libraries (see setup_colab.sh)\n"); std::exit(1); }
#endif
    if (a.engine.empty() || a.input.empty()) {
        std::fprintf(stderr, "usage: %s --engine E --input VIDEO [--output OUT.mp4] [--csv F] "
                             "[--max-frames N] [--warmup N] [--conf C] [--gpu-post] [--nvdec] [--track]\n", argv[0]);
        std::exit(1);
    }
    return a;
}

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);

    // ---- Setup (done once, not timed) ------------------------------------
    TrtDetector det(args.engine);
    const int num_classes = det.num_channels_out() - 4;

    // Frame source: OpenCV (CPU decode) or NVDEC (GPU decode). Both accept files and rtsp:// URLs.
    cv::VideoCapture cap;
#ifdef HAVE_NVDEC
    std::unique_ptr<NvdecReader> nvdec;
    GpuFrame gframe;  // current decoded frame (GPU memory)
    if (args.nvdec) nvdec = std::make_unique<NvdecReader>(args.input, 2);
#endif
    int W = 0, H = 0;
    double src_fps = 0;
    if (!args.nvdec) {
        cap.open(args.input);
        if (!cap.isOpened()) { std::fprintf(stderr, "cannot open %s\n", args.input.c_str()); return 1; }
        W = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        H = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
        src_fps = cap.get(cv::CAP_PROP_FPS);
    }
#ifdef HAVE_NVDEC
    else { W = nvdec->width(); H = nvdec->height(); src_fps = nvdec->fps(); }
#endif
    std::printf("input %dx%d @ %.1f fps, network %dx%d, %d classes\n", W, H, src_fps,
                det.input_w(), det.input_h(), num_classes);

    cv::VideoWriter writer;
    if (!args.output.empty())
        writer.open(args.output, cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                    src_fps > 0 ? src_fps : 30, cv::Size(W, H));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Device buffer for one raw BGR frame (uploaded each iteration).
    uint8_t* d_frame = nullptr;
    CUDA_CHECK(cudaMalloc(&d_frame, size_t(W) * H * 3));

    // Pinned (page-locked) host buffer for the network output. Pinned memory
    // lets the GPU DMA engine copy directly, which is faster than pageable memory.
    float* h_output = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_output, sizeof(float) * det.output_count()));

    // CUDA events mark points in the GPU stream; elapsed time between two
    // events = GPU time of the work in between. CPU timers can't measure
    // async GPU work correctly, because the CPU returns before the GPU finishes.
    cudaEvent_t ev[6];
    for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));

    const LetterboxInfo lb = compute_letterbox(W, H, det.input_w(), det.input_h());
    PostprocessConfig pp_cfg;
    pp_cfg.conf_threshold = args.conf;

    // Stage 4c: tracker. ByteTrack needs the LOW-score boxes too, so the detector
    // threshold drops to the tracker's low threshold.
    std::unique_ptr<ByteTracker> tracker;
    if (args.track) {
        ByteTrackConfig tc;
        tc.frame_rate = src_fps > 0 ? static_cast<float>(src_fps) : 30.f;
        tracker = std::make_unique<ByteTracker>(tc);
        pp_cfg.conf_threshold = std::min(pp_cfg.conf_threshold, tc.low_thresh);
        std::printf("tracking: ByteTrack, detector conf lowered to %.2f, high %.2f, buffer %d frames at %.0f fps\n",
                    pp_cfg.conf_threshold, tc.high_thresh, tc.track_buffer, tc.frame_rate);
    }
    size_t total_tracks = 0;
#ifdef HAVE_NVDEC
    std::vector<uint8_t> nv12_scratch;
#endif

    // Stage 4a: GPU filter. Capacity 1024 is far above what conf 0.25 produces.
    std::unique_ptr<GpuPostprocessor> gpu_post;
    if (args.gpu_post) {
        gpu_post = std::make_unique<GpuPostprocessor>(num_classes, det.num_anchors(), 1024);
        std::printf("postprocess: GPU filter + CPU NMS, copying %.1f KB per frame (was %.1f KB)\n",
                    gpu_post->copy_bytes() / 1024.0, sizeof(float) * det.output_count() / 1024.0);
    }
    int overflow_frames = 0;

    StageStats stats({"decode", "h2d", "preprocess", "inference", "gpu_filter", "d2h", "postprocess",
                      "track", "draw_write", "end_to_end"});

    // ---- Main loop ---------------------------------------------------------
    cv::Mat frame;
    int frame_idx = 0, measured = 0;
    double wall_start = 0;
    size_t total_dets = 0;

    while (args.max_frames < 0 || frame_idx < args.max_frames) {
        if (frame_idx == args.warmup) wall_start = now_ms();
        const double t0 = now_ms();

        // [1] decode: CPU path -> BGR pixels in CPU memory; NVDEC path -> NV12 in GPU memory
#ifdef HAVE_NVDEC
        if (nvdec) {
            if (!nvdec->read(gframe)) break;
        } else
#endif
        {
            if (!cap.read(frame)) break;
            if (!frame.isContinuous()) frame = frame.clone();
        }
        const double t1 = now_ms();

        // [2..5] GPU section, all enqueued on one stream, in order.
        CUDA_CHECK(cudaEventRecord(ev[0], stream));
#ifdef HAVE_NVDEC
        if (nvdec) {
            // [2] no h2d: the frame is already on the GPU (zero-length stage)
            CUDA_CHECK(cudaEventRecord(ev[1], stream));
            // [3] preprocess straight from the NVDEC surface: NV12 -> RGB + letterbox in one kernel
            preprocess_nv12_gpu(gframe.y(), gframe.y_pitch(), gframe.uv(), gframe.uv_pitch(), W, H,
                                gframe.matrix(), gframe.full_range(), det.input_device(), det.input_w(),
                                det.input_h(), lb, stream);
        } else
#endif
        {
            // [2] H2D: frame.data is pageable memory -> this copy is effectively synchronous.
            CUDA_CHECK(cudaMemcpyAsync(d_frame, frame.data, size_t(W) * H * 3, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaEventRecord(ev[1], stream));
            // [3] preprocess: one fused kernel writes straight into the TRT input buffer.
            preprocess_gpu(d_frame, W, H, det.input_device(), det.input_w(), det.input_h(), lb, stream);
        }
        CUDA_CHECK(cudaEventRecord(ev[2], stream));
        // [4] inference
        det.infer_async(stream);
        CUDA_CHECK(cudaEventRecord(ev[3], stream));
        if (gpu_post) {
            // [5a] GPU filter (ev3 -> ev4), [5b] D2H of the compact list (ev4 -> ev5)
            gpu_post->enqueue(det.output_device(), lb, W, H, pp_cfg.conf_threshold, stream, ev[4]);
        } else {
            CUDA_CHECK(cudaEventRecord(ev[4], stream));  // no GPU filter: zero-length stage
            // [5] D2H: 84 x 8400 floats = ~2.8 MB back to the CPU
            CUDA_CHECK(cudaMemcpyAsync(h_output, det.output_device(), sizeof(float) * det.output_count(),
                                       cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaEventRecord(ev[5], stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));  // CPU waits for the GPU here

        // [6] postprocess on CPU: full decode + NMS, or (GPU path) only NMS
        const double t2 = now_ms();
        std::vector<Detection> dets;
        if (gpu_post) {
            dets = gpu_post->finish(pp_cfg);
            if (gpu_post->last_overflowed()) ++overflow_frames;
        } else {
            dets = postprocess_yolo(h_output, num_classes, det.num_anchors(), lb, W, H, pp_cfg);
        }
        // [6b] tracking (CPU): detections -> tracks with stable IDs
        const double t3a = now_ms();
        std::vector<TrackedObject> tracks;
        if (tracker) tracks = tracker->update(dets);
        const double t3 = now_ms();

        // [7] draw + encode output video (optional; it is an "output sink" cost)
        if (writer.isOpened()) {
#ifdef HAVE_NVDEC
            if (nvdec) download_bgr(gframe, frame, nv12_scratch);  // frame is on the GPU: copy it back
#endif
            if (tracker) draw_tracks(frame, tracks);
            else draw(frame, dets);
            writer.write(frame);
        }
        const double t4 = now_ms();

        if (frame_idx >= args.warmup) {  // first frames are slow (CUDA lazy init, caches)
            float g[5];
            for (int k = 0; k < 5; ++k) CUDA_CHECK(cudaEventElapsedTime(&g[k], ev[k], ev[k + 1]));
            stats.add("decode", t1 - t0);
            stats.add("h2d", g[0]);
            stats.add("preprocess", g[1]);
            stats.add("inference", g[2]);
            if (gpu_post) stats.add("gpu_filter", g[3]);
            stats.add("d2h", g[4]);
            stats.add("postprocess", t3a - t2);
            if (tracker) stats.add("track", t3 - t3a);
            stats.add("draw_write", t4 - t3);
            stats.add("end_to_end", t4 - t0);
            ++measured;
            total_dets += dets.size();
            total_tracks += tracks.size();
        }
        ++frame_idx;
    }
    const double wall_s = (now_ms() - wall_start) / 1000.0;

    if (measured == 0) {
        std::fprintf(stderr, "no frames measured (video shorter than --warmup %d?)\n", args.warmup);
        return 1;
    }
    stats.print(measured, wall_s);
    std::printf("avg detections/frame: %.1f\n", double(total_dets) / measured);
    if (tracker)
        std::printf("tracking: avg %.1f confirmed tracks/frame, %d track IDs created in total\n",
                    double(total_tracks) / measured, tracker->total_ids());
    if (overflow_frames) std::printf("warning: GPU list overflowed on %d frames\n", overflow_frames);
    stats.write_csv(args.csv);
    std::printf("per-frame timings written to %s\n", args.csv.c_str());

    for (auto& e : ev) cudaEventDestroy(e);
    cudaFreeHost(h_output);
    cudaFree(d_frame);
    cudaStreamDestroy(stream);
    return 0;
}
