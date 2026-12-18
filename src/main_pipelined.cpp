// main_pipelined.cpp - stage-2 PIPELINED detection: 4 threads, N slots, N CUDA streams.
//
//  [decode thread] -gpu_q-> [GPU thread] -post_q-> [post thread] -sink_q-> [sink thread]
//        ^                   enqueue only           wait on event          draw/write,
//        |                   (never waits)          + CPU postprocess      record timings
//        +------------------------- free_q (pool of slots) <---------------------+
//
// A "slot" holds everything one in-flight frame needs (pinned buffers, GPU
// buffers, CUDA stream, TensorRT context). N slots = at most N frames in flight.
//
// Usage: det_pipeline_mt --engine E --input VIDEO [--slots 4] [--output OUT.mp4]
//        [--csv F] [--timeline F] [--max-frames N] [--warmup 30] [--conf C] [--pace] [--gpu-post]
//   --pace  read frames at the video's own FPS, like a live camera, instead of
//           as fast as possible. Use it to measure latency under realistic load.
//   --nvdec     Stage 4b: NVDEC hardware decode into GPU memory, NV12 preprocess,
//           no pinned frame buffer and no h2d copy. (No --output in this mode.)
//   --blocking-sync  the post thread SLEEPS while waiting for the GPU instead of
//           spinning on a CPU core (cudaEventBlockingSync on the "frame done" event).
//   --track     Stage 4c: ByteTrack in the sink thread (frames arrive in order there).
//   --gpu-post  Stage 4a: confidence filter on the GPU, copy back only survivors.
//           In the stats, "d2h" then means GPU filter + the small copy.
#include <cuda_runtime.h>

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <string>
#include <thread>
#include <vector>

#include "blocking_queue.h"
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
    std::string engine, input, output, csv = "timings_mt.csv", timeline = "timeline_mt.csv";
    int slots = 4, max_frames = -1, warmup = 30;
    float conf = 0.25f;
    bool pace = false;
    bool gpu_post = false;
    bool nvdec = false;
    bool blocking_sync = false;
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
        else if (k == "--timeline") a.timeline = next();
        else if (k == "--slots") a.slots = std::atoi(next().c_str());
        else if (k == "--max-frames") a.max_frames = std::atoi(next().c_str());
        else if (k == "--warmup") a.warmup = std::atoi(next().c_str());
        else if (k == "--conf") a.conf = static_cast<float>(std::atof(next().c_str()));
        else if (k == "--pace") a.pace = true;
        else if (k == "--gpu-post") a.gpu_post = true;
        else if (k == "--nvdec") a.nvdec = true;
        else if (k == "--blocking-sync") a.blocking_sync = true;
        else if (k == "--track") a.track = true;
        else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); std::exit(1); }
    }
#ifndef HAVE_NVDEC
    if (a.nvdec) { std::fprintf(stderr, "--nvdec: built without FFmpeg dev libraries (see setup_colab.sh)\n"); std::exit(1); }
#endif
    if (a.engine.empty() || a.input.empty() || a.slots < 1) {
        std::fprintf(stderr, "usage: %s --engine E --input VIDEO [--slots N] [--output OUT.mp4] "
                             "[--csv F] [--timeline F] [--max-frames N] [--warmup N] [--conf C] [--pace] [--gpu-post] [--nvdec] [--blocking-sync] [--track]\n",
                     argv[0]);
        std::exit(1);
    }
    return a;
}

// Everything one in-flight frame needs. Allocated once, reused forever.
struct FrameSlot {
    int id = 0;
    // resources
    uint8_t* h_frame = nullptr;   // pinned host memory: decoder writes here
    uint8_t* d_frame = nullptr;   // device copy of the raw frame
    float* h_output = nullptr;    // pinned host memory: network output
    cudaStream_t stream = nullptr;
    cudaEvent_t ev[5] = {};       // before h2d, after h2d, after preprocess, after inference, after d2h
    std::unique_ptr<TrtContext> trt;
    std::unique_ptr<GpuPostprocessor> gpu_post;  // only with --gpu-post
    cv::Mat frame;                // header over h_frame (no copy)
#ifdef HAVE_NVDEC
    GpuFrame gframe;              // --nvdec: NV12 surface in GPU memory, held until the slot is recycled
#endif

    // per-frame data, filled as the frame moves through the stages
    long frame_idx = -1;
    double t_decode_start = 0, t_decode_end = 0;   // CPU clock, ms
    double t_post_start = 0, t_post_end = 0;
    double t_sink_start = 0, t_sink_end = 0;
    std::vector<Detection> dets;
};

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);

    // ---- Setup ---------------------------------------------------------------
    TrtDetector det(args.engine);
    const int num_classes = det.num_channels_out() - 4;

    cv::VideoCapture cap;
#ifdef HAVE_NVDEC
    // Each slot may hold one decoded surface, so NVDEC needs `slots` extra surfaces.
    std::unique_ptr<NvdecReader> nvdec;
    if (args.nvdec) nvdec = std::make_unique<NvdecReader>(args.input, args.slots + 1);
#endif
    int W = 0, H = 0;
    double fps_tag = 0;
    if (!args.nvdec) {
        cap.open(args.input);
        if (!cap.isOpened()) { std::fprintf(stderr, "cannot open %s\n", args.input.c_str()); return 1; }
        W = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        H = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
        fps_tag = cap.get(cv::CAP_PROP_FPS);
    }
#ifdef HAVE_NVDEC
    else { W = nvdec->width(); H = nvdec->height(); fps_tag = nvdec->fps(); }
#endif
    const double src_fps = fps_tag > 0 ? fps_tag : 30.0;
    const size_t frame_bytes = size_t(W) * H * 3;
    std::printf("input %dx%d @ %.1f fps, network %dx%d, slots/streams %d%s%s%s\n", W, H, src_fps,
                det.input_w(), det.input_h(), args.slots, args.pace ? ", paced like a live camera" : "",
                args.nvdec ? ", NVDEC decode" : ", CPU decode", args.blocking_sync ? ", blocking sync" : ", spin sync");

    cv::VideoWriter writer;
    if (!args.output.empty())
        writer.open(args.output, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), src_fps, cv::Size(W, H));

    std::vector<std::unique_ptr<FrameSlot>> slots;
    for (int i = 0; i < args.slots; ++i) {
        auto s = std::make_unique<FrameSlot>();
        s->id = i;
        if (!args.nvdec) {  // NVDEC frames are already on the GPU: no frame buffers needed
            CUDA_CHECK(cudaMallocHost(&s->h_frame, frame_bytes));
            CUDA_CHECK(cudaMalloc(&s->d_frame, frame_bytes));
        }
        CUDA_CHECK(cudaMallocHost(&s->h_output, sizeof(float) * det.output_count()));
        // Non-blocking streams don't implicitly synchronize with the legacy default stream.
        CUDA_CHECK(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking));
        // ev[4] marks "frame done": the post thread waits on it. With --blocking-sync
        // the waiting thread sleeps and the driver wakes it, instead of spinning.
        for (int k = 0; k < 5; ++k)
            CUDA_CHECK(cudaEventCreateWithFlags(&s->ev[k], (k == 4 && args.blocking_sync) ? cudaEventBlockingSync
                                                                                         : cudaEventDefault));
        s->trt = det.create_context();
        if (args.gpu_post) s->gpu_post = std::make_unique<GpuPostprocessor>(num_classes, det.num_anchors(), 1024);
        slots.push_back(std::move(s));
    }

    // Reference point that converts GPU event times into the CPU clock, so GPU
    // work can be drawn on the same timeline as the CPU threads.
    cudaEvent_t ref_event;
    CUDA_CHECK(cudaEventCreate(&ref_event));
    CUDA_CHECK(cudaEventRecord(ref_event, 0));
    CUDA_CHECK(cudaEventSynchronize(ref_event));
    const double t_ref = now_ms();
    auto gpu_time_ms = [&](cudaEvent_t e) {
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ref_event, e));
        return t_ref + ms;
    };

    const LetterboxInfo lb = compute_letterbox(W, H, det.input_w(), det.input_h());
    PostprocessConfig pp_cfg;
    pp_cfg.conf_threshold = args.conf;

    // Stage 4c: tracker, used only by the sink thread (one thread, frames in order).
    std::unique_ptr<ByteTracker> tracker;
    if (args.track) {
        ByteTrackConfig tc;
        tc.frame_rate = static_cast<float>(src_fps);
        tracker = std::make_unique<ByteTracker>(tc);
        pp_cfg.conf_threshold = std::min(pp_cfg.conf_threshold, tc.low_thresh);
        std::printf("tracking: ByteTrack, detector conf lowered to %.2f\n", pp_cfg.conf_threshold);
    }

    // Queues between stages. Capacity = number of slots, since no more frames can exist.
    BlockingQueue<FrameSlot*> free_q(args.slots), gpu_q(args.slots), post_q(args.slots), sink_q(args.slots);
    for (auto& s : slots) free_q.push(s.get());

    std::atomic<int> pinned_misses{0};
    const double t_program_start = now_ms();

    // ---- Thread 1: decode ------------------------------------------------------
    // Thread names show up in `top -H` and in debuggers (max 15 characters).
    std::thread decode_thread([&] {
        pthread_setname_np(pthread_self(), "decode");
        for (long i = 0; args.max_frames < 0 || i < args.max_frames; ++i) {
            FrameSlot* s;
            if (!free_q.pop(s)) break;  // waits here when every slot is in use (backpressure)

            if (args.pace) {  // emulate a camera: frame i becomes available at i / fps
                double due = t_program_start + i * 1000.0 / src_fps;
                double wait = due - now_ms();
                if (wait > 0) std::this_thread::sleep_for(std::chrono::microseconds(long(wait * 1000)));
            }

            s->frame_idx = i;
            s->t_decode_start = now_ms();
#ifdef HAVE_NVDEC
            if (nvdec) {
                if (!nvdec->read(s->gframe)) break;  // NV12 surface in GPU memory
            } else
#endif
            {
                s->frame = cv::Mat(H, W, CV_8UC3, s->h_frame);  // decode directly into pinned memory
                if (!cap.read(s->frame)) break;
                if (s->frame.data != s->h_frame) {  // OpenCV allocated its own buffer: copy it over
                    std::memcpy(s->h_frame, s->frame.data, frame_bytes);
                    s->frame = cv::Mat(H, W, CV_8UC3, s->h_frame);
                    ++pinned_misses;
                }
            }
            s->t_decode_end = now_ms();
            gpu_q.push(s);
        }
        gpu_q.close();  // tells the next stage: no more frames
    });

    // ---- Thread 2: GPU enqueue ---------------------------------------------------
    // Only *enqueues* work and moves on. Each slot has its own stream, so the GPU
    // can overlap frame N's copies with frame N-1's kernels.
    std::thread gpu_thread([&] {
        pthread_setname_np(pthread_self(), "gpu_enqueue");
        FrameSlot* s;
        while (gpu_q.pop(s)) {
            CUDA_CHECK(cudaEventRecord(s->ev[0], s->stream));
            // pinned source -> truly asynchronous copy, handled by a copy engine
#ifdef HAVE_NVDEC
            if (nvdec) {
                CUDA_CHECK(cudaEventRecord(s->ev[1], s->stream));  // no h2d: frame already on the GPU
                const GpuFrame& f = s->gframe;
                preprocess_nv12_gpu(f.y(), f.y_pitch(), f.uv(), f.uv_pitch(), W, H, f.matrix(), f.full_range(),
                                    s->trt->input_device(), det.input_w(), det.input_h(), lb, s->stream);
            } else
#endif
            {
                CUDA_CHECK(cudaMemcpyAsync(s->d_frame, s->h_frame, frame_bytes, cudaMemcpyHostToDevice, s->stream));
                CUDA_CHECK(cudaEventRecord(s->ev[1], s->stream));
                preprocess_gpu(s->d_frame, W, H, s->trt->input_device(), det.input_w(), det.input_h(), lb, s->stream);
            }
            CUDA_CHECK(cudaEventRecord(s->ev[2], s->stream));
            s->trt->infer_async(s->stream);
            CUDA_CHECK(cudaEventRecord(s->ev[3], s->stream));
            if (s->gpu_post)  // filter on the GPU, copy back ~25 KB instead of 2.8 MB
                s->gpu_post->enqueue(s->trt->output_device(), lb, W, H, pp_cfg.conf_threshold, s->stream);
            else
                CUDA_CHECK(cudaMemcpyAsync(s->h_output, s->trt->output_device(), sizeof(float) * det.output_count(),
                                           cudaMemcpyDeviceToHost, s->stream));
            CUDA_CHECK(cudaEventRecord(s->ev[4], s->stream));
            post_q.push(s);  // hand over immediately; the GPU is still working
        }
        post_q.close();
    });

    // ---- Thread 3: wait for GPU + postprocess -------------------------------------
    std::thread post_thread([&] {
        pthread_setname_np(pthread_self(), "post");
        FrameSlot* s;
        while (post_q.pop(s)) {
            CUDA_CHECK(cudaEventSynchronize(s->ev[4]));  // block until this frame's d2h is done
            s->t_post_start = now_ms();
            s->dets = s->gpu_post ? s->gpu_post->finish(pp_cfg)
                                  : postprocess_yolo(s->h_output, num_classes, det.num_anchors(), lb, W, H, pp_cfg);
            s->t_post_end = now_ms();
            sink_q.push(s);
        }
        sink_q.close();
    });

    // ---- Thread 4 (main thread): sink -------------------------------------------
    // The sink runs on the main thread. We do NOT rename it: on Linux the main
    // thread's name is the process name that `pgrep`/`ps` show.
    StageStats stats({"decode", "h2d", "preprocess", "inference", "d2h", "postprocess", "track", "draw_write",
                      "queue_wait", "end_to_end"});
    size_t total_tracks = 0;
    cv::Mat out_frame;  // NVDEC mode: frame downloaded for drawing
#ifdef HAVE_NVDEC
    std::vector<uint8_t> nv12_scratch;
#endif
    FILE* tl = std::fopen(args.timeline.c_str(), "w");
    if (tl) std::fprintf(tl, "frame,decode_start,decode_end,gpu_start,gpu_end,post_start,post_end,sink_start,sink_end\n");

    int measured = 0;
    size_t total_dets = 0;
    double first_done = 0, last_done = 0;
    FrameSlot* s;
    while (sink_q.pop(s)) {
        s->t_sink_start = now_ms();
        // Tracking runs here: the sink is a single thread and receives frames in order,
        // which is exactly what a tracker needs (frame N before frame N+1).
        std::vector<TrackedObject> tracks;
        if (tracker) tracks = tracker->update(s->dets);
        const double t_track_end = now_ms();
        if (writer.isOpened()) {
            cv::Mat* img = &s->frame;
#ifdef HAVE_NVDEC
            if (nvdec) {  // frame is on the GPU: copy it back (still held by this slot)
                download_bgr(s->gframe, out_frame, nv12_scratch);
                img = &out_frame;
            }
#endif
            if (tracker) draw_tracks(*img, tracks);
            else draw(*img, s->dets);
            writer.write(*img);
        }
        s->t_sink_end = now_ms();

        if (s->frame_idx >= args.warmup) {
            float g[4];
            for (int k = 0; k < 4; ++k) CUDA_CHECK(cudaEventElapsedTime(&g[k], s->ev[k], s->ev[k + 1]));
            const double decode = s->t_decode_end - s->t_decode_start;
            const double post = s->t_post_end - s->t_post_start;
            const double sink = s->t_sink_end - s->t_sink_start;
            const double e2e = s->t_sink_end - s->t_decode_start;
            const double work = decode + g[0] + g[1] + g[2] + g[3] + post + sink;
            stats.add("decode", decode);
            stats.add("h2d", g[0]);
            stats.add("preprocess", g[1]);
            stats.add("inference", g[2]);
            stats.add("d2h", g[3]);
            stats.add("postprocess", post);
            if (tracker) stats.add("track", t_track_end - s->t_sink_start);
            stats.add("draw_write", s->t_sink_end - t_track_end);
            stats.add("queue_wait", e2e - work);  // time spent waiting between stages
            stats.add("end_to_end", e2e);
            if (measured == 0) first_done = s->t_sink_end;
            last_done = s->t_sink_end;
            ++measured;
            total_dets += s->dets.size();
            total_tracks += tracks.size();

            if (tl) {
                const double t0 = t_program_start;
                std::fprintf(tl, "%ld,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", s->frame_idx,
                             s->t_decode_start - t0, s->t_decode_end - t0, gpu_time_ms(s->ev[0]) - t0,
                             gpu_time_ms(s->ev[4]) - t0, s->t_post_start - t0, s->t_post_end - t0,
                             s->t_sink_start - t0, s->t_sink_end - t0);
            }
        }
#ifdef HAVE_NVDEC
        s->gframe.release();  // GPU is done with this frame: give the surface back to NVDEC
#endif
        free_q.push(s);  // slot goes back to the pool
    }
    free_q.close();  // wakes the decode thread if it is still waiting for a slot

    decode_thread.join();
    gpu_thread.join();
    post_thread.join();
    if (tl) std::fclose(tl);

    if (measured < 2) {
        std::fprintf(stderr, "not enough frames measured (video shorter than --warmup %d?)\n", args.warmup);
        return 1;
    }
    // Throughput from the completion times of measured frames.
    stats.print(measured, (last_done - first_done) / 1000.0 * measured / (measured - 1));
    std::printf("avg detections/frame: %.1f\n", double(total_dets) / measured);
    if (tracker)
        std::printf("tracking: avg %.1f confirmed tracks/frame, %d track IDs created in total\n",
                    double(total_tracks) / measured, tracker->total_ids());
    if (pinned_misses > 0)
        std::printf("note: %d frames were decoded into OpenCV's own buffer and copied to pinned memory\n",
                    pinned_misses.load());
    stats.write_csv(args.csv);
    std::printf("per-frame timings: %s, timeline: %s\n", args.csv.c_str(), args.timeline.c_str());

    for (auto& sl : slots) {
        sl->trt.reset();
        sl->gpu_post.reset();
        for (auto& e : sl->ev) cudaEventDestroy(e);
        cudaStreamDestroy(sl->stream);
        cudaFreeHost(sl->h_frame);
        cudaFreeHost(sl->h_output);
        cudaFree(sl->d_frame);
    }
    cudaEventDestroy(ref_event);
    return 0;
}
