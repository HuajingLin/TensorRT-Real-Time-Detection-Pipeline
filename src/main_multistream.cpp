// main_multistream.cpp - Stage 4d: many camera streams, one GPU, batched inference.
//
//  stream 0: [dec0] --+
//  stream 1: [dec1] --+--> ready_q --> [batcher] --full_q--> [post] --> per-stream tracker, stats
//  ...                |                 up to B frames,       waits on GPU, NMS,
//  stream N: [decN] --+                 wait <= T ms          tracks, releases frames
//
// Per stream:  own NVDEC decoder, own small pool of frame slots, own tracker.
// Shared:      one TensorRT engine with a DYNAMIC batch dimension; batches of up
//              to B frames from ANY streams go through it in one inference call.
//
// Live-camera behavior (default for files, natural for rtsp://):
//   each stream delivers frames at its own fps, with its own phase. If the
//   stream has no free slot when a frame arrives (the system is behind), the
//   frame is DROPPED: decoded (H.264 needs it as a reference) but not processed.
//   Real camera systems drop rather than queue; queueing would make latency grow
//   without bound.
//
// Usage:
//   det_multistream --engine dyn.engine --input a.mp4 [--input b.mp4 ...] [--streams N]
//                   [--batch 8] [--batch-timeout-ms 2] [--slots 3] [--no-pace]
//                   [--max-frames N] [--warmup-s 2] [--track] [--conf 0.25] [--csv F]
//                   [--arrival-log F]
//   --streams N   open the (single) --input N times, like N identical cameras
//   --no-pace     read files as fast as possible (throughput test, no drops)
//   --batch-timeout-ms  default 0 = opportunistic batching: never wait for more
//                 frames, but take every frame that is already waiting
//   --arrival-log write, per frame, when it came out of the decoder and whether it
//                 was dropped (plot with scripts/plot_arrivals.py)
//
// Startup is kept OUT of the measurement: before the clock starts, every
// stream decodes one frame (creating its NVDEC decoder; for RTSP, waiting for
// the first keyframe) and every batch size 1..B runs once through TensorRT.
// Drops and latency are only counted after --warmup-s.
#include <cuda_runtime.h>
#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "blocking_queue.h"
#include "byte_tracker.h"
#include "common.h"
#include "gpu_postprocess.h"
#include "nvdec_reader.h"
#include "postprocess.h"
#include "preprocess.h"
#include "stage_timer.h"
#include "trt_detector.h"

struct Args {
    std::string engine, csv = "multistream.csv", arrival_log;
    std::vector<std::string> inputs;
    int streams = 0, batch = 8, slots = 3, max_frames = -1;
    double batch_timeout_ms = 0.0, warmup_s = 2.0;
    float conf = 0.25f;
    bool pace = true, track = false;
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
        else if (k == "--input") a.inputs.push_back(next());
        else if (k == "--streams") a.streams = std::atoi(next().c_str());
        else if (k == "--batch") a.batch = std::atoi(next().c_str());
        else if (k == "--batch-timeout-ms") a.batch_timeout_ms = std::atof(next().c_str());
        else if (k == "--slots") a.slots = std::atoi(next().c_str());
        else if (k == "--max-frames") a.max_frames = std::atoi(next().c_str());
        else if (k == "--warmup-s") a.warmup_s = std::atof(next().c_str());
        else if (k == "--conf") a.conf = static_cast<float>(std::atof(next().c_str()));
        else if (k == "--csv") a.csv = next();
        else if (k == "--arrival-log") a.arrival_log = next();
        else if (k == "--no-pace") a.pace = false;
        else if (k == "--track") a.track = true;
        else { std::fprintf(stderr, "unknown arg %s\n", k.c_str()); std::exit(1); }
    }
    if (a.engine.empty() || a.inputs.empty()) {
        std::fprintf(stderr, "usage: %s --engine E --input VIDEO [--input ...] [--streams N] [--batch B] "
                             "[--batch-timeout-ms T] [--slots S] [--no-pace] [--max-frames N] [--track]\n", argv[0]);
        std::exit(1);
    }
    if (a.streams > 0 && a.inputs.size() == 1) a.inputs.assign(a.streams, a.inputs[0]);
    return a;
}

// One decoded frame on its way through the system.
struct Frame {
    int stream = 0;
    long idx = 0;
    GpuFrame gpu;                 // NV12 surface from NVDEC, held until processing is done
    LetterboxInfo lb;
    int w = 0, h = 0;
    double t_avail = 0;           // when the camera "delivered" it (latency starts here)
    double t_decoded = 0;         // decoded and queued for batching
    std::vector<Detection> dets;
};

// Everything one batch in flight needs. Two of these alternate (double buffering):
// the GPU runs batch k+1 while the post thread finishes batch k.
struct Batch {
    std::vector<Frame*> frames;
    std::unique_ptr<TrtContext> trt;
    std::vector<std::unique_ptr<GpuPostprocessor>> post;  // one per batch position
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr, ev_infer0 = nullptr, ev_infer1 = nullptr, ev_done = nullptr;
    double t_formed = 0;
};

struct StreamState {
    std::unique_ptr<NvdecReader> reader;
    std::vector<std::unique_ptr<Frame>> storage;
    std::unique_ptr<BlockingQueue<Frame*>> free_q;
    std::unique_ptr<ByteTracker> tracker;
    std::atomic<long> delivered{0}, dropped{0}, processed{0};
    std::atomic<long> delivered_steady{0}, dropped_steady{0};  // after warm-up only
    struct Arrival { long idx; double t; bool dropped; };
    std::vector<Arrival> arrivals;  // written only by this stream's decode thread
    long last_idx = -1;  // post thread only: checks this stream's frames arrive in order
};

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
    const int N = static_cast<int>(args.inputs.size());

    TrtDetector det(args.engine);
    const int num_classes = det.num_channels_out() - 4;
    if (!det.dynamic_batch()) std::printf("note: static engine, batch fixed at %d\n", det.max_batch());
    const int B = std::min(args.batch, det.max_batch());
    if (B < args.batch) std::printf("note: --batch %d reduced to the engine's max batch %d\n", args.batch, B);

    PostprocessConfig pp_cfg;
    pp_cfg.conf_threshold = args.conf;
    ByteTrackConfig tc;
    if (args.track) pp_cfg.conf_threshold = std::min(pp_cfg.conf_threshold, tc.low_thresh);

    // ---- Streams ------------------------------------------------------------
    std::vector<std::unique_ptr<StreamState>> streams;
    for (int s = 0; s < N; ++s) {
        auto st = std::make_unique<StreamState>();
        st->reader = std::make_unique<NvdecReader>(args.inputs[s], args.slots + 2);
        st->free_q = std::make_unique<BlockingQueue<Frame*>>(args.slots);
        for (int k = 0; k < args.slots; ++k) {
            st->storage.push_back(std::make_unique<Frame>());
            st->storage.back()->stream = s;
            st->free_q->push(st->storage.back().get());
        }
        if (args.track) {
            ByteTrackConfig c = tc;
            c.frame_rate = st->reader->fps() > 0 ? static_cast<float>(st->reader->fps()) : 30.f;
            st->tracker = std::make_unique<ByteTracker>(c);
        }
        streams.push_back(std::move(st));
    }
    const double fps0 = streams[0]->reader->fps() > 0 ? streams[0]->reader->fps() : 30.0;
    std::printf("\n%d streams (%dx%d @ %.1f fps each), batch <= %d, batch timeout %.1f ms, %d slots/stream, %s%s\n",
                N, streams[0]->reader->width(), streams[0]->reader->height(), fps0, B, args.batch_timeout_ms,
                args.slots, args.pace ? "live-camera pacing (drops when behind)" : "no pacing (max throughput)",
                args.track ? ", tracking" : "");

    // ---- Batches (double buffered) ---------------------------------------------
    std::vector<std::unique_ptr<Batch>> batches;
    BlockingQueue<Batch*> free_batches(2), full_batches(2);
    for (int i = 0; i < 2; ++i) {
        auto b = std::make_unique<Batch>();
        b->trt = det.create_context();
        for (int k = 0; k < B; ++k)
            b->post.push_back(std::make_unique<GpuPostprocessor>(num_classes, det.num_anchors(), 1024));
        CUDA_CHECK(cudaStreamCreateWithFlags(&b->stream, cudaStreamNonBlocking));
        for (cudaEvent_t* e : {&b->ev_start, &b->ev_infer0, &b->ev_infer1, &b->ev_done})
            CUDA_CHECK(cudaEventCreate(e));
        free_batches.push(b.get());
        batches.push_back(std::move(b));
    }

    // ---- Warm-up, before the clock starts ------------------------------------------
    // (1) Decoders: NVDEC creates its hardware decoder on the first decoded frame,
    //     and many decoders starting at once wait on each other in the driver.
    //     RTSP streams also wait here for their first keyframe (a decoder can only
    //     start at a keyframe; with a 60-frame GOP at 12 fps that can take 5 s).
    {
        double tw = now_ms();
        std::vector<std::thread> warm;
        for (int s = 0; s < N; ++s)
            warm.emplace_back([&, s] {
                GpuFrame g;
                if (!streams[s]->reader->read(g)) std::fprintf(stderr, "stream %d: no first frame\n", s);
            });
        for (auto& t : warm) t.join();
        std::printf("warm-up: first frame decoded on all %d streams in %.0f ms\n", N, now_ms() - tw);
    }
    // (2) TensorRT: run every batch size once on every context, so no first-use
    //     cost (shape setup, lazily loaded kernels) lands inside the measurement.
    {
        double tw = now_ms();
        for (auto& b : batches) {
            CUDA_CHECK(cudaMemsetAsync(b->trt->input_device(), 0, sizeof(float) * det.input_count() * B, b->stream));
            for (int n = 1; n <= B; ++n) {
                b->trt->set_batch(n);
                b->trt->infer_async(b->stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(b->stream));
        }
        std::printf("warm-up: TensorRT batch sizes 1..%d on %zu contexts in %.0f ms\n", B, batches.size(),
                    now_ms() - tw);
    }

    BlockingQueue<Frame*> ready_q(static_cast<size_t>(N) * args.slots);
    std::atomic<int> decoders_running{N};
    const double t0 = now_ms();
    const double warmup_end = t0 + args.warmup_s * 1000.0;

    // ---- Decode threads: one per stream ------------------------------------------
    const bool log_arrivals = !args.arrival_log.empty();
    std::vector<std::thread> decoders;
    for (int s = 0; s < N; ++s) {
        decoders.emplace_back([&, s] {
            char name[16];
            std::snprintf(name, sizeof(name), "dec%d", s);
            pthread_setname_np(pthread_self(), name);
            StreamState& st = *streams[s];
            const double period = 1000.0 / (st.reader->fps() > 0 ? st.reader->fps() : 30.0);
            const double phase = period * s / N;  // cameras are not synchronized: spread their frame times
            const bool paced = args.pace && !st.reader->live();
            const bool may_drop = args.pace || st.reader->live();
            GpuFrame discard;
            for (long i = 0; args.max_frames < 0 || i < args.max_frames; ++i) {
                double t_avail = now_ms();
                if (paced) {
                    t_avail = t0 + phase + i * period;  // the moment this camera delivers frame i
                    double wait = t_avail - now_ms();
                    if (wait > 0) std::this_thread::sleep_for(std::chrono::microseconds(long(wait * 1000)));
                }
                Frame* f = nullptr;
                if (may_drop ? !st.free_q->try_pop(f) : !st.free_q->pop(f)) {
                    // Behind: no free slot. Decode anyway (later frames reference it), then drop.
                    if (!st.reader->read(discard)) break;
                    discard.release();
                    const double ta = now_ms();
                    ++st.delivered;
                    ++st.dropped;
                    if (ta >= warmup_end) { ++st.delivered_steady; ++st.dropped_steady; }
                    if (log_arrivals) st.arrivals.push_back({i, ta - t0, true});
                    continue;
                }
                if (!st.reader->read(f->gpu)) { st.free_q->push(f); break; }
                const double ta = now_ms();
                if (log_arrivals) st.arrivals.push_back({i, ta - t0, false});
                if (ta >= warmup_end) ++st.delivered_steady;
                if (!paced) t_avail = now_ms();  // live stream / no pacing: available when it arrived
                f->idx = i;
                f->t_avail = t_avail;
                f->w = f->gpu.width();
                f->h = f->gpu.height();
                f->lb = compute_letterbox(f->w, f->h, det.input_w(), det.input_h());
                f->t_decoded = now_ms();
                ++st.delivered;
                ready_q.push(f);
            }
            if (--decoders_running == 0) ready_q.close();  // last decoder out closes the queue
        });
    }

    // ---- Batcher: forms batches and enqueues all their GPU work ---------------------
    const size_t in_stride = det.input_count(), out_stride = det.output_count();
    std::thread batcher([&] {
        pthread_setname_np(pthread_self(), "batcher");
        std::vector<Frame*> frames;
        const auto timeout = std::chrono::microseconds(static_cast<long>(args.batch_timeout_ms * 1000));
        while (true) {
            Batch* b;
            if (!free_batches.pop(b)) break;
            if (!collect_batch(ready_q, frames, static_cast<size_t>(B), timeout)) break;
            b->frames = frames;
            b->t_formed = now_ms();
            const int n = static_cast<int>(frames.size());
            CUDA_CHECK(cudaEventRecord(b->ev_start, b->stream));
            for (int i = 0; i < n; ++i) {  // each frame -> its slice of the batched input tensor
                const Frame* f = frames[i];
                preprocess_nv12_gpu(f->gpu.y(), f->gpu.y_pitch(), f->gpu.uv(), f->gpu.uv_pitch(), f->w, f->h,
                                    f->gpu.matrix(), f->gpu.full_range(), b->trt->input_device() + i * in_stride,
                                    det.input_w(), det.input_h(), f->lb, b->stream);
            }
            CUDA_CHECK(cudaEventRecord(b->ev_infer0, b->stream));
            b->trt->set_batch(n);
            b->trt->infer_async(b->stream);  // ONE inference for all n frames
            CUDA_CHECK(cudaEventRecord(b->ev_infer1, b->stream));
            for (int i = 0; i < n; ++i)
                b->post[i]->enqueue(b->trt->output_device() + i * out_stride, frames[i]->lb, frames[i]->w,
                                    frames[i]->h, pp_cfg.conf_threshold, b->stream);
            CUDA_CHECK(cudaEventRecord(b->ev_done, b->stream));
            full_batches.push(b);
        }
        full_batches.close();
    });

    // ---- Post thread: wait for GPU, NMS, tracking, stats, release ---------------------
    // Two tables: per-frame numbers (one sample per frame) and per-batch numbers.
    StageStats frame_stats({"wait_batch", "latency"});
    StageStats batch_stats({"gpu_batch", "infer_batch", "gpu_per_frame", "post_batch"});
    std::vector<int> batch_hist(B + 1, 0);
    long measured_frames = 0, order_errors = 0;
    double first_done = 0, last_done = 0;
    std::thread post([&] {
        pthread_setname_np(pthread_self(), "post");
        Batch* b;
        while (full_batches.pop(b)) {
            CUDA_CHECK(cudaEventSynchronize(b->ev_done));
            const double t_post0 = now_ms();
            const int n = static_cast<int>(b->frames.size());
            for (int i = 0; i < n; ++i) {
                Frame* f = b->frames[i];
                StreamState& st = *streams[f->stream];
                if (f->idx <= st.last_idx) ++order_errors;  // must never happen (see below)
                st.last_idx = f->idx;
                f->dets = b->post[i]->finish(pp_cfg);
                // Frames of one stream arrive here in order (FIFO queues, one batcher,
                // one post thread), so each stream's tracker sees its frames in order.
                if (streams[f->stream]->tracker) streams[f->stream]->tracker->update(f->dets);
            }
            const double t_done = now_ms();
            if (b->t_formed > warmup_end) {
                float gpu_ms = 0, infer_ms = 0;
                CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, b->ev_start, b->ev_done));
                CUDA_CHECK(cudaEventElapsedTime(&infer_ms, b->ev_infer0, b->ev_infer1));
                batch_stats.add("gpu_batch", gpu_ms);
                batch_stats.add("infer_batch", infer_ms);
                batch_stats.add("gpu_per_frame", gpu_ms / n);
                batch_stats.add("post_batch", t_done - t_post0);
                ++batch_hist[n];
                for (Frame* f : b->frames) {
                    frame_stats.add("wait_batch", b->t_formed - f->t_decoded);
                    frame_stats.add("latency", t_done - f->t_avail);  // camera delivery -> result
                }
                if (measured_frames == 0) first_done = t_done;
                last_done = t_done;
                measured_frames += n;
            }
            for (Frame* f : b->frames) {
                ++streams[f->stream]->processed;
                f->gpu.release();  // NVDEC surface back to its decoder
                streams[f->stream]->free_q->push(f);
            }
            free_batches.push(b);
        }
    });

    for (auto& t : decoders) t.join();
    batcher.join();
    post.join();

    // ---- Report -------------------------------------------------------------------
    std::printf("\nper frame (wait_batch: decoded -> batch formed; latency: camera delivery -> result):");
    frame_stats.print_table();
    std::printf("per batch (gpu_batch: preprocess + inference + GPU filter; gpu_per_frame = gpu_batch / size):");
    batch_stats.print_table();
    const double wall_s = std::max(1e-9, (last_done - first_done) / 1000.0);
    std::printf("total throughput: %.1f FPS over %ld frames\n", measured_frames / wall_s, measured_frames);
    long delivered = 0, dropped = 0, delivered_s = 0, dropped_s = 0;
    for (auto& st : streams) {
        delivered += st->delivered; dropped += st->dropped;
        delivered_s += st->delivered_steady; dropped_s += st->dropped_steady;
    }
    long batches_n = 0, frames_n = 0;
    for (int k = 1; k <= B; ++k) { batches_n += batch_hist[k]; frames_n += long(k) * batch_hist[k]; }
    std::printf("average batch size: %.2f  (histogram:", batches_n ? double(frames_n) / batches_n : 0.0);
    for (int k = 1; k <= B; ++k) std::printf(" %d:%d", k, batch_hist[k]);
    std::printf(")\n");
    std::printf("per stream: %.1f FPS processed\n", measured_frames / wall_s / N);
    std::printf("drops after warm-up: %ld of %ld frames (%.2f%%)   [whole run incl. warm-up: %ld of %ld]\n",
                dropped_s, delivered_s, delivered_s ? 100.0 * dropped_s / delivered_s : 0.0, dropped, delivered);
    if (order_errors) std::printf("ERROR: %ld frames arrived out of order within their stream\n", order_errors);
    if (args.track) {
        int ids = 0;
        for (auto& st : streams) ids += st->tracker->total_ids();
        std::printf("tracking: %d track IDs created over %d streams\n", ids, N);
    }
    frame_stats.write_csv(args.csv);
    if (log_arrivals) {
        FILE* f = std::fopen(args.arrival_log.c_str(), "w");
        if (f) {
            std::fprintf(f, "stream,frame,t_ms,dropped\n");
            for (int s = 0; s < N; ++s)
                for (const auto& a : streams[s]->arrivals)
                    std::fprintf(f, "%d,%ld,%.3f,%d\n", s, a.idx, a.t, a.dropped ? 1 : 0);
            std::fclose(f);
            std::printf("arrival log: %s\n", args.arrival_log.c_str());
        }
    }

    for (auto& b : batches) {
        b->trt.reset();
        for (cudaEvent_t e : {b->ev_start, b->ev_infer0, b->ev_infer1, b->ev_done}) cudaEventDestroy(e);
        cudaStreamDestroy(b->stream);
    }
    return 0;
}
