// trt_detector.h - load a TensorRT engine and run it on a CUDA stream.
//
// Works with two kinds of engines:
//   static batch  (Stages 1-4c): input [1, 3, 640, 640]
//   dynamic batch (Stage 4d):    input [-1, 3, 640, 640] with an optimization
//                 profile 1..max_batch. Call set_batch(n) before each inference.
// Buffers are always allocated for max_batch images. input_count() and
// output_count() are per IMAGE; image i starts at i * count.
#pragma once

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <memory>
#include <string>

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
};

// What every context needs to know about the engine's I/O.
struct TrtIoInfo {
    std::string input_name, output_name;
    int in_w = 0, in_h = 0, out_c = 0, out_n = 0;
    int max_batch = 1;
    bool dynamic_batch = false;
    size_t input_count() const { return static_cast<size_t>(3) * in_h * in_w; }
    size_t output_count() const { return static_cast<size_t>(out_c) * out_n; }
};

// An extra execution context with its own GPU input/output buffers.
// Stage 2 needs one per CUDA stream: a single IExecutionContext must not run
// two inferences at the same time, but many contexts can share one engine
// (the weights are stored once in the engine).
class TrtContext {
public:
    TrtContext(nvinfer1::ICudaEngine& engine, const TrtIoInfo& io);
    ~TrtContext();
    TrtContext(const TrtContext&) = delete;
    TrtContext& operator=(const TrtContext&) = delete;

    // Dynamic-batch engines: tell TensorRT how many images the next inference has.
    void set_batch(int n);
    void infer_async(cudaStream_t stream);
    float* input_device() const { return d_input_; }
    float* output_device() const { return d_output_; }

private:
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    TrtIoInfo io_;
    float* d_input_ = nullptr;
    float* d_output_ = nullptr;
    int batch_ = -1;
};

class TrtDetector {
public:
    explicit TrtDetector(const std::string& engine_path);
    ~TrtDetector();
    TrtDetector(const TrtDetector&) = delete;
    TrtDetector& operator=(const TrtDetector&) = delete;

    // Enqueue inference on `stream`. Asynchronous: returns before the GPU is done.
    // Reads input_device(), writes output_device(). Dynamic engines run batch 1
    // here unless set_batch() was called.
    void infer_async(cudaStream_t stream) { default_->infer_async(stream); }
    void set_batch(int n) { default_->set_batch(n); }

    float* input_device() const { return default_->input_device(); }
    float* output_device() const { return default_->output_device(); }

    int input_w() const { return io_.in_w; }
    int input_h() const { return io_.in_h; }
    int num_channels_out() const { return io_.out_c; }  // 4 + num_classes, e.g. 84
    int num_anchors() const { return io_.out_n; }       // e.g. 8400
    size_t output_count() const { return io_.output_count(); }  // per image
    size_t input_count() const { return io_.input_count(); }    // per image
    int max_batch() const { return io_.max_batch; }
    bool dynamic_batch() const { return io_.dynamic_batch; }

    // Create another context on the same engine. The TrtDetector must outlive it.
    std::unique_ptr<TrtContext> create_context() { return std::make_unique<TrtContext>(*engine_, io_); }

private:
    TrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    TrtIoInfo io_;
    std::unique_ptr<TrtContext> default_;  // used by the single-context programs (Stages 1, 3)
};
