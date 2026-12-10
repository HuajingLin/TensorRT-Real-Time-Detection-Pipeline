// trt_detector.h - load a TensorRT engine and run it on a CUDA stream.
#pragma once

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <memory>
#include <string>

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
};

// An extra execution context with its own GPU input/output buffers.
// Stage 2 needs one per CUDA stream: a single IExecutionContext must not run
// two inferences at the same time, but many contexts can share one engine
// (the weights are stored once in the engine).
class TrtContext {
public:
    TrtContext(nvinfer1::ICudaEngine& engine, const std::string& in_name, const std::string& out_name,
               size_t in_count, size_t out_count);
    ~TrtContext();
    TrtContext(const TrtContext&) = delete;
    TrtContext& operator=(const TrtContext&) = delete;

    void infer_async(cudaStream_t stream);
    float* input_device() const { return d_input_; }
    float* output_device() const { return d_output_; }

private:
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    float* d_input_ = nullptr;
    float* d_output_ = nullptr;
};

class TrtDetector {
public:
    explicit TrtDetector(const std::string& engine_path);
    ~TrtDetector();
    TrtDetector(const TrtDetector&) = delete;
    TrtDetector& operator=(const TrtDetector&) = delete;

    // Enqueue inference on `stream`. Asynchronous: returns before the GPU is done.
    // Reads input_device(), writes output_device().
    void infer_async(cudaStream_t stream);

    float* input_device() const { return d_input_; }
    float* output_device() const { return d_output_; }

    int input_w() const { return in_w_; }
    int input_h() const { return in_h_; }
    int num_channels_out() const { return out_c_; }  // 4 + num_classes, e.g. 84
    int num_anchors() const { return out_n_; }       // e.g. 8400
    size_t output_count() const { return static_cast<size_t>(out_c_) * out_n_; }
    size_t input_count() const { return static_cast<size_t>(3) * in_h_ * in_w_; }

    // Create another context on the same engine. The TrtDetector must outlive it.
    std::unique_ptr<TrtContext> create_context() {
        return std::make_unique<TrtContext>(*engine_, input_name_, output_name_, input_count(),
                                            output_count());
    }

private:
    TrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    std::string input_name_, output_name_;
    float* d_input_ = nullptr;
    float* d_output_ = nullptr;
    int in_w_ = 0, in_h_ = 0, out_c_ = 0, out_n_ = 0;
};
