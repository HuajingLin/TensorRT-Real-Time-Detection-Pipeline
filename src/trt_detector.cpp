// trt_detector.cpp - TensorRT 10.x runtime wrapper.
#include "trt_detector.h"

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "common.h"

using namespace nvinfer1;

void TrtLogger::log(Severity severity, const char* msg) noexcept {
    if (severity <= Severity::kWARNING) std::fprintf(stderr, "[TRT] %s\n", msg);
}

static std::vector<char> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<char> buf(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    f.read(buf.data(), buf.size());
    return buf;
}

TrtDetector::TrtDetector(const std::string& engine_path) {
    // 1. Deserialize: the .engine file is a compiled plan for THIS GPU model
    //    and THIS TensorRT version. It is not portable like ONNX.
    std::vector<char> blob = read_file(engine_path);
    runtime_.reset(createInferRuntime(logger_));
    engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine_) throw std::runtime_error("failed to deserialize engine");
    context_.reset(engine_->createExecutionContext());

    // 2. Find input/output tensors by I/O mode (TensorRT 10 name-based API).
    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* name = engine_->getIOTensorName(i);
        Dims d = engine_->getTensorShape(name);
        if (engine_->getTensorIOMode(name) == TensorIOMode::kINPUT) {
            input_name_ = name;  // expected [1, 3, H, W]
            in_h_ = d.d[2];
            in_w_ = d.d[3];
        } else {
            output_name_ = name;  // expected [1, 84, 8400]
            out_c_ = d.d[1];
            out_n_ = d.d[2];
        }
        std::printf("tensor %-10s %s [", name,
                    engine_->getTensorIOMode(name) == TensorIOMode::kINPUT ? "IN " : "OUT");
        for (int k = 0; k < d.nbDims; ++k) std::printf("%ld%s", static_cast<long>(d.d[k]), k + 1 < d.nbDims ? "," : "");
        std::printf("]\n");
    }
    if (in_w_ <= 0 || in_h_ <= 0)
        throw std::runtime_error("dynamic input shape not supported: export ONNX with dynamic=False");

    // 3. Allocate GPU buffers once. Allocating per frame would be slow.
    //    I/O tensors stay FP32 even in an FP16 engine; TensorRT converts inside.
    CUDA_CHECK(cudaMalloc(&d_input_, sizeof(float) * 3 * in_h_ * in_w_));
    CUDA_CHECK(cudaMalloc(&d_output_, sizeof(float) * output_count()));

    // 4. Bind buffers to tensor names. Done once because addresses never change.
    context_->setTensorAddress(input_name_.c_str(), d_input_);
    context_->setTensorAddress(output_name_.c_str(), d_output_);
}

TrtDetector::~TrtDetector() {
    context_.reset();  // destroy in reverse order of creation
    engine_.reset();
    runtime_.reset();
    cudaFree(d_input_);
    cudaFree(d_output_);
}

void TrtDetector::infer_async(cudaStream_t stream) {
    if (!context_->enqueueV3(stream)) throw std::runtime_error("enqueueV3 failed");
}

// ---- TrtContext -------------------------------------------------------------

TrtContext::TrtContext(ICudaEngine& engine, const std::string& in_name, const std::string& out_name,
                       size_t in_count, size_t out_count) {
    context_.reset(engine.createExecutionContext());
    if (!context_) throw std::runtime_error("failed to create execution context");
    CUDA_CHECK(cudaMalloc(&d_input_, sizeof(float) * in_count));
    CUDA_CHECK(cudaMalloc(&d_output_, sizeof(float) * out_count));
    context_->setTensorAddress(in_name.c_str(), d_input_);
    context_->setTensorAddress(out_name.c_str(), d_output_);
}

TrtContext::~TrtContext() {
    context_.reset();
    cudaFree(d_input_);
    cudaFree(d_output_);
}

void TrtContext::infer_async(cudaStream_t stream) {
    if (!context_->enqueueV3(stream)) throw std::runtime_error("enqueueV3 failed");
}
