// trt_detector.cpp - TensorRT 10.x runtime wrapper (static and dynamic batch).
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

static void print_dims(const char* name, const char* kind, const Dims& d) {
    std::printf("tensor %-10s %s [", name, kind);
    for (int k = 0; k < d.nbDims; ++k) std::printf("%ld%s", static_cast<long>(d.d[k]), k + 1 < d.nbDims ? "," : "");
    std::printf("]\n");
}

TrtDetector::TrtDetector(const std::string& engine_path) {
    // 1. Deserialize: the .engine file is a compiled plan for THIS GPU model
    //    and THIS TensorRT version. It is not portable like ONNX.
    std::vector<char> blob = read_file(engine_path);
    runtime_.reset(createInferRuntime(logger_));
    engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine_) throw std::runtime_error("failed to deserialize engine");

    // 2. Find input/output tensors by I/O mode (TensorRT 10 name-based API).
    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* name = engine_->getIOTensorName(i);
        Dims d = engine_->getTensorShape(name);  // -1 marks a dynamic dimension
        bool is_input = engine_->getTensorIOMode(name) == TensorIOMode::kINPUT;
        print_dims(name, is_input ? "IN " : "OUT", d);
        if (is_input) {
            io_.input_name = name;
            if (d.d[0] == -1) {
                // Dynamic batch: sizes come from the optimization profile built into the engine.
                Dims mx = engine_->getProfileShape(name, 0, OptProfileSelector::kMAX);
                io_.dynamic_batch = true;
                io_.max_batch = static_cast<int>(mx.d[0]);
                io_.in_h = static_cast<int>(mx.d[2]);
                io_.in_w = static_cast<int>(mx.d[3]);
                std::printf("dynamic batch engine: batch 1..%d at %dx%d\n", io_.max_batch, io_.in_w, io_.in_h);
            } else {
                io_.max_batch = static_cast<int>(d.d[0]);
                io_.in_h = static_cast<int>(d.d[2]);
                io_.in_w = static_cast<int>(d.d[3]);
            }
        } else {
            io_.output_name = name;
        }
    }
    if (io_.in_w <= 0 || io_.in_h <= 0) throw std::runtime_error("unsupported input shape");

    // 3. Output size: ask a context, after fixing the input shape. For dynamic
    //    engines the output shape [-1, 84, -1] only becomes concrete then.
    std::unique_ptr<IExecutionContext> probe(engine_->createExecutionContext());
    Dims in{};
    in.nbDims = 4;
    in.d[0] = 1; in.d[1] = 3; in.d[2] = io_.in_h; in.d[3] = io_.in_w;
    if (io_.dynamic_batch) probe->setInputShape(io_.input_name.c_str(), in);
    Dims out = probe->getTensorShape(io_.output_name.c_str());  // [1, 84, 8400]
    io_.out_c = static_cast<int>(out.d[1]);
    io_.out_n = static_cast<int>(out.d[2]);
    probe.reset();

    // 4. Default context (with its buffers) for the single-context programs.
    default_ = std::make_unique<TrtContext>(*engine_, io_);
}

TrtDetector::~TrtDetector() {
    default_.reset();  // contexts before the engine, engine before the runtime
    engine_.reset();
    runtime_.reset();
}

// ---- TrtContext -------------------------------------------------------------

TrtContext::TrtContext(ICudaEngine& engine, const TrtIoInfo& io) : io_(io) {
    context_.reset(engine.createExecutionContext());
    if (!context_) throw std::runtime_error("failed to create execution context");
    // Allocate once, for the largest batch. Allocating per frame would be slow.
    // I/O tensors stay FP32 even in an FP16 engine; TensorRT converts inside.
    CUDA_CHECK(cudaMalloc(&d_input_, sizeof(float) * io_.input_count() * io_.max_batch));
    CUDA_CHECK(cudaMalloc(&d_output_, sizeof(float) * io_.output_count() * io_.max_batch));
    // Bind buffers to tensor names once: the addresses never change.
    context_->setTensorAddress(io_.input_name.c_str(), d_input_);
    context_->setTensorAddress(io_.output_name.c_str(), d_output_);
    set_batch(1);
}

TrtContext::~TrtContext() {
    context_.reset();
    cudaFree(d_input_);
    cudaFree(d_output_);
}

void TrtContext::set_batch(int n) {
    if (!io_.dynamic_batch || n == batch_) return;
    if (n < 1 || n > io_.max_batch) throw std::runtime_error("batch size out of the engine's profile range");
    Dims in{};
    in.nbDims = 4;
    in.d[0] = n; in.d[1] = 3; in.d[2] = io_.in_h; in.d[3] = io_.in_w;
    if (!context_->setInputShape(io_.input_name.c_str(), in)) throw std::runtime_error("setInputShape failed");
    batch_ = n;
}

void TrtContext::infer_async(cudaStream_t stream) {
    if (!context_->enqueueV3(stream)) throw std::runtime_error("enqueueV3 failed");
}
