// build_engine.cpp - compile an ONNX model into a TensorRT engine.
//
// Usage: build_engine <model.onnx> <out.engine> [--fp16]
//
// Building is slow (tens of seconds to minutes): TensorRT fuses layers
// (e.g. Conv+BN+SiLU) and times many kernel implementations ("tactics")
// on YOUR GPU, keeping the fastest. That is why an engine built on a T4
// must be rebuilt for a different GPU.
#include <NvInfer.h>
#include <NvOnnxParser.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>

using namespace nvinfer1;

class Logger : public ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) std::fprintf(stderr, "[TRT] %s\n", msg);
    }
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s model.onnx out.engine [--fp16]\n", argv[0]);
        return 1;
    }
    std::string onnx_path = argv[1], engine_path = argv[2];
    bool fp16 = false;
    for (int i = 3; i < argc; ++i)
        if (std::strcmp(argv[i], "--fp16") == 0) fp16 = true;

    Logger logger;
    std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
    std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(0));  // explicit batch (TRT 10 default)
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));

    if (!parser->parseFromFile(onnx_path.c_str(), static_cast<int>(ILogger::Severity::kWARNING))) {
        for (int i = 0; i < parser->getNbErrors(); ++i)
            std::fprintf(stderr, "ONNX parse error: %s\n", parser->getError(i)->desc());
        return 1;
    }

    std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30);  // 1 GiB scratch
    if (fp16) {
        if (!builder->platformHasFastFp16()) std::fprintf(stderr, "warning: no fast FP16 on this GPU\n");
        config->setFlag(BuilderFlag::kFP16);  // allow FP16 kernels; TRT picks per layer
    }
    // INT8 comes in stage 3: it needs a calibrator that feeds real images.

    std::printf("building %s engine (this can take a few minutes)...\n", fp16 ? "FP16" : "FP32");
    std::unique_ptr<IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
    if (!plan) {
        std::fprintf(stderr, "engine build failed\n");
        return 1;
    }
    std::ofstream out(engine_path, std::ios::binary);
    out.write(static_cast<const char*>(plan->data()), plan->size());
    std::printf("wrote %s (%.1f MB)\n", engine_path.c_str(), plan->size() / 1e6);
    return 0;
}
