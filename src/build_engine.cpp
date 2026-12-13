// build_engine.cpp - compile an ONNX model into a TensorRT engine.
//
// Usage:
//   build_engine model.onnx out.engine                      # FP32
//   build_engine model.onnx out.engine --fp16               # FP16 allowed
//   build_engine model.onnx out.engine --int8 --calib-list calib_list.txt
//                [--calib-cache calib.cache] [--calib-max 500]
//
// --int8 also enables FP16: layers TensorRT cannot (or should not) run in
// INT8 fall back to FP16 instead of FP32.
//
// Building is slow: TensorRT fuses layers (e.g. Conv+BN+SiLU) and times many
// kernel implementations ("tactics") on YOUR GPU, keeping the fastest. With
// --int8 it first runs calibration over the images.
//
// Engines are built with detailed profiling verbosity, so inspect_engine can
// show which precision every layer ended up in.
#include <NvInfer.h>
#include <NvOnnxParser.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>

#include "int8_calibrator.h"

using namespace nvinfer1;

class Logger : public ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) std::fprintf(stderr, "[TRT] %s\n", msg);
    }
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s model.onnx out.engine [--fp16] [--int8 --calib-list F "
                     "[--calib-cache F] [--calib-max N]]\n", argv[0]);
        return 1;
    }
    std::string onnx_path = argv[1], engine_path = argv[2], calib_list, calib_cache;
    bool fp16 = false, int8 = false;
    int calib_max = 500;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--fp16") fp16 = true;
        else if (a == "--int8") int8 = true;
        else if (a == "--calib-list" && i + 1 < argc) calib_list = argv[++i];
        else if (a == "--calib-cache" && i + 1 < argc) calib_cache = argv[++i];
        else if (a == "--calib-max" && i + 1 < argc) calib_max = std::atoi(argv[++i]);
        else { std::fprintf(stderr, "unknown or incomplete arg %s\n", a.c_str()); return 1; }
    }
    if (int8 && calib_list.empty() && calib_cache.empty()) {
        std::fprintf(stderr, "--int8 needs --calib-list (or an existing --calib-cache)\n");
        return 1;
    }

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
    config->setProfilingVerbosity(ProfilingVerbosity::kDETAILED);       // per-layer info for inspect_engine

    std::unique_ptr<ImageCalibrator> calibrator;
    if (fp16 || int8) config->setFlag(BuilderFlag::kFP16);  // allow FP16 kernels; TRT picks per layer
    if (int8) {
        config->setFlag(BuilderFlag::kINT8);
        Dims in = network->getInput(0)->getDimensions();  // [1, 3, H, W]
        auto images = calib_list.empty() ? std::vector<std::string>{} : read_list(calib_list, calib_max);
        std::printf("INT8 calibration: %zu images from %s\n", images.size(), calib_list.c_str());
        calibrator = std::make_unique<ImageCalibrator>(images, static_cast<int>(in.d[3]),
                                                       static_cast<int>(in.d[2]), calib_cache);
        config->setInt8Calibrator(calibrator.get());
    }

    const char* mode = int8 ? "INT8 (+FP16 fallback)" : fp16 ? "FP16" : "FP32";
    std::printf("building %s engine (this can take a few minutes)...\n", mode);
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
