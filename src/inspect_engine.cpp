// inspect_engine.cpp - dump per-layer information of a built engine as JSON.
//
// Usage: inspect_engine model.engine layers.json
// Then:  python scripts/layer_precision.py layers.json
//
// Shows what TensorRT actually did: which layers were fused, which precision
// each layer runs in, and where it inserted "reformat" layers that convert
// between FP32 / FP16 / INT8 (the conversions you could not find in our code).
// Needs an engine built with ProfilingVerbosity::kDETAILED (build_engine does that).
#include <NvInfer.h>

#include <cstdio>
#include <fstream>
#include <memory>
#include <vector>

using namespace nvinfer1;

class Logger : public ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) std::fprintf(stderr, "[TRT] %s\n", msg);
    }
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s model.engine layers.json\n", argv[0]);
        return 1;
    }
    std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    std::vector<char> blob(static_cast<size_t>(f.tellg()));
    f.seekg(0);
    f.read(blob.data(), blob.size());

    Logger logger;
    std::unique_ptr<IRuntime> runtime(createInferRuntime(logger));
    std::unique_ptr<ICudaEngine> engine(runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine) { std::fprintf(stderr, "failed to deserialize engine\n"); return 1; }
    std::unique_ptr<IEngineInspector> inspector(engine->createEngineInspector());
    const char* json = inspector->getEngineInformation(LayerInformationFormat::kJSON);

    std::ofstream out(argv[2]);
    out << json;
    std::printf("engine has %d layers after optimization; JSON written to %s\n", engine->getNbLayers(), argv[2]);
    return 0;
}
