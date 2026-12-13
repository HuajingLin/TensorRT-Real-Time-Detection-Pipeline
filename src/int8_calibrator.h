// int8_calibrator.h - feeds real images to TensorRT during INT8 calibration.
//
// INT8 has only 256 levels. For every activation tensor TensorRT must choose
// a scale: real_value ~= int8_value * scale. To choose it, TensorRT runs the
// network on representative images, records a histogram of each tensor's
// values, and (entropy calibration) picks the clipping threshold that loses
// the least information (minimum KL divergence between FP32 and INT8
// distributions). Weights are quantized per output channel automatically;
// activations need this calibration data.
//
// Images MUST go through exactly the same preprocessing as at inference time,
// otherwise the histograms describe the wrong data. So we reuse preprocess_gpu.
//
// Note: this is the TensorRT 10 "implicit quantization" API. It is deprecated
// in 10.x and removed in 11.x (which uses explicit Q/DQ nodes instead).
#pragma once

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

class ImageCalibrator : public nvinfer1::IInt8EntropyCalibrator2 {
public:
    ImageCalibrator(std::vector<std::string> image_paths, int net_w, int net_h, std::string cache_path);
    ~ImageCalibrator() override;

    int32_t getBatchSize() const noexcept override { return 1; }
    // Called repeatedly by the builder. Fill bindings[0] with a device pointer
    // to one preprocessed image; return false when there are no more images.
    bool getBatch(void* bindings[], const char* names[], int32_t nb_bindings) noexcept override;
    // A cache lets you rebuild the engine without re-running calibration.
    const void* readCalibrationCache(size_t& length) noexcept override;
    void writeCalibrationCache(const void* cache, size_t length) noexcept override;

private:
    std::vector<std::string> paths_;
    size_t next_ = 0;
    int used_ = 0;
    int net_w_, net_h_;
    std::string cache_path_;
    std::vector<char> cache_;
    float* d_input_ = nullptr;      // 1x3xHxW float, what TensorRT reads
    uint8_t* d_image_ = nullptr;    // raw BGR image on the GPU
    size_t d_image_bytes_ = 0;
    cudaStream_t stream_ = nullptr;
};

// Read a text file with one image path per line (empty lines ignored).
std::vector<std::string> read_list(const std::string& path, int max_items = -1);
