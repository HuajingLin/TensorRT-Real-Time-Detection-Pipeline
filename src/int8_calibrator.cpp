// int8_calibrator.cpp
#include "int8_calibrator.h"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "common.h"
#include "preprocess.h"

std::vector<std::string> read_list(const std::string& path, int max_items) {
    std::vector<std::string> out;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        out.push_back(line);
        if (max_items > 0 && static_cast<int>(out.size()) >= max_items) break;
    }
    return out;
}

ImageCalibrator::ImageCalibrator(std::vector<std::string> image_paths, int net_w, int net_h,
                                 std::string cache_path)
    : paths_(std::move(image_paths)), net_w_(net_w), net_h_(net_h), cache_path_(std::move(cache_path)) {
    CUDA_CHECK(cudaMalloc(&d_input_, sizeof(float) * 3 * net_w_ * net_h_));
    CUDA_CHECK(cudaStreamCreate(&stream_));
}

ImageCalibrator::~ImageCalibrator() {
    cudaFree(d_input_);
    cudaFree(d_image_);
    cudaStreamDestroy(stream_);
}

bool ImageCalibrator::getBatch(void* bindings[], const char* /*names*/[], int32_t /*nb_bindings*/) noexcept {
    while (next_ < paths_.size()) {
        cv::Mat img = cv::imread(paths_[next_++], cv::IMREAD_COLOR);  // BGR, like video frames
        if (img.empty()) {
            std::fprintf(stderr, "calib: cannot read %s, skipping\n", paths_[next_ - 1].c_str());
            continue;
        }
        if (!img.isContinuous()) img = img.clone();
        const size_t bytes = img.total() * img.elemSize();
        if (bytes > d_image_bytes_) {  // images have different sizes: grow the buffer when needed
            cudaFree(d_image_);
            if (cudaMalloc(&d_image_, bytes) != cudaSuccess) return false;
            d_image_bytes_ = bytes;
        }
        if (cudaMemcpyAsync(d_image_, img.data, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return false;
        LetterboxInfo lb = compute_letterbox(img.cols, img.rows, net_w_, net_h_);
        preprocess_gpu(d_image_, img.cols, img.rows, d_input_, net_w_, net_h_, lb, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;

        bindings[0] = d_input_;  // our model has exactly one input
        if (++used_ % 50 == 0) std::printf("calib: %d / %zu images\n", used_, paths_.size());
        return true;
    }
    std::printf("calib: done, %d images used\n", used_);
    return false;
}

const void* ImageCalibrator::readCalibrationCache(size_t& length) noexcept {
    length = 0;
    if (cache_path_.empty()) return nullptr;
    std::ifstream f(cache_path_, std::ios::binary);
    if (!f) return nullptr;
    cache_.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    length = cache_.size();
    std::printf("calib: using cache %s (delete it to recalibrate)\n", cache_path_.c_str());
    return length ? cache_.data() : nullptr;
}

void ImageCalibrator::writeCalibrationCache(const void* cache, size_t length) noexcept {
    if (cache_path_.empty()) return;
    std::ofstream f(cache_path_, std::ios::binary);
    f.write(static_cast<const char*>(cache), length);
    std::printf("calib: wrote cache %s (%zu bytes)\n", cache_path_.c_str(), length);
}
