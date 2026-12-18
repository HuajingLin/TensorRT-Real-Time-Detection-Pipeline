// nvdec_reader.h - Stage 4b: decode video with NVDEC straight into GPU memory.
//
// CPU path (Stages 1-4a):
//   file -> FFmpeg software decoder (CPU) -> BGR in CPU memory -> h2d copy -> GPU
// NVDEC path (this file):
//   file -> FFmpeg demuxer (CPU, cheap: just splits the file into packets)
//        -> NVDEC hardware decoder (a separate chip block, not CUDA cores)
//        -> NV12 frame already in GPU memory -> our kernel reads it directly
//
// No CPU pixel work, no h2d copy of the frame. Only the compressed packets
// (a few KB per frame) are touched by the CPU.
//
// NV12 is the 4:2:0 YUV layout video codecs produce:
//   plane 0: Y (luma), W x H bytes, one per pixel
//   plane 1: UV (chroma) interleaved U,V,U,V..., W x H/2 bytes:
//            one U and one V per 2x2 block of pixels
// Each plane has a "pitch" (bytes per row) that can be larger than W, for alignment.
//
// FFmpeg headers are kept out of this header so other files don't need them.
#pragma once

#include <cstdint>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

struct AVFrame;
struct AVFormatContext;
struct AVCodecContext;
struct AVPacket;
struct AVBufferRef;

// One decoded frame living in GPU memory. Owns a reference to an FFmpeg/NVDEC
// surface: keep it until the GPU has finished reading it, then release() so
// the decoder can reuse the surface.
class GpuFrame {
public:
    GpuFrame();
    ~GpuFrame();
    GpuFrame(const GpuFrame&) = delete;
    GpuFrame& operator=(const GpuFrame&) = delete;

    void release();
    bool valid() const;
    const uint8_t* y() const;   // device pointer, luma plane
    const uint8_t* uv() const;  // device pointer, interleaved chroma plane
    int y_pitch() const;
    int uv_pitch() const;
    int width() const;
    int height() const;
    int matrix() const;         // 0 = BT.601, 1 = BT.709 (from the stream's color tags)
    bool full_range() const;    // true = 0..255 ("JPEG"), false = 16..235 ("TV/limited")

    AVFrame* av() { return frame_; }

private:
    AVFrame* frame_;
};

class NvdecReader {
public:
    // extra_surfaces: frames we may hold at the same time (pipeline slots).
    // NVDEC decodes into a fixed pool of surfaces; if we keep too many, the
    // decoder runs out and stalls, so the pool must be enlarged up front.
    NvdecReader(const std::string& url, int extra_surfaces = 2);
    ~NvdecReader();
    NvdecReader(const NvdecReader&) = delete;
    NvdecReader& operator=(const NvdecReader&) = delete;

    // Decode the next frame into `out` (releases what `out` held). False at end of stream.
    bool read(GpuFrame& out);

    int width() const { return width_; }
    int height() const { return height_; }
    double fps() const { return fps_; }
    bool live() const { return live_; }  // rtsp:// source: frames arrive in real time

private:
    AVFormatContext* fmt_ = nullptr;
    AVCodecContext* codec_ = nullptr;
    AVBufferRef* hw_device_ = nullptr;
    AVPacket* pkt_ = nullptr;
    int stream_ = -1;
    int width_ = 0, height_ = 0;
    double fps_ = 0;
    bool flushing_ = false;
    bool live_ = false;
};

// Copy an NVDEC frame back to the CPU as BGR, for drawing and writing video.
// This is the price of --output in NVDEC mode: a GPU->CPU copy of the NV12 frame
// (1.5 bytes/pixel) plus a CPU color conversion. `scratch` is reused between calls.
void download_bgr(const GpuFrame& f, cv::Mat& bgr, std::vector<uint8_t>& scratch);
