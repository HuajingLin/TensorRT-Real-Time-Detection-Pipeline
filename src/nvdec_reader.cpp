// nvdec_reader.cpp - FFmpeg (libavformat + libavcodec) with the CUDA hwaccel.
#include "nvdec_reader.h"

#include <cuda.h>  // driver API: cuCtxGetCurrent
#include <cuda_runtime.h>

#include <cstdio>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/dict.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/pixdesc.h>
}

#define CUDA_CHECK_RT(call)                                                                   \
    do {                                                                                      \
        cudaError_t e = (call);                                                               \
        if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e)); \
    } while (0)

static std::string av_err(int code) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(code, buf, sizeof(buf));
    return buf;
}

// ---- GpuFrame -----------------------------------------------------------------

GpuFrame::GpuFrame() : frame_(av_frame_alloc()) {}
GpuFrame::~GpuFrame() { av_frame_free(&frame_); }
void GpuFrame::release() { av_frame_unref(frame_); }
bool GpuFrame::valid() const { return frame_->data[0] != nullptr; }
const uint8_t* GpuFrame::y() const { return frame_->data[0]; }
const uint8_t* GpuFrame::uv() const { return frame_->data[1]; }
int GpuFrame::y_pitch() const { return frame_->linesize[0]; }
int GpuFrame::uv_pitch() const { return frame_->linesize[1]; }
int GpuFrame::width() const { return frame_->width; }
int GpuFrame::height() const { return frame_->height; }
int GpuFrame::matrix() const { return frame_->colorspace == AVCOL_SPC_BT709 ? 1 : 0; }
bool GpuFrame::full_range() const { return frame_->color_range == AVCOL_RANGE_JPEG; }

// ---- NvdecReader --------------------------------------------------------------

// FFmpeg asks which output pixel format we want; pick CUDA (frames stay on the GPU).
static AVPixelFormat pick_cuda_format(AVCodecContext*, const AVPixelFormat* formats) {
    for (const AVPixelFormat* p = formats; *p != AV_PIX_FMT_NONE; ++p)
        if (*p == AV_PIX_FMT_CUDA) return *p;
    std::fprintf(stderr, "NVDEC: this stream cannot be decoded to CUDA frames\n");
    return AV_PIX_FMT_NONE;
}

NvdecReader::NvdecReader(const std::string& url, int extra_surfaces) {
    // 1. Demuxer: opens the file/stream and splits it into compressed packets.
    // Live RTSP cameras: use TCP (no lost UDP packets -> no corrupted frames) and
    // a 5 s timeout so a dead camera doesn't hang the program forever.
    AVDictionary* opts = nullptr;
    live_ = url.rfind("rtsp://", 0) == 0;
    if (live_) {
        av_dict_set(&opts, "rtsp_transport", "tcp", 0);
        av_dict_set(&opts, "timeout", "5000000", 0);  // microseconds
    }
    int r = avformat_open_input(&fmt_, url.c_str(), nullptr, &opts);
    av_dict_free(&opts);
    if (r < 0) throw std::runtime_error("NVDEC: cannot open " + url + ": " + av_err(r));
    if ((r = avformat_find_stream_info(fmt_, nullptr)) < 0)
        throw std::runtime_error("NVDEC: no stream info: " + av_err(r));
    const AVCodec* codec = nullptr;
    stream_ = av_find_best_stream(fmt_, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
    if (stream_ < 0 || !codec) throw std::runtime_error("NVDEC: no video stream in " + url);

    // 2. Check that this codec (H.264, HEVC, ...) supports the CUDA hwaccel.
    bool supported = false;
    for (int i = 0;; ++i) {
        const AVCodecHWConfig* cfg = avcodec_get_hw_config(codec, i);
        if (!cfg) break;
        if ((cfg->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) && cfg->device_type == AV_HWDEVICE_TYPE_CUDA)
            supported = true;
    }
    if (!supported) throw std::runtime_error(std::string("NVDEC: codec ") + codec->name + " has no CUDA support");

    codec_ = avcodec_alloc_context3(codec);
    avcodec_parameters_to_context(codec_, fmt_->streams[stream_]->codecpar);
    codec_->get_format = pick_cuda_format;
    codec_->extra_hw_frames = extra_surfaces;  // we hold up to this many frames at once
    codec_->thread_count = 1;                  // hardware does the work; no CPU decode threads

    // 3. CUDA device for FFmpeg: hand it OUR context, so NVDEC's frames live in the
    //    same CUDA context as our kernels and TensorRT, and their device pointers
    //    are directly usable.
    //    (av_hwdevice_ctx_create with AV_CUDA_USE_PRIMARY_CONTEXT would also share
    //    the primary context, but FFmpeg insists on the BLOCKING_SYNC context flag
    //    and refuses when TensorRT has already started the context with default
    //    flags: "Primary context already active with incompatible flags".)
    CUDA_CHECK_RT(cudaFree(nullptr));  // make sure the runtime's primary context exists and is current
    CUcontext cu_ctx = nullptr;
    if (cuCtxGetCurrent(&cu_ctx) != CUDA_SUCCESS || !cu_ctx)
        throw std::runtime_error("NVDEC: no current CUDA context");
    hw_device_ = av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_CUDA);
    auto* dev = reinterpret_cast<AVHWDeviceContext*>(hw_device_->data);
    auto* cuda = static_cast<AVCUDADeviceContext*>(dev->hwctx);
    cuda->cuda_ctx = cu_ctx;  // FFmpeg uses (and will not destroy) a context it did not create
    if ((r = av_hwdevice_ctx_init(hw_device_)) < 0)
        throw std::runtime_error("NVDEC: cannot init CUDA device: " + av_err(r));
    codec_->hw_device_ctx = av_buffer_ref(hw_device_);

    if ((r = avcodec_open2(codec_, codec, nullptr)) < 0)
        throw std::runtime_error("NVDEC: cannot open decoder: " + av_err(r));

    pkt_ = av_packet_alloc();
    width_ = codec_->width;
    height_ = codec_->height;
    AVRational fr = av_guess_frame_rate(fmt_, fmt_->streams[stream_], nullptr);
    fps_ = fr.den ? av_q2d(fr) : 0;
    std::printf("NVDEC: %s %dx%d @ %.1f fps (hardware decode to GPU memory)\n", codec->name, width_, height_, fps_);
}

NvdecReader::~NvdecReader() {
    av_packet_free(&pkt_);
    avcodec_free_context(&codec_);
    av_buffer_unref(&hw_device_);
    avformat_close_input(&fmt_);
}

bool NvdecReader::read(GpuFrame& out) {
    out.release();
    while (true) {
        // A decoder is a queue: packets go in, frames come out, not 1:1 in time
        // (B-frames are reordered). Ask for a frame first; feed packets until one appears.
        int r = avcodec_receive_frame(codec_, out.av());
        if (r == 0) {
            if (out.av()->format != AV_PIX_FMT_CUDA) {
                std::fprintf(stderr, "NVDEC: got a CPU frame (%s); hardware decode not active\n",
                             av_get_pix_fmt_name(static_cast<AVPixelFormat>(out.av()->format)));
                return false;
            }
            auto* frames = reinterpret_cast<AVHWFramesContext*>(out.av()->hw_frames_ctx->data);
            if (frames->sw_format != AV_PIX_FMT_NV12) {
                std::fprintf(stderr, "NVDEC: surface format %s not supported (8-bit NV12 only)\n",
                             av_get_pix_fmt_name(frames->sw_format));
                return false;
            }
            // Safety: FFmpeg copies the decoded surface into this frame on the
            // default stream. Wait for that copy before other streams read it.
            // (Waits only for default-stream work, not for our pipeline streams.)
            cudaStreamSynchronize(cudaStreamLegacy);
            return true;
        }
        if (r == AVERROR_EOF) return false;
        if (r != AVERROR(EAGAIN)) {
            std::fprintf(stderr, "NVDEC: decode error: %s\n", av_err(r).c_str());
            return false;
        }
        if (flushing_) return false;
        r = av_read_frame(fmt_, pkt_);
        if (r < 0) {  // end of file: send a "flush" so buffered frames come out
            avcodec_send_packet(codec_, nullptr);
            flushing_ = true;
            continue;
        }
        if (pkt_->stream_index == stream_) avcodec_send_packet(codec_, pkt_);
        av_packet_unref(pkt_);
    }
}

void download_bgr(const GpuFrame& f, cv::Mat& bgr, std::vector<uint8_t>& scratch) {
    const int w = f.width(), h = f.height();
    scratch.resize(size_t(w) * h * 3 / 2);  // NV12: Y plane + half-height UV plane, packed (pitch = width)
    // cudaMemcpy2D copies row by row, so it removes the pitch padding.
    CUDA_CHECK_RT(cudaMemcpy2D(scratch.data(), w, f.y(), f.y_pitch(), w, h, cudaMemcpyDeviceToHost));
    CUDA_CHECK_RT(cudaMemcpy2D(scratch.data() + size_t(w) * h, w, f.uv(), f.uv_pitch(), w, h / 2,
                               cudaMemcpyDeviceToHost));
    cv::Mat nv12(h * 3 / 2, w, CV_8UC1, scratch.data());
    // Our streams have BT.601 / limited tags in practice; OpenCV's NV12 converter uses the same.
    cv::cvtColor(nv12, bgr, cv::COLOR_YUV2BGR_NV12);
}
