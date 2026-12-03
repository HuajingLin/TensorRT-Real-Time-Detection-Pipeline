# TensorRT Real-Time Detection Pipeline — Stage 1 (serial baseline)

A C++ pipeline: **video → decode → GPU preprocess → TensorRT YOLO11n → postprocess (NMS) → output**,
with a timing breakdown for every stage.

Stage 1 is deliberately **serial**: each frame finishes completely before the next one starts.
That makes every stage easy to measure. The later stages make it fast.

## Run it (Google Colab, T4)

1. On Colab, pick the **T4 GPU** runtime.
2. install TensorRT, export the model, build, and run.

If `scripts/setup_colab.sh` fails, it is usually a TensorRT package version mismatch after a
Colab update. Copy the error and we will fix it.

## Files

|           File               | What it does                                                     |
|------------------------------|------------------------------------------------------------------|
| `scripts/export_onnx.py`     | PyTorch YOLO11n → ONNX (static 1x3x640x640)                      |
| `src/build_engine.cpp`       | ONNX → TensorRT engine (FP32 or `--fp16`)                        |
| `src/trt_detector.*`         | Loads the engine, owns GPU input/output buffers, runs `enqueueV3`|
| `src/preprocess.cu`          | One fused CUDA kernel: letterbox + BGR→RGB + /255 + HWC→CHW      |
| `src/postprocess.*`          | Decodes the [1,84,8400] output, maps boxes back, class-aware NMS |
| `src/stage_timer.h`          | mean / p50 / p99 per stage, CSV dump                             |
| `src/main.cpp`               | The loop that connects everything and times it                   |
| `tests/test_postprocess.cpp` | CPU unit test for decoding + NMS (runs anywhere)                 |
| `scripts/plot_timings.py`    | Stacked bar chart: where the time goes                           |

## Data flow — one frame

```
 video file / RTSP
      │  compressed H.264 bitstream
      ▼
 [1] decode          CPU (FFmpeg via OpenCV)   → cv::Mat, BGR uint8, H×W×3   (1280x720 ≈ 2.8 MB)
      ▼
 [2] h2d             PCIe copy, CPU → GPU      → d_frame (same bytes, now in GPU memory)
      ▼
 [3] preprocess      GPU, 1 kernel             → float 1×3×640×640 (≈ 4.9 MB), RGB, 0..1, CHW
      ▼
 [4] inference       GPU, TensorRT             → float 1×84×8400 (≈ 2.8 MB)
      ▼
 [5] d2h             PCIe copy, GPU → CPU      → pinned host buffer
      ▼
 [6] postprocess     CPU                       → ~10s of boxes in original-image coordinates
      ▼
 [7] draw_write      CPU (draw + encode mp4)   → output video (optional)
```

`end_to_end` = time from "start reading the frame" to "result ready (and written)".
In this serial version, `end_to_end` ≈ sum of all stages, and throughput ≈ 1000 / end_to_end FPS.