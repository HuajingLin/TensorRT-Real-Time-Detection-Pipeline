// postprocess.h - decode YOLOv8/YOLO11 raw output + NMS (CPU, pure C++).
#pragma once

#include <vector>

#include "common.h"

struct PostprocessConfig {
    float conf_threshold = 0.25f;
    float iou_threshold = 0.45f;
    int max_detections = 300;
    // Keep only the top-K candidates (by score) before NMS. Irrelevant at
    // conf 0.25 (a few dozen candidates), but essential for mAP evaluation at
    // conf 0.001, where thousands of anchors pass the threshold.
    int max_candidates = 3000;
};

// Raw output layout from Ultralytics YOLOv8 / YOLO11 ONNX export:
//   shape [1, 4 + num_classes, num_anchors], e.g. [1, 84, 8400]
//   rows 0..3 : cx, cy, w, h   (network-input pixels, i.e. 640x640 space)
//   rows 4..  : per-class scores, already sigmoid-ed (no objectness term)
// Note: "channel-major": all cx values first, then all cy values, etc.
std::vector<Detection> postprocess_yolo(const float* output, int num_classes, int num_anchors,
                                        const LetterboxInfo& lb, int orig_w, int orig_h,
                                        const PostprocessConfig& cfg);

// Last CPU step shared by the CPU and GPU paths: cap the candidate list at
// cfg.max_candidates (highest scores kept), then class-aware NMS.
std::vector<Detection> finalize_candidates(std::vector<Detection> candidates, const PostprocessConfig& cfg);

// Exposed for unit tests.
float iou(const Detection& a, const Detection& b);
std::vector<Detection> nms(std::vector<Detection> dets, float iou_threshold, int max_keep);
