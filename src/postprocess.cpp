// postprocess.cpp - YOLO output decoding and class-aware NMS.
#include "postprocess.h"

#include <algorithm>
#include <cmath>

LetterboxInfo compute_letterbox(int src_w, int src_h, int dst_w, int dst_h) {
    LetterboxInfo lb;
    lb.scale = std::min(static_cast<float>(dst_w) / src_w, static_cast<float>(dst_h) / src_h);
    float new_w = src_w * lb.scale, new_h = src_h * lb.scale;
    lb.pad_x = (dst_w - new_w) * 0.5f;
    lb.pad_y = (dst_h - new_h) * 0.5f;
    return lb;
}

float iou(const Detection& a, const Detection& b) {
    float ix1 = std::max(a.x1, b.x1), iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2), iy2 = std::min(a.y2, b.y2);
    float iw = std::max(0.f, ix2 - ix1), ih = std::max(0.f, iy2 - iy1);
    float inter = iw * ih;
    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    float uni = area_a + area_b - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

// Greedy NMS: sort by score, keep the best box, drop boxes of the SAME class
// that overlap it more than iou_threshold, repeat. O(N^2) in the worst case,
// but N is small after the confidence filter (usually < 200).
std::vector<Detection> nms(std::vector<Detection> dets, float iou_threshold, int max_keep) {
    std::sort(dets.begin(), dets.end(),
              [](const Detection& a, const Detection& b) { return a.score > b.score; });
    std::vector<Detection> keep;
    std::vector<bool> removed(dets.size(), false);
    for (size_t i = 0; i < dets.size() && static_cast<int>(keep.size()) < max_keep; ++i) {
        if (removed[i]) continue;
        keep.push_back(dets[i]);
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (!removed[j] && dets[j].class_id == dets[i].class_id &&
                iou(dets[i], dets[j]) > iou_threshold) {
                removed[j] = true;
            }
        }
    }
    return keep;
}

std::vector<Detection> postprocess_yolo(const float* output, int num_classes, int num_anchors,
                                        const LetterboxInfo& lb, int orig_w, int orig_h,
                                        const PostprocessConfig& cfg) {
    std::vector<Detection> candidates;
    candidates.reserve(256);

    for (int a = 0; a < num_anchors; ++a) {
        // Step 1: best class for this anchor. Scores for anchor a are strided
        // by num_anchors because the layout is [channel][anchor].
        const float* scores = output + 4 * num_anchors + a;
        int best_c = 0;
        float best_s = scores[0];
        for (int c = 1; c < num_classes; ++c) {
            float s = scores[c * num_anchors];
            if (s > best_s) { best_s = s; best_c = c; }
        }
        if (best_s < cfg.conf_threshold) continue;  // most anchors stop here

        // Step 2: box from network space (640x640, letterboxed) to original image.
        float cx = output[0 * num_anchors + a], cy = output[1 * num_anchors + a];
        float w = output[2 * num_anchors + a],  h = output[3 * num_anchors + a];
        Detection d;
        d.x1 = (cx - 0.5f * w - lb.pad_x) / lb.scale;
        d.y1 = (cy - 0.5f * h - lb.pad_y) / lb.scale;
        d.x2 = (cx + 0.5f * w - lb.pad_x) / lb.scale;
        d.y2 = (cy + 0.5f * h - lb.pad_y) / lb.scale;
        d.x1 = std::clamp(d.x1, 0.f, static_cast<float>(orig_w));
        d.y1 = std::clamp(d.y1, 0.f, static_cast<float>(orig_h));
        d.x2 = std::clamp(d.x2, 0.f, static_cast<float>(orig_w));
        d.y2 = std::clamp(d.y2, 0.f, static_cast<float>(orig_h));
        d.score = best_s;
        d.class_id = best_c;
        candidates.push_back(d);
    }

    // Step 3: remove duplicate boxes for the same object.
    return nms(std::move(candidates), cfg.iou_threshold, cfg.max_detections);
}
