// draw.h - COCO class names and box drawing, shared by both pipelines.
#pragma once

#include <cstdio>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

#include "byte_tracker.h"
#include "common.h"

inline const char* kCocoNames[80] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"};

inline void draw(cv::Mat& img, const std::vector<Detection>& dets) {
    for (const auto& d : dets) {
        cv::Rect r(cv::Point(int(d.x1), int(d.y1)), cv::Point(int(d.x2), int(d.y2)));
        cv::rectangle(img, r, cv::Scalar(0, 255, 0), 2);
        char label[64];
        std::snprintf(label, sizeof(label), "%s %.2f", kCocoNames[d.class_id % 80], d.score);
        cv::putText(img, label, r.tl() + cv::Point(0, -4), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 255, 0), 1);
    }
}

// Tracks: one stable color per ID, label "#ID class".
inline void draw_tracks(cv::Mat& img, const std::vector<TrackedObject>& tracks) {
    for (const auto& t : tracks) {
        unsigned h = static_cast<unsigned>(t.track_id) * 2654435761u;  // spread IDs over colors
        cv::Scalar color(60 + (h & 0xFF) % 196, 60 + ((h >> 8) & 0xFF) % 196, 60 + ((h >> 16) & 0xFF) % 196);
        cv::Rect r(cv::Point(int(t.x1), int(t.y1)), cv::Point(int(t.x2), int(t.y2)));
        cv::rectangle(img, r, color, 2);
        char label[64];
        std::snprintf(label, sizeof(label), "#%d %s", t.track_id, kCocoNames[t.class_id % 80]);
        cv::putText(img, label, r.tl() + cv::Point(0, -4), cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
    }
}
