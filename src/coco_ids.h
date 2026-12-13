// coco_ids.h - YOLO's 80 contiguous class indices -> official COCO category ids.
// COCO's ids run 1..90 with 10 gaps (ids of categories dropped from the
// original 91-category list), so class 11 ("stop sign") is COCO id 13, etc.
// Getting this wrong silently gives near-zero mAP for most classes.
#pragma once

inline constexpr int kCoco80to91[80] = {
    1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90};
