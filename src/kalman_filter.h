// kalman_filter.h - constant-velocity Kalman filter for bounding boxes
// (the same model as SORT / DeepSORT / ByteTrack).
//
// State (8 numbers):       cx, cy, a, h, vcx, vcy, va, vh
//   cx, cy = box center, a = aspect ratio w/h, h = height, v* = their velocities
// Measurement (4 numbers): cx, cy, a, h   (what the detector gives us)
//
// Each frame:
//   predict(): move the box by its velocity, and grow the uncertainty
//   update():  blend the prediction with the new detection; the Kalman gain
//              decides how much to trust each, based on their uncertainties
//
// Noise is proportional to the box height: a 300-pixel-tall person can move
// more pixels per frame than a 20-pixel-tall one.
#pragma once

#include <array>

struct KalmanState {
    std::array<float, 8> mean{};
    std::array<float, 64> cov{};  // 8x8, row-major
};

class KalmanFilter {
public:
    // New track from its first measurement: zero velocity, large velocity uncertainty.
    static KalmanState initiate(const std::array<float, 4>& z);
    // One time step ahead (one frame). freeze_height_velocity: ByteTrack sets vh = 0
    // for tracks that are not currently matched, so lost boxes don't keep growing.
    static void predict(KalmanState& s, bool freeze_height_velocity = false);
    // Correct the state with a measurement z = (cx, cy, a, h).
    static void update(KalmanState& s, const std::array<float, 4>& z);

    // Box helpers
    static std::array<float, 4> tlbr_to_xyah(float x1, float y1, float x2, float y2);
    static std::array<float, 4> state_to_tlbr(const KalmanState& s);
};
