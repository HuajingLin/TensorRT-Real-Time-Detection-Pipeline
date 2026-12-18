// kalman_filter.cpp - small fixed-size matrix math, no external library.
#include "kalman_filter.h"

#include <cmath>

namespace {

constexpr float kStdPos = 1.f / 20.f;   // position noise, relative to box height
constexpr float kStdVel = 1.f / 160.f;  // velocity noise, relative to box height

inline float& at(std::array<float, 64>& m, int r, int c) { return m[r * 8 + c]; }
inline float at(const std::array<float, 64>& m, int r, int c) { return m[r * 8 + c]; }

// Invert a 4x4 symmetric positive-definite matrix (Gauss-Jordan with pivoting).
bool invert4(const float in[4][4], float out[4][4]) {
    float a[4][8];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 8; ++c) a[r][c] = c < 4 ? in[r][c] : (c - 4 == r ? 1.f : 0.f);
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        for (int r = col + 1; r < 4; ++r)
            if (std::fabs(a[r][col]) > std::fabs(a[piv][col])) piv = r;
        if (std::fabs(a[piv][col]) < 1e-12f) return false;
        if (piv != col)
            for (int c = 0; c < 8; ++c) std::swap(a[col][c], a[piv][c]);
        float d = a[col][col];
        for (int c = 0; c < 8; ++c) a[col][c] /= d;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            float f = a[r][col];
            if (f != 0.f)
                for (int c = 0; c < 8; ++c) a[r][c] -= f * a[col][c];
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) out[r][c] = a[r][c + 4];
    return true;
}

}  // namespace

std::array<float, 4> KalmanFilter::tlbr_to_xyah(float x1, float y1, float x2, float y2) {
    float w = x2 - x1, h = y2 - y1;
    if (h < 1e-3f) h = 1e-3f;
    return {x1 + 0.5f * w, y1 + 0.5f * h, w / h, h};
}

std::array<float, 4> KalmanFilter::state_to_tlbr(const KalmanState& s) {
    float h = s.mean[3], w = s.mean[2] * h;
    return {s.mean[0] - 0.5f * w, s.mean[1] - 0.5f * h, s.mean[0] + 0.5f * w, s.mean[1] + 0.5f * h};
}

KalmanState KalmanFilter::initiate(const std::array<float, 4>& z) {
    KalmanState s;
    for (int i = 0; i < 4; ++i) s.mean[i] = z[i];
    const float h = z[3];
    const float std[8] = {2 * kStdPos * h, 2 * kStdPos * h, 1e-2f, 2 * kStdPos * h,
                          10 * kStdVel * h, 10 * kStdVel * h, 1e-5f, 10 * kStdVel * h};
    for (int i = 0; i < 8; ++i) at(s.cov, i, i) = std[i] * std[i];
    return s;
}

void KalmanFilter::predict(KalmanState& s, bool freeze_height_velocity) {
    if (freeze_height_velocity) s.mean[7] = 0.f;
    const float h = s.mean[3];
    // mean = F * mean, where F adds velocity to position (dt = 1 frame)
    for (int i = 0; i < 4; ++i) s.mean[i] += s.mean[i + 4];
    // cov = F * cov * F^T + Q. With F = [[I, I], [0, I]] this is done in place:
    // rows i += rows i+4, then columns j += columns j+4.
    for (int i = 0; i < 4; ++i)
        for (int c = 0; c < 8; ++c) at(s.cov, i, c) += at(s.cov, i + 4, c);
    for (int r = 0; r < 8; ++r)
        for (int j = 0; j < 4; ++j) at(s.cov, r, j) += at(s.cov, r, j + 4);
    const float q[8] = {kStdPos * h, kStdPos * h, 1e-2f, kStdPos * h, kStdVel * h, kStdVel * h, 1e-5f, kStdVel * h};
    for (int i = 0; i < 8; ++i) at(s.cov, i, i) += q[i] * q[i];
}

void KalmanFilter::update(KalmanState& s, const std::array<float, 4>& z) {
    const float h = s.mean[3];
    // Project to measurement space: H = [I4 0], so the projection is the top-left 4x4 block.
    const float r[4] = {kStdPos * h, kStdPos * h, 1e-1f, kStdPos * h};
    float S[4][4], Sinv[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) S[i][j] = at(s.cov, i, j) + (i == j ? r[i] * r[i] : 0.f);
    if (!invert4(S, Sinv)) return;

    // Kalman gain K = P H^T S^-1 = P[:, 0:4] * S^-1   (8x4)
    float K[8][4];
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 4; ++j) {
            float acc = 0.f;
            for (int k = 0; k < 4; ++k) acc += at(s.cov, i, k) * Sinv[k][j];
            K[i][j] = acc;
        }
    // mean += K * (z - H mean)
    float innov[4];
    for (int i = 0; i < 4; ++i) innov[i] = z[i] - s.mean[i];
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 4; ++j) s.mean[i] += K[i][j] * innov[j];
    // cov -= K * H * P = K * P[0:4, :]
    std::array<float, 64> P = s.cov;
    for (int i = 0; i < 8; ++i)
        for (int c = 0; c < 8; ++c) {
            float acc = 0.f;
            for (int k = 0; k < 4; ++k) acc += K[i][k] * at(P, k, c);
            at(s.cov, i, c) -= acc;
        }
}
