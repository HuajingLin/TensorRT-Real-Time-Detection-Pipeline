// test_tracker.cpp - ByteTrack, Kalman filter and assignment on synthetic scenes.
// CPU only: g++ -std=c++17 -O2 -Isrc tests/test_tracker.cpp src/byte_tracker.cpp src/kalman_filter.cpp
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <vector>

#include "byte_tracker.h"

static int failures = 0;
#define EXPECT(cond, msg)                                              \
    do {                                                               \
        if (!(cond)) { std::printf("FAIL: %s\n", msg); ++failures; }   \
        else std::printf("ok:   %s\n", msg);                           \
    } while (0)

static Detection box(float cx, float cy, float w, float h, float score, int cls = 0) {
    return {cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score, cls};
}
static const TrackedObject* find_near(const std::vector<TrackedObject>& t, float cx, float cy) {
    for (const auto& o : t)
        if (std::fabs((o.x1 + o.x2) / 2 - cx) < 25 && std::fabs((o.y1 + o.y2) / 2 - cy) < 25) return &o;
    return nullptr;
}

// Brute force over all assignments, for checking the Hungarian solver.
static float brute_best(const std::vector<float>& c, int rows, int cols, float thresh) {
    float best = std::numeric_limits<float>::infinity();
    std::vector<int> assign(rows, -1);
    std::function<void(int, std::vector<char>&, float, int)> rec = [&](int r, std::vector<char>& used, float acc, int n) {
        if (r == rows) {  // objective: maximize matches, then minimize cost (what thresholding implies)
            float score = -n * 1000.f + acc;
            best = std::min(best, score);
            return;
        }
        rec(r + 1, used, acc, n);  // leave row unmatched
        for (int j = 0; j < cols; ++j)
            if (!used[j] && c[r * cols + j] <= thresh) {
                used[j] = 1;
                rec(r + 1, used, acc + c[r * cols + j], n + 1);
                used[j] = 0;
            }
    };
    std::vector<char> used(cols, 0);
    rec(0, used, 0.f, 0);
    return best;
}

int main() {
    // ---- 1. Hungarian vs brute force -------------------------------------------
    {
        std::mt19937 rng(3);
        std::uniform_real_distribution<float> u(0, 1);
        bool ok = true;
        for (int t = 0; t < 300 && ok; ++t) {
            int rows = 1 + t % 5, cols = 1 + (t / 5) % 5;
            std::vector<float> c(rows * cols);
            for (auto& x : c) x = u(rng);
            auto r = linear_assignment(c, rows, cols, 0.7f);
            float acc = 0;
            for (auto [i, j] : r.matches) acc += c[i * cols + j];
            float got = -float(r.matches.size()) * 1000.f + acc;
            ok = std::fabs(got - brute_best(c, rows, cols, 0.7f)) < 1e-3f &&
                 r.matches.size() + r.unmatched_rows.size() == size_t(rows) &&
                 r.matches.size() + r.unmatched_cols.size() == size_t(cols);
        }
        EXPECT(ok, "Hungarian = brute-force optimum on 300 random matrices up to 5x5 (with threshold)");
    }

    // ---- 2. Kalman learns velocity -----------------------------------------------
    {
        KalmanState s = KalmanFilter::initiate(KalmanFilter::tlbr_to_xyah(0, 0, 50, 100));
        for (int f = 1; f <= 20; ++f) {
            KalmanFilter::predict(s);
            KalmanFilter::update(s, KalmanFilter::tlbr_to_xyah(5.f * f, 0, 5.f * f + 50, 100));
        }
        EXPECT(std::fabs(s.mean[4] - 5.f) < 0.5f, "Kalman estimates x-velocity of 5 px/frame");
        KalmanFilter::predict(s);
        EXPECT(std::fabs(s.mean[0] - (5.f * 21 + 25)) < 3.f, "Kalman predicts the next position");
    }

    // ---- 3. One object moving: one ID for its whole life ---------------------------
    {
        ByteTracker trk;
        std::set<int> ids;
        for (int f = 0; f < 60; ++f) {
            auto out = trk.update({box(100 + 4.f * f, 200, 40, 80, 0.8f)});
            for (auto& o : out) ids.insert(o.track_id);
        }
        EXPECT(ids.size() == 1, "single moving object keeps one ID for 60 frames");
    }

    // ---- 4. Occlusion: object missing for 8 frames, comes back -> same ID -----------
    {
        ByteTracker trk;  // 30 fps, buffer 30 frames
        int id_before = -1, id_after = -1;
        for (int f = 0; f < 40; ++f) {
            std::vector<Detection> d;
            if (f < 15 || f >= 23) d.push_back(box(100 + 5.f * f, 200, 40, 80, 0.8f));
            auto out = trk.update(d);
            if (f == 14 && !out.empty()) id_before = out[0].track_id;
            if (f == 30 && !out.empty()) id_after = out[0].track_id;
        }
        EXPECT(id_before > 0 && id_before == id_after, "occluded for 8 frames: same ID afterwards (Kalman + lost buffer)");
    }

    // ---- 5. ByteTrack's idea: low-score detections keep the track alive -------------
    {
        ByteTracker byte;
        ByteTrackConfig only_high;  // simulate a tracker that throws low scores away
        only_high.low_thresh = only_high.high_thresh;
        ByteTracker naive(only_high);
        bool byte_kept = true, naive_kept = true;
        for (int f = 0; f < 40; ++f) {
            float score = (f >= 10 && f < 30) ? 0.15f : 0.8f;  // partly occluded: low score for 20 frames
            auto d = std::vector<Detection>{box(100 + 3.f * f, 200, 40, 80, score)};
            auto a = byte.update(d), b = naive.update(d);
            if (f >= 10 && f < 30) {
                byte_kept &= !a.empty();
                naive_kept &= !b.empty();
            }
        }
        EXPECT(byte_kept && !naive_kept, "low-score frames: ByteTrack keeps the track, high-only tracker loses it");
    }

    // ---- 6. Gone longer than the buffer -> removed, new ID on return ------------------
    {
        ByteTrackConfig cfg;
        cfg.track_buffer = 10;
        ByteTracker trk(cfg);
        int first = -1, second = -1;
        for (int f = 0; f < 50; ++f) {
            std::vector<Detection> d;
            if (f < 10 || f >= 35) d.push_back(box(300, 300, 40, 80, 0.9f));
            auto out = trk.update(d);
            if (f == 9 && !out.empty()) first = out[0].track_id;
            if (f == 45 && !out.empty()) second = out[0].track_id;
        }
        EXPECT(first > 0 && second > 0 && first != second, "absent > track_buffer: old track removed, new ID");
    }

    // ---- 7. Two objects side by side, plus a different class at the same place ------
    {
        ByteTracker trk;
        std::map<int, std::set<int>> ids_per_obj;  // object index -> IDs it got
        for (int f = 0; f < 50; ++f) {
            std::vector<Detection> d = {box(100 + 4.f * f, 100, 40, 80, 0.9f, 0),
                                        box(100 + 4.f * f, 300, 40, 80, 0.9f, 0),
                                        box(500 - 4.f * f, 100, 40, 80, 0.9f, 2)};  // car crosses person 1's path
            auto out = trk.update(d);
            if (f < 2) continue;  // tracks confirm on the 2nd frame
            float xs[3] = {100 + 4.f * f, 100 + 4.f * f, 500 - 4.f * f}, ys[3] = {100, 300, 100};
            for (int k = 0; k < 3; ++k)
                if (auto* o = find_near(out, xs[k], ys[k])) {
                    int cls = k == 2 ? 2 : 0;
                    if (o->class_id == cls) ids_per_obj[k].insert(o->track_id);
                }
        }
        bool ok = ids_per_obj.size() == 3;
        for (auto& [k, s] : ids_per_obj) ok &= s.size() == 1;
        EXPECT(ok, "3 objects (one of another class crossing a path): 3 stable IDs, no swaps");
    }

    // ---- 8. False positives that appear once never become tracks ----------------------
    {
        ByteTracker trk;
        std::mt19937 rng(5);
        std::uniform_real_distribution<float> pos(50, 600);
        std::set<int> shown;
        for (int f = 0; f < 50; ++f) {
            std::vector<Detection> d = {box(200, 200, 40, 80, 0.9f)};
            if (f > 0) d.push_back(box(pos(rng), pos(rng), 30, 30, 0.5f, 5));  // random one-frame flicker
            for (auto& o : trk.update(d)) shown.insert(o.track_id);
        }
        EXPECT(shown.size() == 1, "one-frame flicker detections are never shown (need 2 matches to confirm)");
    }

    // ---- 9. Speed: 50 objects ----------------------------------------------------------
    {
        ByteTracker trk;
        std::mt19937 rng(9);
        std::uniform_real_distribution<float> jit(-2, 2);
        std::vector<std::pair<float, float>> objs;
        for (int i = 0; i < 50; ++i) objs.push_back({60.f + (i % 10) * 60, 60.f + (i / 10) * 100});
        auto t0 = std::chrono::steady_clock::now();
        size_t last = 0;
        for (int f = 0; f < 200; ++f) {
            std::vector<Detection> d;
            for (auto& [x, y] : objs) d.push_back(box(x + f + jit(rng), y + jit(rng), 30, 60, 0.85f));
            last = trk.update(d).size();
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 200;
        std::printf("      50 objects: %.3f ms per frame, %zu tracks, %d IDs created\n", ms, last, trk.total_ids());
        EXPECT(last == 50 && trk.total_ids() == 50, "50 objects over 200 frames: exactly 50 IDs");
    }

    std::printf(failures ? "\n%d test(s) FAILED\n" : "\nall tests passed\n", failures);
    return failures ? 1 : 0;
}
