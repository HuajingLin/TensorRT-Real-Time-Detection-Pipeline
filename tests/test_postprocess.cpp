// test_postprocess.cpp - checks letterbox math, decoding and NMS on
// hand-made data. Runs on any CPU: g++ -std=c++17 -Isrc tests/test_postprocess.cpp src/postprocess.cpp
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <cstdio>
#include <vector>

#include "postprocess.h"

static int failures = 0;
#define EXPECT(cond, msg)                                       \
    do {                                                        \
        if (!(cond)) { std::printf("FAIL: %s\n", msg); ++failures; } \
        else std::printf("ok:   %s\n", msg);                     \
    } while (0)

static bool near(float a, float b, float tol = 1e-3f) { return std::fabs(a - b) < tol; }

// Reference: the simple global class-aware greedy NMS from Stage 1.
static std::vector<Detection> nms_reference(std::vector<Detection> d, float thr, int max_keep) {
    std::sort(d.begin(), d.end(), [](const Detection& a, const Detection& b) { return a.score > b.score; });
    std::vector<Detection> keep;
    std::vector<bool> rm(d.size(), false);
    for (size_t i = 0; i < d.size() && (int)keep.size() < max_keep; ++i) {
        if (rm[i]) continue;
        keep.push_back(d[i]);
        for (size_t j = i + 1; j < d.size(); ++j)
            if (!rm[j] && d[j].class_id == d[i].class_id && iou(d[i], d[j]) > thr) rm[j] = true;
    }
    return keep;
}

int main() {
    // 1280x720 into 640x640: scale 0.5, resized 640x360, pad_y = 140.
    LetterboxInfo lb = compute_letterbox(1280, 720, 640, 640);
    EXPECT(near(lb.scale, 0.5f) && near(lb.pad_x, 0.f) && near(lb.pad_y, 140.f), "letterbox 1280x720");

    // Fake output: 3 classes, 4 anchors -> 7 rows x 4 anchors, channel-major.
    const int C = 3, N = 4, R = 4 + C;
    std::vector<float> out(R * N, 0.f);
    auto set = [&](int a, float cx, float cy, float w, float h, int cls, float s) {
        out[0 * N + a] = cx; out[1 * N + a] = cy; out[2 * N + a] = w; out[3 * N + a] = h;
        out[(4 + cls) * N + a] = s;
    };
    // anchors 0 and 1: same object, class 0, heavy overlap -> NMS keeps one
    set(0, 320, 320, 100, 100, 0, 0.90f);
    set(1, 325, 322, 100, 100, 0, 0.80f);
    // anchor 2: same place but class 2 -> class-aware NMS keeps it
    set(2, 320, 320, 100, 100, 2, 0.70f);
    // anchor 3: below confidence threshold -> dropped
    set(3, 100, 300, 50, 50, 1, 0.10f);

    PostprocessConfig cfg;
    auto dets = postprocess_yolo(out.data(), C, N, lb, 1280, 720, cfg);
    EXPECT(dets.size() == 2, "2 detections after threshold + NMS");
    if (dets.size() == 2) {
        EXPECT(dets[0].class_id == 0 && near(dets[0].score, 0.90f), "highest score kept first");
        EXPECT(dets[1].class_id == 2, "different class not suppressed");
        // anchor 0 box in net space: x 270..370, y 270..370
        // original: x = 270/0.5 = 540..740, y = (270-140)/0.5 = 260..460
        const auto& d = dets[0];
        EXPECT(near(d.x1, 540) && near(d.x2, 740) && near(d.y1, 260) && near(d.y2, 460),
               "box mapped back to original coordinates");
    }

    Detection a{0, 0, 10, 10, 1, 0}, b{5, 0, 15, 10, 1, 0};
    EXPECT(near(iou(a, b), 50.f / 150.f), "IoU of half-overlapping boxes = 1/3");

    // Per-class NMS must give exactly the same result as the reference.
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> pos(0, 600), size(10, 120), sc(0.001f, 1.f);
    std::uniform_int_distribution<int> cls(0, 4);
    bool same = true;
    for (int trial = 0; trial < 50 && same; ++trial) {
        std::vector<Detection> d(400);
        for (auto& x : d) {
            x.x1 = pos(rng); x.y1 = pos(rng); x.x2 = x.x1 + size(rng); x.y2 = x.y1 + size(rng);
            x.score = sc(rng); x.class_id = cls(rng);
        }
        auto a = nms(d, 0.5f, 100), b = nms_reference(d, 0.5f, 100);
        same = a.size() == b.size();
        for (size_t i = 0; same && i < a.size(); ++i)
            same = a[i].score == b[i].score && a[i].class_id == b[i].class_id && a[i].x1 == b[i].x1;
    }
    EXPECT(same, "per-class NMS == reference NMS on 50 random sets of 400 boxes");

    // Candidate cap: with conf 0.001 and many anchors, keep only top-K.
    {
        const int C2 = 2, N2 = 5000;
        std::vector<float> o((4 + C2) * N2, 0.f);
        for (int i = 0; i < N2; ++i) {
            o[0 * N2 + i] = 20.f + (i % 70) * 9; o[1 * N2 + i] = 20.f + (i / 70) * 8;
            o[2 * N2 + i] = 4; o[3 * N2 + i] = 4;          // tiny boxes, no overlaps
            o[(4 + i % 2) * N2 + i] = 0.01f + 0.9f * i / N2;
        }
        PostprocessConfig c2; c2.conf_threshold = 0.001f; c2.max_candidates = 1000; c2.max_detections = 300;
        LetterboxInfo id{1.f, 0.f, 0.f};
        auto t0 = std::chrono::steady_clock::now();
        auto r = postprocess_yolo(o.data(), C2, N2, id, 640, 640, c2);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        EXPECT(r.size() == 300 && r[0].score > r[299].score, "candidate cap + max_detections at conf 0.001");
        std::printf("      (5000 anchors at conf 0.001: %.2f ms)\n", ms);
    }

    std::printf(failures ? "\n%d test(s) FAILED\n" : "\nall tests passed\n", failures);
    return failures ? 1 : 0;
}
