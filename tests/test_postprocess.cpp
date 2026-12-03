// test_postprocess.cpp - checks letterbox math, decoding and NMS on
// hand-made data. Runs on any CPU: g++ -std=c++17 -Isrc tests/test_postprocess.cpp src/postprocess.cpp
#include <cmath>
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

    std::printf(failures ? "\n%d test(s) FAILED\n" : "\nall tests passed\n", failures);
    return failures ? 1 : 0;
}
