// byte_tracker.h - ByteTrack multi-object tracking (Zhang et al., 2022), in C++.
//
// The detector gives boxes per frame with no identity. The tracker gives each
// object a stable ID across frames.
//
// Per frame:
//   1. Predict where every existing track should be now (Kalman filter).
//   2. Split detections: HIGH score (>= high_thresh) and LOW score (low..high).
//   3. Match tracks to HIGH detections (cost = 1 - IoU x score, optimal assignment).
//   4. ByteTrack's key idea: match the tracks still unmatched to LOW detections.
//      An occluded or blurred object often gets a low score; most trackers throw
//      those boxes away and lose the object. ByteTrack uses them to keep the track.
//   5. Unmatched tracks become "lost" (kept for track_buffer frames, then removed).
//      Unmatched HIGH detections start new tracks (confirmed on their 2nd match).
//
// Class-aware: a track only matches detections of its own class.
#pragma once

#include <vector>

#include "common.h"
#include "kalman_filter.h"

struct TrackedObject {
    int track_id;
    int class_id;
    float score;
    float x1, y1, x2, y2;  // Kalman-smoothed box, original image coordinates
};

struct ByteTrackConfig {
    // Defaults follow Ultralytics' bytetrack.yaml, tuned for YOLO scores.
    float high_thresh = 0.25f;       // first association
    float low_thresh = 0.1f;         // second association uses [low, high)
    float new_track_thresh = 0.25f;  // min score to start a new track
    float match_thresh = 0.8f;       // max cost (1 - IoU*score) for a first-round match
    int track_buffer = 30;           // frames a lost track is kept, at 30 fps
    float frame_rate = 30.f;
    bool fuse_score = true;          // cost = 1 - IoU * det_score in the first round
    bool class_aware = true;
};

class ByteTracker {
public:
    explicit ByteTracker(ByteTrackConfig cfg = {});

    // Call once per frame, in order, with ALL detections down to cfg.low_thresh.
    std::vector<TrackedObject> update(const std::vector<Detection>& dets);

    int total_ids() const { return next_id_ - 1; }   // IDs ever created
    int frame() const { return frame_id_; }

    enum class State { New, Tracked, Lost, Removed };
    struct Track {
        KalmanState kf;
        int id = 0, class_id = 0;
        float score = 0.f;
        State state = State::New;
        bool activated = false;
        int frame_id = 0, start_frame = 0, tracklet_len = 0;
        float det[4] = {0, 0, 0, 0};  // the detection box (for tracks not yet started)
        std::array<float, 4> tlbr() const;
    };

private:
    ByteTrackConfig cfg_;
    int frame_id_ = 0, next_id_ = 1, max_time_lost_;
    std::vector<Track> tracked_, lost_;
};

// Optimal assignment (Hungarian / Kuhn-Munkres, O(n^3)) on a rows x cols cost
// matrix. Pairs with cost > thresh are not matched. Exposed for unit tests.
struct AssignResult {
    std::vector<std::pair<int, int>> matches;
    std::vector<int> unmatched_rows, unmatched_cols;
};
AssignResult linear_assignment(const std::vector<float>& cost, int rows, int cols, float thresh);
