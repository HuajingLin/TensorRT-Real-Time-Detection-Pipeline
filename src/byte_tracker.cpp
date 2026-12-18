// byte_tracker.cpp
#include "byte_tracker.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

constexpr float kNoMatch = 1e5f;  // cost for pairs that must never match

float iou_tlbr(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    float iw = std::max(0.f, std::min(a[2], b[2]) - std::max(a[0], b[0]));
    float ih = std::max(0.f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
    float inter = iw * ih;
    float uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

using Track = ByteTracker::Track;
using State = ByteTracker::State;

// Cost matrix between tracks (predicted boxes) and detections.
std::vector<float> cost_matrix(const std::vector<Track*>& tracks, const std::vector<Track*>& dets,
                               bool fuse_score, bool class_aware) {
    std::vector<float> c(tracks.size() * dets.size());
    for (size_t i = 0; i < tracks.size(); ++i)
        for (size_t j = 0; j < dets.size(); ++j) {
            float sim = iou_tlbr(tracks[i]->tlbr(), dets[j]->tlbr());
            if (fuse_score) sim *= dets[j]->score;
            float cost = 1.f - sim;
            if (class_aware && tracks[i]->class_id != dets[j]->class_id) cost = kNoMatch;
            c[i * dets.size() + j] = cost;
        }
    return c;
}

}  // namespace

// ---- Hungarian algorithm ------------------------------------------------------
// Classic potentials formulation for n <= m (each row gets a column), O(n^2 m).
// Costs above thresh are raised to a large value first, so the optimum never
// trades a good match for a forbidden one; then those pairs are dropped.
AssignResult linear_assignment(const std::vector<float>& cost_in, int rows, int cols, float thresh) {
    AssignResult res;
    if (rows == 0 || cols == 0) {
        for (int i = 0; i < rows; ++i) res.unmatched_rows.push_back(i);
        for (int j = 0; j < cols; ++j) res.unmatched_cols.push_back(j);
        return res;
    }
    const bool transpose = rows > cols;
    const int n = transpose ? cols : rows, m = transpose ? rows : cols;
    auto cost = [&](int i, int j) {  // 1-based, in the (possibly transposed) n x m problem
        float c = transpose ? cost_in[(j - 1) * cols + (i - 1)] : cost_in[(i - 1) * cols + (j - 1)];
        return c > thresh ? kNoMatch : c;
    };
    const double INF = std::numeric_limits<double>::infinity();
    std::vector<double> u(n + 1, 0), v(m + 1, 0), minv(m + 1);
    std::vector<int> p(m + 1, 0), way(m + 1, 0);  // p[j] = row assigned to column j
    std::vector<char> used(m + 1);
    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::fill(minv.begin(), minv.end(), INF);
        std::fill(used.begin(), used.end(), 0);
        do {
            used[j0] = 1;
            int i0 = p[j0], j1 = 0;
            double delta = INF;
            for (int j = 1; j <= m; ++j)
                if (!used[j]) {
                    double cur = cost(i0, j) - u[i0] - v[j];
                    if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
                    if (minv[j] < delta) { delta = minv[j]; j1 = j; }
                }
            for (int j = 0; j <= m; ++j)
                if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
                else minv[j] -= delta;
            j0 = j1;
        } while (p[j0] != 0);
        do { int j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
    }
    std::vector<char> row_done(rows, 0), col_done(cols, 0);
    for (int j = 1; j <= m; ++j) {
        if (p[j] == 0) continue;
        int r = transpose ? j - 1 : p[j] - 1;
        int c = transpose ? p[j] - 1 : j - 1;
        if (cost_in[r * cols + c] <= thresh) {
            res.matches.emplace_back(r, c);
            row_done[r] = col_done[c] = 1;
        }
    }
    for (int i = 0; i < rows; ++i) if (!row_done[i]) res.unmatched_rows.push_back(i);
    for (int j = 0; j < cols; ++j) if (!col_done[j]) res.unmatched_cols.push_back(j);
    return res;
}

// ---- ByteTracker ---------------------------------------------------------------

std::array<float, 4> ByteTracker::Track::tlbr() const {
    if (state == State::New) return {det[0], det[1], det[2], det[3]};
    return KalmanFilter::state_to_tlbr(kf);
}

ByteTracker::ByteTracker(ByteTrackConfig cfg) : cfg_(cfg) {
    // Keep lost tracks for track_buffer frames at 30 fps, scaled to the real rate.
    max_time_lost_ = std::max(1, static_cast<int>(cfg_.frame_rate / 30.f * cfg_.track_buffer));
}

std::vector<TrackedObject> ByteTracker::update(const std::vector<Detection>& detections) {
    ++frame_id_;

    // Detections -> candidate tracks, split by score.
    std::vector<Track> high, low;
    for (const auto& d : detections) {
        if (d.score < cfg_.low_thresh) continue;
        Track t;
        t.det[0] = d.x1; t.det[1] = d.y1; t.det[2] = d.x2; t.det[3] = d.y2;
        t.score = d.score;
        t.class_id = d.class_id;
        (d.score >= cfg_.high_thresh ? high : low).push_back(t);
    }

    // Existing tracks: confirmed ones + lost ones form the pool; unconfirmed
    // (seen only once) are handled separately and more strictly.
    std::vector<Track> pool, unconfirmed;
    for (auto& t : tracked_) (t.activated ? pool : unconfirmed).push_back(t);
    for (auto& t : lost_) pool.push_back(t);
    for (auto& t : pool) KalmanFilter::predict(t.kf, t.state != State::Tracked);
    for (auto& t : unconfirmed) KalmanFilter::predict(t.kf, false);

    auto ptrs = [](std::vector<Track>& v) {
        std::vector<Track*> p;
        for (auto& t : v) p.push_back(&t);
        return p;
    };
    auto apply_match = [&](Track& trk, const Track& det) {
        KalmanFilter::update(trk.kf, KalmanFilter::tlbr_to_xyah(det.det[0], det.det[1], det.det[2], det.det[3]));
        if (trk.state == State::Tracked) ++trk.tracklet_len;
        else trk.tracklet_len = 0;  // re-found after being lost: same ID
        trk.state = State::Tracked;
        trk.activated = true;
        trk.score = det.score;
        trk.frame_id = frame_id_;
    };

    // Round 1: all pool tracks vs HIGH detections.
    std::vector<Track*> pool_p = ptrs(pool), high_p = ptrs(high);
    auto r1 = linear_assignment(cost_matrix(pool_p, high_p, cfg_.fuse_score, cfg_.class_aware),
                                int(pool_p.size()), int(high_p.size()), cfg_.match_thresh);
    for (auto [i, j] : r1.matches) apply_match(*pool_p[i], *high_p[j]);

    // Round 2 (ByteTrack): still-unmatched TRACKED tracks vs LOW detections. Pure IoU.
    std::vector<Track*> remain;
    for (int i : r1.unmatched_rows)
        if (pool_p[i]->state == State::Tracked) remain.push_back(pool_p[i]);
    std::vector<Track*> low_p = ptrs(low);
    auto r2 = linear_assignment(cost_matrix(remain, low_p, false, cfg_.class_aware), int(remain.size()),
                                int(low_p.size()), 0.5f);
    for (auto [i, j] : r2.matches) apply_match(*remain[i], *low_p[j]);
    for (int i : r2.unmatched_rows) remain[i]->state = State::Lost;  // keeps its last frame_id

    // Round 3: unconfirmed tracks vs HIGH detections left over from round 1. Stricter.
    std::vector<Track*> high_left, unconf_p = ptrs(unconfirmed);
    for (int j : r1.unmatched_cols) high_left.push_back(high_p[j]);
    auto r3 = linear_assignment(cost_matrix(unconf_p, high_left, cfg_.fuse_score, cfg_.class_aware),
                                int(unconf_p.size()), int(high_left.size()), 0.7f);
    for (auto [i, j] : r3.matches) apply_match(*unconf_p[i], *high_left[j]);
    for (int i : r3.unmatched_rows) unconf_p[i]->state = State::Removed;  // seen once, then gone

    // New tracks from confident detections nobody claimed.
    std::vector<Track> fresh;
    for (int j : r3.unmatched_cols) {
        Track t = *high_left[j];
        if (t.score < cfg_.new_track_thresh) continue;
        t.kf = KalmanFilter::initiate(KalmanFilter::tlbr_to_xyah(t.det[0], t.det[1], t.det[2], t.det[3]));
        t.id = next_id_++;
        t.state = State::Tracked;
        t.activated = (frame_id_ == 1);  // confirmed immediately only on the first frame
        t.frame_id = t.start_frame = frame_id_;
        fresh.push_back(t);
    }

    // Rebuild the track lists.
    tracked_.clear();
    lost_.clear();
    for (auto* group : {&pool, &unconfirmed, &fresh})
        for (auto& t : *group) {
            if (t.state == State::Tracked) tracked_.push_back(t);
            else if (t.state == State::Lost && frame_id_ - t.frame_id <= max_time_lost_) lost_.push_back(t);
        }

    // Remove duplicates: a lost track and a tracked track covering the same object
    // (IoU > 0.85). Keep the one that has existed longer.
    std::vector<char> drop_t(tracked_.size(), 0), drop_l(lost_.size(), 0);
    for (size_t i = 0; i < tracked_.size(); ++i)
        for (size_t j = 0; j < lost_.size(); ++j)
            if (1.f - iou_tlbr(tracked_[i].tlbr(), lost_[j].tlbr()) < 0.15f) {
                int age_t = tracked_[i].frame_id - tracked_[i].start_frame;
                int age_l = lost_[j].frame_id - lost_[j].start_frame;
                (age_t > age_l ? drop_l[j] : drop_t[i]) = 1;
            }
    auto compact = [](std::vector<Track>& v, const std::vector<char>& drop) {
        std::vector<Track> out;
        for (size_t i = 0; i < v.size(); ++i) if (!drop[i]) out.push_back(v[i]);
        v.swap(out);
    };
    compact(tracked_, drop_t);
    compact(lost_, drop_l);

    std::vector<TrackedObject> out;
    for (const auto& t : tracked_) {
        if (!t.activated) continue;  // not shown until confirmed
        auto b = t.tlbr();
        out.push_back({t.id, t.class_id, t.score, b[0], b[1], b[2], b[3]});
    }
    return out;
}
