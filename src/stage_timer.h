// stage_timer.h - collect per-frame timings for each pipeline stage and
// print mean / p50 / p99. Also dumps every frame to CSV for plotting.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

class StageStats {
public:
    explicit StageStats(std::vector<std::string> order) : order_(std::move(order)) {}

    void add(const std::string& stage, double ms) { samples_[stage].push_back(ms); }

    // Table only: mean / p50 / p99 / max per row.
    void print_table() const {
        std::printf("\n%-14s %9s %9s %9s %9s %8s\n", "stage", "mean(ms)", "p50(ms)", "p99(ms)", "max(ms)", "samples");
        std::printf("-----------------------------------------------------------------\n");
        for (const auto& name : order_) {
            auto it = samples_.find(name);
            if (it == samples_.end() || it->second.empty()) continue;
            std::vector<double> v = it->second;
            std::sort(v.begin(), v.end());
            double sum = 0;
            for (double x : v) sum += x;
            std::printf("%-14s %9.3f %9.3f %9.3f %9.3f %8zu\n", name.c_str(), sum / v.size(), pct(v, 0.50),
                        pct(v, 0.99), v.back(), v.size());
        }
        std::printf("-----------------------------------------------------------------\n");
    }

    void print(int frames, double wall_seconds) const {
        print_table();
        std::printf("frames measured: %d, throughput: %.1f FPS\n", frames, frames / wall_seconds);
    }

    void write_csv(const std::string& path) const {
        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) return;
        std::fprintf(f, "frame");
        for (const auto& n : order_) std::fprintf(f, ",%s", n.c_str());
        std::fprintf(f, "\n");
        size_t n_frames = samples_.empty() ? 0 : samples_.begin()->second.size();
        for (size_t i = 0; i < n_frames; ++i) {
            std::fprintf(f, "%zu", i);
            for (const auto& n : order_) {
                auto it = samples_.find(n);
                double v = (it != samples_.end() && i < it->second.size()) ? it->second[i] : 0.0;
                std::fprintf(f, ",%.4f", v);
            }
            std::fprintf(f, "\n");
        }
        std::fclose(f);
    }

private:
    static double pct(const std::vector<double>& sorted, double p) {
        size_t idx = static_cast<size_t>(p * (sorted.size() - 1) + 0.5);
        return sorted[idx];
    }
    std::vector<std::string> order_;
    std::map<std::string, std::vector<double>> samples_;
};

// CPU wall clock in milliseconds.
inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
