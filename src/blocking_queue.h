// blocking_queue.h - bounded, thread-safe FIFO queue connecting pipeline stages.
//
// push() blocks when the queue is full  -> a slow consumer slows the producer
//                                          down (backpressure), memory stays bounded.
// pop()  blocks when the queue is empty -> an idle consumer sleeps, no busy-waiting.
// close() wakes everyone up; pop() then drains what is left and returns false.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <vector>

template <typename T>
class BlockingQueue {
public:
    explicit BlockingQueue(size_t capacity) : capacity_(capacity) {}

    // Returns false if the queue was closed (item not added).
    bool push(T item) {
        std::unique_lock<std::mutex> lock(mu_);
        not_full_.wait(lock, [&] { return closed_ || items_.size() < capacity_; });
        if (closed_) return false;
        items_.push_back(std::move(item));
        not_empty_.notify_one();
        return true;
    }

    // Returns false only when the queue is closed AND empty.
    bool pop(T& out) {
        std::unique_lock<std::mutex> lock(mu_);
        not_empty_.wait(lock, [&] { return closed_ || !items_.empty(); });
        if (items_.empty()) return false;
        out = std::move(items_.front());
        items_.pop_front();
        not_full_.notify_one();
        return true;
    }

    // Non-blocking: take an item if one is there right now.
    bool try_pop(T& out) {
        std::lock_guard<std::mutex> lock(mu_);
        if (items_.empty()) return false;
        out = std::move(items_.front());
        items_.pop_front();
        not_full_.notify_one();
        return true;
    }

    enum class PopResult { Ok, Timeout, Closed };
    // Wait for an item, but not past `deadline`.
    PopResult pop_until(T& out, std::chrono::steady_clock::time_point deadline) {
        std::unique_lock<std::mutex> lock(mu_);
        if (!not_empty_.wait_until(lock, deadline, [&] { return closed_ || !items_.empty(); }))
            return PopResult::Timeout;
        if (items_.empty()) return PopResult::Closed;
        out = std::move(items_.front());
        items_.pop_front();
        not_full_.notify_one();
        return PopResult::Ok;
    }

    void close() {
        std::lock_guard<std::mutex> lock(mu_);
        closed_ = true;
        not_empty_.notify_all();
        not_full_.notify_all();
    }

private:
    std::mutex mu_;
    std::condition_variable not_empty_, not_full_;
    std::deque<T> items_;
    size_t capacity_;
    bool closed_ = false;
};

// Stage 4d: form a batch for the GPU.
// Blocks for the FIRST item (an empty batch is useless), then keeps collecting
// until the batch is full or `timeout` has passed since the first item arrived.
//   timeout = 0: send whatever is already waiting -> lowest latency, small batches
//   larger timeout: fuller batches (more efficient GPU) but frames wait longer
// This is the same knob as "max queue delay" in inference servers like Triton.
// Returns false when the queue is closed and empty (no more work).
template <typename T>
bool collect_batch(BlockingQueue<T>& q, std::vector<T>& batch, size_t max_size,
                   std::chrono::microseconds timeout) {
    batch.clear();
    T item;
    if (!q.pop(item)) return false;
    batch.push_back(std::move(item));
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (batch.size() < max_size) {
        if (q.try_pop(item)) { batch.push_back(std::move(item)); continue; }  // already waiting: take it
        if (timeout.count() == 0) break;
        if (q.pop_until(item, deadline) != BlockingQueue<T>::PopResult::Ok) break;
        batch.push_back(std::move(item));
    }
    return true;
}
