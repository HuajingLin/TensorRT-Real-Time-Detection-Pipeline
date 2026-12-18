// test_queue.cpp - BlockingQueue under real threads: order, backpressure, close.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

#include "blocking_queue.h"

int main() {
    int failures = 0;
    auto expect = [&](bool c, const char* m) { std::printf("%s %s\n", c ? "ok:  " : "FAIL:", m); failures += !c; };

    // 1. A 3-stage chain keeps FIFO order and loses nothing.
    const int N = 100000;
    BlockingQueue<int> a(4), b(4);
    std::vector<int> got;
    std::thread producer([&] { for (int i = 0; i < N; ++i) a.push(i); a.close(); });
    std::thread middle([&] { int v; while (a.pop(v)) b.push(v * 2); b.close(); });
    int v;
    while (b.pop(v)) got.push_back(v);
    producer.join(); middle.join();
    bool order_ok = got.size() == size_t(N);
    for (int i = 0; order_ok && i < N; ++i) order_ok = got[i] == 2 * i;
    expect(order_ok, "100000 items through 2 bounded queues, order kept");

    // 2. Backpressure: producer blocks when the queue is full.
    BlockingQueue<int> q(2);
    std::atomic<int> pushed{0};
    std::thread p2([&] { for (int i = 0; i < 5; ++i) { q.push(i); ++pushed; } });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    expect(pushed == 2, "producer stopped at capacity 2 while nobody pops");
    for (int i = 0; i < 5; ++i) q.pop(v);
    p2.join();
    expect(pushed == 5, "producer resumed after consumer popped");

    // 3. close() wakes a blocked consumer.
    BlockingQueue<int> c(1);
    std::thread waiter([&] { int x; bool r = c.pop(x); expect(!r, "pop returns false after close on empty queue"); });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    c.close();
    waiter.join();

    // 4. collect_batch: full batch when items are already waiting.
    {
        BlockingQueue<int> bq(64);
        for (int i = 0; i < 10; ++i) bq.push(i);
        std::vector<int> b;
        collect_batch(bq, b, 4, std::chrono::microseconds(0));
        expect(b.size() == 4 && b[0] == 0 && b[3] == 3, "collect_batch: 4 waiting items -> batch of 4, in order");
    }
    // 5. collect_batch with timeout 0 does not wait for stragglers.
    {
        BlockingQueue<int> bq(64);
        bq.push(1);
        std::vector<int> b;
        auto t0 = std::chrono::steady_clock::now();
        collect_batch(bq, b, 8, std::chrono::microseconds(0));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        expect(b.size() == 1 && ms < 5, "collect_batch timeout 0: sends the single waiting item at once");
    }
    // 6. collect_batch waits up to the timeout and picks up late items, then stops.
    {
        BlockingQueue<int> bq(64);
        std::thread prod([&] {
            bq.push(0);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            bq.push(1);   // arrives within the 30 ms window
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
            bq.push(2);   // arrives after the window
            bq.close();
        });
        std::vector<int> b;
        auto t0 = std::chrono::steady_clock::now();
        collect_batch(bq, b, 8, std::chrono::milliseconds(30));
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        expect(b.size() == 2 && ms >= 25 && ms < 70, "collect_batch timeout 30 ms: takes the late item, stops at the deadline");
        collect_batch(bq, b, 8, std::chrono::milliseconds(30));
        expect(b.size() == 1 && b[0] == 2, "next batch gets the item that came after the deadline");
        expect(!collect_batch(bq, b, 8, std::chrono::milliseconds(30)), "closed and empty -> returns false");
        prod.join();
    }

    std::printf(failures ? "\n%d FAILED\n" : "\nall tests passed\n", failures);
    return failures ? 1 : 0;
}
