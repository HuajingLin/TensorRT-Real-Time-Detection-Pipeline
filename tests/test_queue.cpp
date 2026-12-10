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

    std::printf(failures ? "\n%d FAILED\n" : "\nall tests passed\n", failures);
    return failures ? 1 : 0;
}
