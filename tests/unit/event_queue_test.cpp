#include "aios/sim/event_queue.hpp"

#include <vector>

#include <doctest/doctest.h>

using aios::sim::EventQueue;

TEST_CASE("events run in time order, ties in insertion order") {
    EventQueue q;
    std::vector<int> order;
    q.schedule_at(20, [&] { order.push_back(3); });
    q.schedule_at(10, [&] { order.push_back(1); });
    q.schedule_at(10, [&] { order.push_back(2); });
    CHECK(q.run() == 3);
    CHECK(order == std::vector<int>{1, 2, 3});
    CHECK(q.now() == 20);
}

TEST_CASE("events can schedule more events") {
    EventQueue q;
    int count = 0;
    q.schedule_at(1, [&] {
        ++count;
        q.schedule_after(5, [&] { ++count; });
    });
    q.run();
    CHECK(count == 2);
    CHECK(q.now() == 6);
}

TEST_CASE("run stops at the limit") {
    EventQueue q;
    q.schedule_at(5, [] {});
    q.schedule_at(50, [] {});
    CHECK(q.run(10) == 1);
    CHECK_FALSE(q.empty());
}
