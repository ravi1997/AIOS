#include "aios/kernel/sched/sched.hpp"

#include <cstdint>
#include <vector>

#include <doctest/doctest.h>

using namespace aios::kernel::sched;

namespace {

using Sched = Scheduler<8>;
constexpr Budget kFull{.budget = 10, .period = 10};

}  // namespace

TEST_CASE("nothing ready means nothing to run") {
    Sched s;
    CHECK(s.pick(0) == kIdle);
}

TEST_CASE("higher priority runs first; equal priority is FIFO") {
    Sched s;
    s.configure(1, 5, kFull);
    s.configure(2, 9, kFull);
    s.configure(3, 5, kFull);
    s.make_ready(1);
    s.make_ready(3);
    s.make_ready(2);
    CHECK(s.pick(0) == 2);
    s.block(2);
    CHECK(s.pick(0) == 1);
    s.block(1);
    CHECK(s.pick(0) == 3);
}

TEST_CASE("pick does not dequeue; a running thread stays ready until it blocks or is preempted") {
    Sched s;
    s.configure(1, 5, kFull);
    s.make_ready(1);
    CHECK(s.pick(0) == 1);
    CHECK(s.pick(0) == 1);
}

TEST_CASE("a thread that used up its budget waits for the next period") {
    Sched s;
    s.configure(1, 5, Budget{.budget = 3, .period = 10});
    s.configure(2, 1, kFull);
    s.make_ready(1);
    s.make_ready(2);
    CHECK(s.pick(0) == 1);
    s.charge(1, 3, 3);
    CHECK(s.remaining(1) == 0);
    CHECK(s.pick(3) == 2);  // depleted, so the lower priority thread runs
    CHECK(s.pick(9) == 2);
    CHECK(s.pick(10) == 1);  // replenished at the start of its next period
    CHECK(s.remaining(1) == 3);
}

TEST_CASE("round robin among equals: a depleted thread goes to the back of its priority") {
    Sched s;
    s.configure(1, 5, Budget{.budget = 2, .period = 4});
    s.configure(2, 5, Budget{.budget = 2, .period = 4});
    s.make_ready(1);
    s.make_ready(2);
    std::vector<ThreadId> order;
    for (Tick now = 0; now < 8; ++now) {
        const ThreadId t = s.pick(now);
        order.push_back(t);
        if (t != kIdle) {
            s.charge(t, 1, now + 1);
        }
    }
    CHECK(order == std::vector<ThreadId>{1, 1, 2, 2, 1, 1, 2, 2});
}

TEST_CASE("should_preempt when the runner is depleted or a higher priority thread is ready") {
    Sched s;
    s.configure(1, 5, Budget{.budget = 2, .period = 100});
    s.configure(2, 9, kFull);
    s.make_ready(1);
    CHECK_FALSE(s.should_preempt(1, 0));
    s.charge(1, 2, 2);
    CHECK(s.should_preempt(1, 2));
    s.configure(1, 5, kFull);
    s.make_ready(2);
    CHECK(s.should_preempt(1, 2));
}

TEST_CASE("should_preempt hands the CPU to an equal-priority thread that pick() now prefers") {
    Sched s;
    s.configure(1, 3, Budget{.budget = 2, .period = 2});
    s.configure(2, 3, Budget{.budget = 2, .period = 2});
    s.make_ready(1);
    s.make_ready(2);
    REQUIRE(s.pick(0) == 1);
    s.charge(1, 2, 2);  // used up its budget, then got a fresh one as the next period began
    REQUIRE(s.pick(2) == 2);
    CHECK(s.should_preempt(1, 2));
    CHECK_FALSE(s.should_preempt(2, 2));
}

TEST_CASE("an unconfigured thread never runs") {
    Sched s;
    s.make_ready(4);
    CHECK(s.pick(0) == kIdle);
}

TEST_CASE("the same calls give the same schedule (replay)") {
    auto run = [] {
        Sched s;
        s.configure(1, 3, Budget{.budget = 3, .period = 7});
        s.configure(2, 3, Budget{.budget = 2, .period = 5});
        s.configure(3, 1, Budget{.budget = 5, .period = 5});
        for (ThreadId t = 1; t <= 3; ++t) {
            s.make_ready(t);
        }
        std::vector<ThreadId> order;
        for (Tick now = 0; now < 40; ++now) {
            const ThreadId t = s.pick(now);
            order.push_back(t);
            if (t != kIdle) {
                s.charge(t, 1, now + 1);
            }
        }
        return order;
    };
    CHECK(run() == run());
}
