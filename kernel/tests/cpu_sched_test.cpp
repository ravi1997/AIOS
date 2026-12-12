#include "aios/kernel/sched/cpu_sched.hpp"

#include <doctest/doctest.h>

using namespace aios::kernel::sched;

namespace {

using Cpus = CpuSchedulers<8, 2>;
constexpr Budget kFull{.budget = 10, .period = 10};

}  // namespace

TEST_CASE("each CPU picks only the threads homed on it") {
    Cpus s;
    REQUIRE(s.configure(1, 0, 5, kFull));
    REQUIRE(s.configure(2, 1, 9, kFull));
    s.make_ready(1);
    s.make_ready(2);
    CHECK(s.pick(0, 0) == 1);
    CHECK(s.pick(1, 0) == 2);
    s.block(2);
    CHECK(s.pick(1, 0) == kIdle);
    CHECK(s.pick(0, 0) == 1);
}

TEST_CASE("make_ready names the CPU that must run the thread") {
    Cpus s;
    REQUIRE(s.configure(3, 1, 5, kFull));
    CHECK(s.make_ready(3) == 1);
    CHECK(s.home(3) == 1);
    CHECK(s.make_ready(4) == kNoCpu);  // never configured
    CHECK(s.home(4) == kNoCpu);
}

TEST_CASE("a thread changes CPU only while it is not ready") {
    Cpus s;
    REQUIRE(s.configure(1, 0, 5, kFull));
    s.make_ready(1);
    CHECK_FALSE(s.configure(1, 1, 5, kFull));
    CHECK(s.home(1) == 0);
    s.block(1);
    REQUIRE(s.configure(1, 1, 5, kFull));
    CHECK(s.make_ready(1) == 1);
    CHECK(s.pick(0, 0) == kIdle);
    CHECK(s.pick(1, 0) == 1);
}

TEST_CASE("out-of-range CPUs and threads are refused") {
    Cpus s;
    CHECK_FALSE(s.configure(1, 2, 5, kFull));
    CHECK_FALSE(s.configure(8, 0, 5, kFull));
    CHECK_FALSE(s.configure(1, 0, 5, Budget{.budget = 1, .period = 0}));
    CHECK(s.pick(2, 0) == kIdle);
    CHECK(s.should_preempt(2, 1, 0) == false);
}

TEST_CASE("budgets and preemption are per CPU") {
    Cpus s;
    REQUIRE(s.configure(1, 0, 5, Budget{.budget = 2, .period = 10}));
    REQUIRE(s.configure(2, 1, 5, kFull));
    s.make_ready(1);
    s.make_ready(2);
    s.charge(1, 2, 2);
    CHECK(s.remaining(1) == 0);
    CHECK(s.should_preempt(0, 1, 2));
    CHECK_FALSE(s.should_preempt(1, 2, 2));  // CPU 0's thread running out does not touch CPU 1
    CHECK(s.pick(0, 2) == kIdle);
    CHECK(s.pick(0, 10) == 1);  // next period
}
