#include "aios/kernel/smp/per_cpu.hpp"

#include <doctest/doctest.h>

#include "aios/kernel/smp/cpu_plan.hpp"

using aios::kernel::smp::PerCpu;

namespace {
struct State {
    int current = -1;
};
}  // namespace

TEST_CASE("each CPU index has its own slot, default-initialised") {
    PerCpu<State, 4> cpus;
    CHECK(cpus.at(0).current == -1);
    cpus.at(0).current = 3;
    cpus.at(2).current = 7;
    CHECK(cpus.at(0).current == 3);
    CHECK(cpus.at(1).current == -1);
    CHECK(cpus.at(2).current == 7);
}

TEST_CASE("before processors are numbered, every caller is the boot CPU") {
    PerCpu<State, 4> cpus;
    cpus.at(0).current = 5;
    CHECK(cpus.at(aios::kernel::smp::kNotStarted).current == 5);
    CHECK(cpus.valid(aios::kernel::smp::kNotStarted));
    CHECK(cpus.valid(3));
    CHECK_FALSE(cpus.valid(4));  // a processor the kernel did not start has no slot
}
