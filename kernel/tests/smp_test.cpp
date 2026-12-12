#include <array>
#include <cstdint>

#include <doctest/doctest.h>

#include "aios/kernel/smp/cpu_plan.hpp"

using aios::kernel::smp::kNotStarted;
using aios::kernel::smp::plan_cpus;

TEST_CASE("the boot CPU is index 0 and application processors are numbered in firmware order") {
    const std::array<std::uint32_t, 4> lapic_ids{3, 0, 1, 7};
    std::array<std::uint32_t, 4> index{};
    const auto plan = plan_cpus(lapic_ids, 1, 8, index);
    CHECK(plan.started == 3);
    CHECK(plan.skipped == 0);
    CHECK(plan.boot_cpu_found);
    CHECK(index == std::array<std::uint32_t, 4>{1, 2, 0, 3});
}

TEST_CASE("processors beyond the kernel's limit are left parked in the bootloader") {
    const std::array<std::uint32_t, 5> lapic_ids{0, 1, 2, 3, 4};
    std::array<std::uint32_t, 5> index{};
    const auto plan = plan_cpus(lapic_ids, 0, 3, index);
    CHECK(plan.started == 2);
    CHECK(plan.skipped == 2);
    CHECK(index == std::array<std::uint32_t, 5>{0, 1, 2, kNotStarted, kNotStarted});
}

TEST_CASE("a response that does not list the boot CPU starts nothing") {
    const std::array<std::uint32_t, 2> lapic_ids{4, 5};
    std::array<std::uint32_t, 2> index{};
    const auto plan = plan_cpus(lapic_ids, 1, 8, index);
    CHECK_FALSE(plan.boot_cpu_found);
    CHECK(plan.started == 0);
    CHECK(index == std::array<std::uint32_t, 2>{kNotStarted, kNotStarted});
}

TEST_CASE("a duplicated local APIC id starts nothing") {
    const std::array<std::uint32_t, 3> lapic_ids{0, 2, 2};
    std::array<std::uint32_t, 3> index{};
    const auto plan = plan_cpus(lapic_ids, 0, 8, index);
    CHECK(plan.duplicate);
    CHECK(plan.started == 0);
}

TEST_CASE("an output span shorter than the CPU list starts nothing") {
    const std::array<std::uint32_t, 3> lapic_ids{0, 1, 2};
    std::array<std::uint32_t, 2> index{};
    const auto plan = plan_cpus(lapic_ids, 0, 8, index);
    CHECK(plan.started == 0);
}
