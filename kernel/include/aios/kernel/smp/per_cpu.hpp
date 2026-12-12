#pragma once

// One instance of T per processor, indexed by the kernel's CPU index (0 is the boot CPU). Before
// application processors are numbered, the CPU index is kNotStarted and only the boot CPU runs
// kernel code, so that index maps to the boot CPU's slot. Header-only, hosted-tested.

#include <array>
#include <cstddef>
#include <cstdint>

#include "aios/kernel/smp/cpu_plan.hpp"

namespace aios::kernel::smp {

template <class T, std::size_t MaxCpus>
class PerCpu {
public:
    /// True for an index that has a slot: a started CPU, or kNotStarted (the boot CPU early on).
    [[nodiscard]] constexpr bool valid(std::uint32_t cpu) const noexcept { return cpu == kNotStarted || cpu < MaxCpus; }

    /// The slot of processor `cpu`. An index without a slot is a kernel bug, and stops the machine
    /// rather than let two processors share state.
    constexpr T& at(std::uint32_t cpu) noexcept {
        if (cpu == kNotStarted) {
            return slots_[0];
        }
        if (cpu >= MaxCpus) {
            __builtin_trap();
        }
        return slots_[cpu];
    }

private:
    std::array<T, MaxCpus> slots_{};
};

}  // namespace aios::kernel::smp
