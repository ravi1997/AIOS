#pragma once

// Which processors the kernel starts. The bootloader lists every CPU with its local APIC id; the boot
// CPU is index 0 and the others get indices 1, 2, ... in the order the firmware lists them, up to the
// kernel's per-CPU table size. Hardware-free, so it is tested on the host.

#include <cstddef>
#include <cstdint>
#include <span>

namespace aios::kernel::smp {

/// Index given to a processor the kernel leaves parked (over the limit, or the plan was refused).
inline constexpr std::uint32_t kNotStarted = 0xFFFF'FFFF;

struct CpuPlan {
    std::size_t started = 0;  // application processors given an index
    std::size_t skipped = 0;  // application processors left parked because of max_cpus
    bool boot_cpu_found = false;
    bool duplicate = false;  // two entries share a local APIC id
};

/// Fills `index[i]` for each `lapic_ids[i]`. Starts nothing (every index kNotStarted) when the list does
/// not contain `boot_lapic_id`, contains a duplicate id, or `index` is shorter than `lapic_ids`.
/// `max_cpus` counts the boot CPU.
constexpr CpuPlan plan_cpus(std::span<const std::uint32_t> lapic_ids, std::uint32_t boot_lapic_id,
                            std::uint32_t max_cpus, std::span<std::uint32_t> index) noexcept {
    CpuPlan plan{};
    for (std::size_t i = 0; i < index.size(); ++i) {
        index[i] = kNotStarted;
    }
    if (index.size() < lapic_ids.size()) {
        return plan;
    }
    for (std::size_t i = 0; i < lapic_ids.size(); ++i) {
        plan.boot_cpu_found = plan.boot_cpu_found || lapic_ids[i] == boot_lapic_id;
        for (std::size_t j = 0; j < i; ++j) {
            plan.duplicate = plan.duplicate || lapic_ids[i] == lapic_ids[j];
        }
    }
    if (!plan.boot_cpu_found || plan.duplicate) {
        return plan;
    }
    std::uint32_t next = 1;
    for (std::size_t i = 0; i < lapic_ids.size(); ++i) {
        if (lapic_ids[i] == boot_lapic_id) {
            index[i] = 0;
        } else if (next < max_cpus) {
            index[i] = next++;
            ++plan.started;
        } else {
            ++plan.skipped;
        }
    }
    return plan;
}

}  // namespace aios::kernel::smp
