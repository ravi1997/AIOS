#include "aios/kernel/arch/x86_64/smp.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>

#include "aios/kernel/arch/x86_64/cpu.hpp"
#include "aios/kernel/arch/x86_64/gdt.hpp"
#include "aios/kernel/arch/x86_64/idt.hpp"
#include "aios/kernel/mm/kernel_memory.hpp"
#include "aios/kernel/smp/cpu_plan.hpp"

namespace aios::kernel::arch::smp {
namespace {

constexpr std::uint32_t kEfer = 0xC0000080;
constexpr std::uint32_t kPat = 0x277;
constexpr std::size_t kMaxListed = 256;

/// The boot CPU's control state, copied to every application processor before it is released.
struct ControlState {
    std::uint64_t cr0;
    std::uint64_t cr4;
    std::uint64_t efer;
    std::uint64_t pat;
};

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
ControlState g_control{};
std::atomic<std::uint32_t> g_online{1};
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

std::uint64_t read_msr(std::uint32_t msr) noexcept {
    std::uint32_t lo = 0;
    std::uint32_t hi = 0;
    asm volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(msr));
    return (static_cast<std::uint64_t>(hi) << 32) | lo;
}

void write_msr(std::uint32_t msr, std::uint64_t value) noexcept {
    asm volatile("wrmsr"
                 :
                 : "c"(msr), "a"(static_cast<std::uint32_t>(value)), "d"(static_cast<std::uint32_t>(value >> 32)));
}

ControlState read_control() noexcept {
    ControlState s{};
    asm volatile("mov %%cr0, %0" : "=r"(s.cr0));
    asm volatile("mov %%cr4, %0" : "=r"(s.cr4));
    s.efer = read_msr(kEfer);
    s.pat = read_msr(kPat);
    return s;
}

// Entered by the bootloader on an application processor: long mode, interrupts off, the bootloader's
// page tables and a bootloader stack (in BootloaderReclaimable memory, which the kernel never frees).
// EFER goes first so NX bits in the kernel's tables are valid when CR3 switches to them.
[[noreturn]] void ap_entry(limine::MpInfo* info) noexcept {
    const auto cpu = static_cast<std::uint32_t>(info->extra_argument);
    write_msr(kEfer, g_control.efer);
    write_msr(kPat, g_control.pat);
    asm volatile("mov %0, %%cr0" : : "r"(g_control.cr0) : "memory");
    asm volatile("mov %0, %%cr4" : : "r"(g_control.cr4) : "memory");
    mm::activate_kernel();
    load_gdt(cpu);
    reload_idt();
    const std::uint32_t mxcsr = 0x1F80;  // as on the boot CPU: exceptions masked, round to nearest
    asm volatile("fninit; ldmxcsr %0" : : "m"(mxcsr));
    g_online.fetch_add(1, std::memory_order_release);
    halt_forever();
}

}  // namespace

StartReport start_application_processors(const limine::BootInfo& boot) noexcept {
    StartReport report{};
    const limine::MpResponse* mp = boot.mp;
    if (mp == nullptr || mp->cpus == nullptr) {
        return report;
    }
    report.listed = mp->cpu_count;
    if (mp->cpu_count > kMaxListed) {
        report.refused = true;
        return report;
    }
    std::uint32_t ids[kMaxListed] = {};
    std::uint32_t index[kMaxListed] = {};
    for (std::uint64_t i = 0; i < mp->cpu_count; ++i) {
        ids[i] = mp->cpus[i]->lapic_id;
    }
    const auto plan = aios::kernel::smp::plan_cpus(std::span<const std::uint32_t>(ids, mp->cpu_count), mp->bsp_lapic_id,
                                                   kMaxCpus, std::span<std::uint32_t>(index, mp->cpu_count));
    if (!plan.boot_cpu_found || plan.duplicate) {
        report.refused = true;
        return report;
    }
    g_control = read_control();
    for (std::uint64_t i = 0; i < mp->cpu_count; ++i) {
        if (index[i] == 0 || index[i] == aios::kernel::smp::kNotStarted) {
            continue;
        }
        limine::MpInfo* cpu = mp->cpus[i];
        cpu->extra_argument = index[i];
        // The processor spins on goto_address; the atomic store publishes g_control and extra_argument.
        __atomic_store_n(&cpu->goto_address, &ap_entry, __ATOMIC_SEQ_CST);
        ++report.started;
    }
    return report;
}

std::uint32_t cpus_online() noexcept {
    return g_online.load(std::memory_order_acquire);
}

}  // namespace aios::kernel::arch::smp
