#include "aios/kernel/arch/x86_64/smp.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>

#include "aios/kernel/arch/x86_64/cpu.hpp"
#include "aios/kernel/arch/x86_64/cpu_block.hpp"
#include "aios/kernel/arch/x86_64/gdt.hpp"
#include "aios/kernel/arch/x86_64/idt.hpp"
#include "aios/kernel/arch/x86_64/lapic.hpp"
#include "aios/kernel/arch/x86_64/usermode.hpp"
#include "aios/kernel/mm/kernel_memory.hpp"
#include "aios/kernel/rt.hpp"
#include "aios/kernel/smp/cpu_plan.hpp"
#include "aios/kernel/sync/ticket_lock.hpp"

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
std::uint32_t g_index_by_apic[256];       // filled before any processor is released; read-only after
std::uint32_t g_apic_by_index[kMaxCpus];  // the reverse, for processors the kernel indexes
bool g_index_ready = false;
std::atomic<bool> g_lock_go{false};
std::atomic<std::uint32_t> g_lock_finished{0};
std::atomic<bool> g_identity_ok{true};
std::atomic<void (*)() noexcept> g_scheduler_hook{nullptr};
sync::TicketLock g_lock;
thread_local std::uint32_t t_cpu_tag = 0;  // each CPU writes its own; a shared TLS block would mix them
std::uint64_t g_lock_counter = 0;          // plain on purpose: only g_lock keeps it exact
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

void add_under_lock() noexcept {
    for (std::uint32_t i = 0; i < kLockRounds; ++i) {
        const sync::LockGuard guard(g_lock);
        g_lock_counter = g_lock_counter + 1;
    }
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
    install_cpu_block(cpu);
    init_usermode_on_this_cpu();  // SYSCALL MSRs, SMEP and SMAP are per processor
    rt::init_cpu(cpu);
    const std::uint32_t mxcsr = 0x1F80;  // as on the boot CPU: exceptions masked, round to nearest
    asm volatile("fninit; ldmxcsr %0" : : "m"(mxcsr));
    if (current_cpu() != cpu || cpu_block_index() != cpu) {
        g_identity_ok.store(false, std::memory_order_relaxed);
    }
    g_online.fetch_add(1, std::memory_order_release);
    t_cpu_tag = cpu + 1;
    while (!g_lock_go.load(std::memory_order_acquire)) {
        asm volatile("pause");
    }
    add_under_lock();
    if (t_cpu_tag != cpu + 1) {
        g_identity_ok.store(false, std::memory_order_relaxed);
    }
    g_lock_finished.fetch_add(1, std::memory_order_release);
    if (!lapic::start_timer_on_this_cpu()) {
        halt_forever();
    }
    for (;;) {  // run what the scheduler has for this CPU, then sleep until the next interrupt
        if (auto* hook = g_scheduler_hook.load(std::memory_order_acquire); hook != nullptr) {
            hook();
        }
        asm volatile("sti; hlt; cli" ::: "memory");
    }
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
    for (auto& slot : g_index_by_apic) {
        slot = aios::kernel::smp::kNotStarted;
    }
    for (std::uint64_t i = 0; i < mp->cpu_count; ++i) {
        if (ids[i] < 256) {
            g_index_by_apic[ids[i]] = index[i];
        }
        if (index[i] < kMaxCpus) {
            g_apic_by_index[index[i]] = ids[i];
        }
    }
    g_index_ready = true;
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

std::uint32_t current_cpu() noexcept {
    std::uint32_t eax = 1;
    std::uint32_t ebx = 0;
    std::uint32_t ecx = 0;
    std::uint32_t edx = 0;
    asm volatile("cpuid" : "+a"(eax), "=b"(ebx), "+c"(ecx), "=d"(edx));
    return g_index_ready ? g_index_by_apic[ebx >> 24] : aios::kernel::smp::kNotStarted;
}

bool wake(std::uint32_t cpu) noexcept {
    if (cpu >= cpus_online() || cpu >= kMaxCpus || !g_index_ready) {
        return false;
    }
    lapic::send_wake(g_apic_by_index[cpu]);
    return true;
}

void set_scheduler_hook(void (*hook)() noexcept) noexcept {
    g_scheduler_hook.store(hook, std::memory_order_release);
}

bool on_boot_cpu() noexcept {
    return !g_index_ready || current_cpu() == 0;
}

void start_lock_check() noexcept {
    if (current_cpu() != 0 || cpu_block_index() != 0) {
        g_identity_ok.store(false, std::memory_order_relaxed);
    }
    t_cpu_tag = 1;
    g_lock_go.store(true, std::memory_order_release);
    add_under_lock();
}

std::uint32_t lock_check_finished() noexcept {
    return g_lock_finished.load(std::memory_order_acquire);
}

std::uint64_t lock_check_total() noexcept {
    const sync::LockGuard guard(g_lock);
    return g_lock_counter;
}

bool every_cpu_knew_its_index() noexcept {
    return g_identity_ok.load(std::memory_order_relaxed) && t_cpu_tag == 1;
}

}  // namespace aios::kernel::arch::smp
