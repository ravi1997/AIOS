#include "aios/kernel/arch/x86_64/lapic.hpp"

#include <atomic>
#include <cstdint>

#include "aios/kernel/arch/x86_64/gdt.hpp"
#include "aios/kernel/arch/x86_64/idt.hpp"
#include "aios/kernel/arch/x86_64/io.hpp"
#include "aios/kernel/arch/x86_64/smp.hpp"
#include "aios/kernel/mm/kernel_memory.hpp"
#include "aios/kernel/time/timer_math.hpp"

namespace aios::kernel::arch::lapic {
namespace {

// Register offsets (Intel SDM vol. 3, table 11-1).
constexpr std::uint32_t kEoi = 0x0B0;
constexpr std::uint32_t kSpurious = 0x0F0;
constexpr std::uint32_t kIcrLow = 0x300;
constexpr std::uint32_t kIcrHigh = 0x310;
constexpr std::uint32_t kIcrPending = 1U << 12;
constexpr std::uint32_t kLvtTimer = 0x320;
constexpr std::uint32_t kTimerInitial = 0x380;
constexpr std::uint32_t kTimerCurrent = 0x390;
constexpr std::uint32_t kTimerDivide = 0x3E0;

constexpr std::uint32_t kApicBaseMsr = 0x1B;
constexpr std::uint32_t kMasked = 1U << 16;
constexpr std::uint32_t kPeriodic = 1U << 17;
constexpr std::uint32_t kDivideBy16 = 0x3;

// PIT channel 2, gated through port 0x61, counts down at 1.193182 MHz.
constexpr std::uint32_t kPitHz = 1193182;
constexpr std::uint32_t kCalibrationMs = 10;

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
volatile std::uint32_t* g_regs = nullptr;
std::atomic<std::uint64_t> g_ticks{0};
std::atomic<std::uint64_t> g_cpu_ticks[kMaxCpus] = {};
std::uint32_t g_initial_count = 0;  // set by start_timer before any other processor starts its timer
std::atomic<void (*)(InterruptFrame&) noexcept> g_tick_hook{nullptr};
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

std::uint32_t read(std::uint32_t reg) noexcept {
    return g_regs[reg / 4];
}
void write(std::uint32_t reg, std::uint32_t value) noexcept {
    g_regs[reg / 4] = value;
}

std::uint64_t read_msr(std::uint32_t msr) noexcept {
    std::uint32_t lo = 0;
    std::uint32_t hi = 0;
    asm volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(msr));
    return (static_cast<std::uint64_t>(hi) << 32) | lo;
}

/// LAPIC timer counts (divide by 16) that elapse in kCalibrationMs, measured with PIT channel 2.
std::uint32_t calibrate() noexcept {
    constexpr std::uint16_t kGate = 0x61;
    constexpr auto kPitCount = static_cast<std::uint16_t>(kPitHz / (1000 / kCalibrationMs));
    // Channel 2 holds while its gate is low, so program it gated off, start the LAPIC countdown,
    // then raise the gate: both clocks start together.
    const auto gate_off = static_cast<std::uint8_t>(inb(kGate) & 0xFCU);  // gate off, speaker off
    outb(kGate, gate_off);
    outb(0x43, 0xB0);  // channel 2, lo/hi, mode 0
    outb(0x42, static_cast<std::uint8_t>(kPitCount & 0xFFU));
    outb(0x42, static_cast<std::uint8_t>(kPitCount >> 8));

    write(kTimerDivide, kDivideBy16);
    write(kLvtTimer, kMasked);
    write(kTimerInitial, 0xFFFFFFFF);
    outb(kGate, static_cast<std::uint8_t>(gate_off | 0x01U));
    while ((inb(kGate) & 0x20U) == 0) {
    }
    const std::uint32_t elapsed = 0xFFFFFFFF - read(kTimerCurrent);
    write(kTimerInitial, 0);
    return elapsed;
}

// Every processor counts its own ticks and runs the tick hook for the thread it runs. Only the boot
// CPU advances the kernel's clock, so time stays one sequence of ticks however many processors run.
void on_timer(InterruptFrame& frame) noexcept {
    const std::uint32_t cpu = smp::on_boot_cpu() ? 0 : smp::current_cpu();
    if (cpu < kMaxCpus) {
        g_cpu_ticks[cpu].fetch_add(1, std::memory_order_relaxed);
    }
    eoi();
    if (cpu == 0) {
        g_ticks.fetch_add(1, std::memory_order_relaxed);  // the clock counts the boot CPU only
    }
    if (auto* hook = g_tick_hook.load(std::memory_order_acquire); hook != nullptr) {
        hook(frame);  // every CPU charges the thread it runs
    }
}

void enable_periodic() noexcept {
    write(kSpurious, 0x100U | kSpuriousVector);  // software enable
    write(kTimerDivide, kDivideBy16);
    write(kLvtTimer, kPeriodic | kTimerVector);
    write(kTimerInitial, g_initial_count);
}

}  // namespace

std::expected<void, mm::MmError> start_timer(std::uint32_t hz) noexcept {
    if (hz == 0) {
        return std::unexpected(mm::MmError::OutOfRange);
    }
    const std::uint64_t base = read_msr(kApicBaseMsr) & 0x000FFFFFFFFFF000ULL;
    auto regs = mm::map_mmio(mm::PhysAddr{base});
    if (!regs) {
        return std::unexpected(regs.error());
    }
    g_regs = static_cast<volatile std::uint32_t*>(*regs);

    set_interrupt_handler(kTimerVector, on_timer);
    set_interrupt_handler(kWakeVector, [](InterruptFrame&) noexcept { eoi(); });  // waking was the point
    write(kSpurious, 0x100U | kSpuriousVector);                                   // software enable
    g_initial_count = time::timer_initial_count(calibrate(), kCalibrationMs, hz);
    enable_periodic();
    return {};
}

bool start_timer_on_this_cpu() noexcept {
    if (g_regs == nullptr || g_initial_count == 0) {
        return false;
    }
    enable_periodic();
    return true;
}

std::uint32_t local_apic_id() noexcept {
    constexpr std::uint32_t kId = 0x020;
    return read(kId) >> 24U;
}

void send_wake(std::uint32_t apic_id) noexcept {
    write(kIcrHigh, apic_id << 24U);
    write(kIcrLow, kWakeVector);  // fixed delivery, physical destination, edge, no shorthand
    while ((read(kIcrLow) & kIcrPending) != 0) {
        asm volatile("pause");
    }
}

std::uint64_t cpu_ticks(std::uint32_t cpu) noexcept {
    return cpu < kMaxCpus ? g_cpu_ticks[cpu].load(std::memory_order_relaxed) : 0;
}

void set_tick_hook(void (*hook)(InterruptFrame& frame) noexcept) noexcept {
    g_tick_hook.store(hook, std::memory_order_release);
}

std::uint64_t ticks() noexcept {
    return g_ticks.load(std::memory_order_relaxed);
}

void eoi() noexcept {
    write(kEoi, 0);
}

}  // namespace aios::kernel::arch::lapic
