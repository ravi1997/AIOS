#pragma once

// A protection domain: a user address space plus a capability space. Agents, drivers and services
// all run as domains; none of them is a kernel object with special powers.
// Each domain has one thread with its own kernel stack, bound to a scheduling context (priority and
// CPU budget, see sched.hpp). Threads run until they block in IPC, exit, fault or are preempted by
// the timer when their budget runs out or a higher-priority thread is ready.

#include <cstdint>
#include <expected>
#include <optional>

#include "aios/kernel/arch/x86_64/idt.hpp"
#include "aios/kernel/cap/cap_table.hpp"
#include "aios/kernel/mm/kernel_memory.hpp"
#include "aios/kernel/time/clock.hpp"

namespace aios::kernel {

struct Domain {
    std::uint32_t id = 0;
    cap::SpaceId space = 0;
    mm::AddressSpace memory;
    std::uint64_t entry = 0;
    std::uint64_t stack_top = 0;
};

/// Why run_domain returned.
struct DomainExit {
    bool faulted = false;
    std::uint64_t status = 0;  // exit status, or the fault vector
};

/// Creates domain `id` with capability space `space`, copies `code` (at most sixteen pages) to the
/// user code address and gives it four stack pages above an unmapped guard page.
std::expected<Domain, mm::MmError> create_domain(std::uint32_t id, cap::SpaceId space, const void* code,
                                                 std::uint64_t code_size) noexcept;

/// A zeroed page of RAM for DMA, and a root Frame capability for it (Read, Write, Delegate) in the
/// boot root's space. The creator frees the page after removing the capability.
std::expected<cap::CapHandle, mm::MmError> create_dma_frame() noexcept;

/// A root DeviceFrame capability (Read, Write, Delegate) for the MMIO page at `phys`.
std::expected<cap::CapHandle, cap::CapError> create_device_frame(mm::PhysAddr phys) noexcept;

/// Creates a scheduling context (priority, budget ticks per period, the CPU its threads run on) and
/// returns a root capability for it in the boot root's space. A CPU that is not online is refused.
std::expected<cap::CapHandle, cap::CapError> create_sched_context(std::uint8_t priority, std::uint64_t budget,
                                                                  std::uint64_t period, std::uint32_t cpu = 0) noexcept;

/// Makes a thread for `domain` that starts in ring 3 with `arg0` and `arg1` in rdi and rsi, and
/// runs on the scheduling context named by `sched_context` in the boot root's space. Returns false
/// when that capability is not a SchedContext or the thread pool is full.
bool spawn(const Domain& domain, std::uint64_t arg0, std::uint64_t arg1, cap::CapHandle sched_context) noexcept;

/// Runs threads until none is left that could run, or until the tick count reaches `deadline`;
/// threads still alive then are stopped. Prints how each domain ended and returns how many threads
/// are still blocked in IPC (0 unless the domains deadlocked).
std::uint32_t run_until_idle(std::uint64_t deadline = UINT64_MAX) noexcept;

/// For the interrupt path: the frame to resume after an interrupt handler ran. When the tick hook
/// decided to preempt a ring-3 thread, this is a copy of `frame` on that thread's kernel stack.
arch::InterruptFrame* frame_to_resume(arch::InterruptFrame* frame) noexcept;

/// Binds a free device interrupt vector to `endpoint`: each interrupt on it sets `bits` in the
/// endpoint's notification word, which wakes a receiver. Returns the vector, or nothing when all
/// device vectors are taken.
std::optional<std::uint8_t> bind_device_interrupt(std::uint32_t endpoint, std::uint64_t bits) noexcept;

/// How many interrupts arrived on a vector from bind_device_interrupt (0 for any other vector).
std::uint64_t device_interrupt_count(std::uint8_t vector) noexcept;

/// The CPU the domain with `id` last ran on (0xFFFFFFFF if it never ran). Like exit_of, it reads
/// only the newest run of `id`, from that run's thread slot: once a later spawn reuses that slot,
/// this is 0xFFFFFFFF too.
std::uint32_t cpu_of(std::uint32_t id) noexcept;

/// IPC engine operations that system calls ran while another CPU held or waited for the big kernel
/// lock (roadmap M6.16j2c2): proof that IPC no longer serializes on it.
std::uint64_t ipc_ops_beside_kernel_lock() noexcept;

/// IPC system calls that copied their message in from user memory while another CPU held or waited
/// for the big kernel lock (roadmap M6.16j2c3a): checks and copies no longer take it either.
std::uint64_t ipc_copies_beside_kernel_lock() noexcept;

/// Asks the boot CPU to hold the big kernel lock once, from its next timer tick while another CPU
/// runs a thread, until other CPUs' schedulers have taken their CPU back 64 times or about 10^8 TSC
/// cycles pass (roadmap M6.16j2c3b test probe). handoffs_while_kernel_lock_held() counts those hand-offs:
/// a thread that needed the big kernel lock to block or be switched away from would add none.
void hold_kernel_lock_once() noexcept;
std::uint64_t handoffs_while_kernel_lock_held() noexcept;

/// The big kernel lock: held by a CPU whenever it touches shared kernel state. Ring 3 runs without
/// it, and so does a CPU waiting for an interrupt. The interrupt path takes it for every hardware
/// interrupt and for anything raised in ring 3, and gives it back on the way out.
/// The frame allocator and the capability tables also lock themselves, so kmain's setup code may
/// use them without this lock. TODO(roadmap M6.16j2): locks for the IPC engine and the scheduler,
/// so syscalls stop taking this one.
bool interrupt_takes_kernel_lock(const arch::InterruptFrame& frame) noexcept;
void lock_kernel() noexcept;

/// How the domain with `id` ended, once run_until_idle has returned. Only the newest run of `id`
/// counts: an older run's record is never reported once `id` has spawned again, even if it is still
/// in its slot. The record lives in that newest run's thread slot, so it is gone once a later spawn
/// reuses that slot (a fault with status 0).
DomainExit exit_of(std::uint32_t id) noexcept;

/// Called by the trap handler for an exception raised in ring 3: ends the current domain.
[[noreturn]] void kill_current_domain(std::uint64_t vector) noexcept;

/// The clock behind the Clock system call (roadmap M14.2c). kmain starts it once the TSC is
/// calibrated, before any user domain runs.
time::MonotonicClock& system_clock() noexcept;

}  // namespace aios::kernel
