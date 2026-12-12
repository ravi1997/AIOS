#pragma once

// A protection domain: a user address space plus a capability space. Agents, drivers and services
// all run as domains; none of them is a kernel object with special powers.
// Each domain has one thread with its own kernel stack, bound to a scheduling context (priority and
// CPU budget, see sched.hpp). Threads run until they block in IPC, exit, fault or are preempted by
// the timer when their budget runs out or a higher-priority thread is ready.

#include <cstdint>
#include <expected>

#include "aios/kernel/arch/x86_64/idt.hpp"
#include "aios/kernel/cap/cap_table.hpp"
#include "aios/kernel/mm/kernel_memory.hpp"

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

/// Creates domain `id` with capability space `space`, copies `code` (at most eight pages) to the
/// user code address and gives it one stack page.
std::expected<Domain, mm::MmError> create_domain(std::uint32_t id, cap::SpaceId space, const void* code,
                                                 std::uint64_t code_size) noexcept;

/// A zeroed page of RAM for DMA, and a root Frame capability for it (Read, Write, Delegate) in the
/// boot root's space. The creator frees the page after removing the capability.
std::expected<cap::CapHandle, mm::MmError> create_dma_frame() noexcept;

/// A root DeviceFrame capability (Read, Write, Delegate) for the MMIO page at `phys`.
std::expected<cap::CapHandle, cap::CapError> create_device_frame(mm::PhysAddr phys) noexcept;

/// Creates a scheduling context (priority, budget ticks per period) and returns a root capability
/// for it in the boot root's space.
std::expected<cap::CapHandle, cap::CapError> create_sched_context(std::uint8_t priority, std::uint64_t budget,
                                                                  std::uint64_t period) noexcept;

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

/// How the domain with `id` ended, once run_until_idle has returned.
DomainExit exit_of(std::uint32_t id) noexcept;

/// Called by the trap handler for an exception raised in ring 3: ends the current domain.
[[noreturn]] void kill_current_domain(std::uint64_t vector) noexcept;

}  // namespace aios::kernel
