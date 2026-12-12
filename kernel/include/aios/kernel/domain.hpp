#pragma once

// A protection domain: a user address space plus a capability space. Agents, drivers and services
// all run as domains; none of them is a kernel object with special powers.
// Each domain has one thread with its own kernel stack. Threads run until they block in IPC, exit
// or fault; the ready queue is FIFO. TODO(roadmap M6.10): preemption and budgets (scheduling contexts).

#include <cstdint>
#include <expected>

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

/// Creates domain `id` with capability space `space`, copies `code` (at most one page) to the
/// user code address and gives it one stack page.
std::expected<Domain, mm::MmError> create_domain(std::uint32_t id, cap::SpaceId space, const void* code,
                                                 std::uint64_t code_size) noexcept;

/// Makes a thread for `domain` that starts in ring 3 with `arg0` and `arg1` in rdi and rsi.
/// Returns false when the thread pool is full.
bool spawn(const Domain& domain, std::uint64_t arg0, std::uint64_t arg1) noexcept;

/// Runs ready threads until none is left ready, then returns. Prints how each domain ended and
/// returns how many threads are still blocked (0 unless the domains deadlocked).
std::uint32_t run_until_idle() noexcept;

/// How the domain with `id` ended, once run_until_idle has returned.
DomainExit exit_of(std::uint32_t id) noexcept;

/// Called by the trap handler for an exception raised in ring 3: ends the current domain.
[[noreturn]] void kill_current_domain(std::uint64_t vector) noexcept;

}  // namespace aios::kernel
