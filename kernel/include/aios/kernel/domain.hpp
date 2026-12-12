#pragma once

// A protection domain: a user address space plus a capability space. Agents, drivers and services
// all run as domains; none of them is a kernel object with special powers.
// TODO(roadmap M6.10): many domains, scheduled by budget; today one runs at a time to completion.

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

/// Runs the domain in ring 3 with `arg0` and `arg1` in rdi and rsi until it exits or faults.
DomainExit run_domain(const Domain& domain, std::uint64_t arg0, std::uint64_t arg1) noexcept;

/// Called by the trap handler for an exception raised in ring 3: ends the current domain.
[[noreturn]] void kill_current_domain(std::uint64_t vector) noexcept;

}  // namespace aios::kernel
