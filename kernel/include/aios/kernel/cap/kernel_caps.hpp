#pragma once

#include "aios/kernel/cap/cap_table.hpp"

namespace aios::kernel::cap {

inline constexpr std::size_t kMaxCaps = 4096;
inline constexpr std::size_t kMaxSpaces = 64;
inline constexpr std::size_t kHandlesPerSpace = 256;

/// Space 0 belongs to the boot root: the kernel's own authority, from which every other
/// capability is derived.
inline constexpr SpaceId kBootRootSpace = 0;

using KernelCapTables = CapTables<kMaxCaps, kMaxSpaces, kHandlesPerSpace>;

/// The kernel's capability tables (one set for the whole machine).
KernelCapTables& tables() noexcept;

/// Creates, attenuates, delegates and revokes capabilities in scratch spaces and checks the results.
bool selftest() noexcept;

}  // namespace aios::kernel::cap
