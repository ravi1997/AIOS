#pragma once

// The kernel's C++ runtime: GCC's libsupc++ and libgcc_eh on top of a small in-kernel libc.
// After rt::init(), `throw`, `catch`, `dynamic_cast` and `typeid` work in the kernel.

#include <cstdint>

namespace aios::kernel::rt {

/// Enables SSE (libgcc_eh uses it), sets up thread-local storage for the boot CPU, installs the
/// terminate handler and runs global constructors. Call once, before anything that may throw.
void init() noexcept;

/// Gives application processor `cpu` its own thread-local storage and loads it into FS. Call on
/// that processor, after install_cpu_block and before it runs any C++ that may throw.
void init_cpu(std::uint32_t cpu) noexcept;

/// Throws, rethrows and catches a derived exception and checks dynamic_cast and typeid.
bool cxx_selftest() noexcept;

/// Throws an exception nothing catches, so std::terminate runs. For kernel-tests.sh.
[[noreturn]] void throw_uncaught();

}  // namespace aios::kernel::rt
