#pragma once

// Global descriptor table and task state segment. Layout is fixed so SYSCALL/SYSRET work later:
// kernel code, kernel data, user data, user code, then the 16-byte TSS descriptor.

#include <cstdint>

namespace aios::kernel::arch {

namespace selector {
inline constexpr std::uint16_t kKernelCode = 0x08;
inline constexpr std::uint16_t kKernelData = 0x10;
inline constexpr std::uint16_t kUserData = 0x18 | 3;
inline constexpr std::uint16_t kUserCode = 0x20 | 3;
inline constexpr std::uint16_t kTss = 0x28;
}  // namespace selector

/// Interrupt stack table slots (1-based, as the IDT encodes them). Each has its own stack so a
/// double fault, NMI or machine check is diagnosed even when the current stack is broken.
namespace ist {
inline constexpr std::uint8_t kDoubleFault = 1;
inline constexpr std::uint8_t kNmi = 2;
inline constexpr std::uint8_t kMachineCheck = 3;
}  // namespace ist

/// Loads the GDT and TSS on the bootstrap CPU and reloads every segment register.
void load_gdt() noexcept;

}  // namespace aios::kernel::arch
