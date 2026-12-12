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

/// Interrupt stack table slots (1-based, as the IDT encodes them). A double fault, NMI or machine
/// check is diagnosed on its own stack even when the current stack is broken.
namespace ist {
inline constexpr std::uint8_t kDoubleFault = 1;
inline constexpr std::uint8_t kNmi = 2;
inline constexpr std::uint8_t kMachineCheck = 3;
/// Every hardware interrupt (vectors 32-255). Kernel code linked from GCC's runtime libraries uses
/// the red zone below RSP, so an interrupt must never push its frame onto the interrupted stack.
inline constexpr std::uint8_t kInterrupt = 4;
}  // namespace ist

/// Processors with their own GDT, TSS and IST stacks. Application processors past this stay parked.
inline constexpr std::uint32_t kMaxCpus = 8;

/// Sets the stack the calling CPU switches to when an interrupt or exception arrives from ring 3.
void set_ring0_stack(std::uint64_t top) noexcept;

/// Loads CPU `cpu`'s own GDT and TSS (a busy TSS cannot be shared) and reloads every segment register.
/// `cpu` is 0 on the boot CPU and below kMaxCpus.
void load_gdt(std::uint32_t cpu = 0) noexcept;

}  // namespace aios::kernel::arch
