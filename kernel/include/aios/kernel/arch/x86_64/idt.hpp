#pragma once

#include <cstdint>

namespace aios::kernel::arch {

/// Register state pushed by the interrupt stubs, lowest address first. Matches isr_stubs.cpp.
struct InterruptFrame {
    std::uint64_t r15, r14, r13, r12, r11, r10, r9, r8;
    std::uint64_t rbp, rdi, rsi, rdx, rcx, rbx, rax;
    std::uint64_t vector;
    std::uint64_t error_code;  // 0 for vectors where the CPU pushes none
    std::uint64_t rip, cs, rflags, rsp, ss;
};
static_assert(sizeof(InterruptFrame) == 22 * 8);

/// Short mnemonic for a CPU exception vector ("#PF"), or "#??" for vectors 32 and above.
const char* exception_mnemonic(std::uint64_t vector) noexcept;

/// Installs gates for all 256 vectors and loads the IDT.
void load_idt() noexcept;

/// Loads the IDT that load_idt built, on another CPU. The table is shared by every processor.
void reload_idt() noexcept;

/// Handler for an interrupt vector (32-255). Runs with interrupts disabled on the IST interrupt stack
/// and must acknowledge the interrupt controller itself.
using InterruptHandler = void (*)(InterruptFrame& frame) noexcept;

/// Installs `handler` for `vector` (32-255). Not synchronised: call with interrupts disabled.
void set_interrupt_handler(std::uint8_t vector, InterruptHandler handler) noexcept;

/// The handler for `vector`, or nullptr.
InterruptHandler interrupt_handler(std::uint64_t vector) noexcept;

inline void enable_interrupts() noexcept {
    asm volatile("sti" ::: "memory");
}
inline void disable_interrupts() noexcept {
    asm volatile("cli" ::: "memory");
}

}  // namespace aios::kernel::arch
