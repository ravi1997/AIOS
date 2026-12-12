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

/// Installs gates for the 32 CPU exception vectors and loads the IDT.
void load_idt() noexcept;

}  // namespace aios::kernel::arch
