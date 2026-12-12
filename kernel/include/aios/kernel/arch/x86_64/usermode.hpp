#pragma once

// Entering and leaving user mode on x86-64. A domain runs until it calls exit or faults; then
// control comes back to the kernel code that called enter_user, which returns the exit status.
// TODO(roadmap M6.10): preemptive switching between domains instead of run-to-completion.

#include <cstdint>

namespace aios::kernel::arch {

/// Callee-saved kernel state captured by enter_user. Opaque to everything but usermode.cpp.
struct KernelContext {
    std::uint64_t rsp = 0;
};

/// Programs the SYSCALL MSRs (STAR, LSTAR, SFMASK, EFER.SCE), the TSS ring-0 stack, and turns on
/// SMEP and SMAP when the CPU has them. Call once after load_gdt.
void init_usermode() noexcept;

/// Drops to ring 3 at `entry` with `stack` and the first two arguments in rdi and rsi, with
/// interrupts enabled. Returns the value later passed to resume_kernel.
std::uint64_t enter_user(KernelContext& ctx, std::uint64_t entry, std::uint64_t stack, std::uint64_t arg0,
                         std::uint64_t arg1) noexcept;

/// Saves callee-saved registers and the stack pointer into `save`, then resumes `load`. A context
/// for a new thread is a stack whose top holds six zero registers and then the address to start at.
void switch_context(KernelContext& save, const KernelContext& load) noexcept;

/// The stack SYSCALL switches to: the current thread's kernel stack.
void set_syscall_stack(std::uint64_t top) noexcept;

/// Abandons the current (syscall or interrupt) stack and returns `status` from enter_user.
[[noreturn]] void resume_kernel(const KernelContext& ctx, std::uint64_t status) noexcept;

}  // namespace aios::kernel::arch
