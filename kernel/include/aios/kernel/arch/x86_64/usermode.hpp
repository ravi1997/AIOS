#pragma once

// Entering and leaving user mode on x86-64, the SYSCALL entry, and kernel context switching.

#include <cstddef>
#include <cstdint>

namespace aios::kernel::arch {

/// An FXSAVE image. The default is the state after FNINIT with all SSE exceptions masked, so a new
/// thread never sees x87/SSE registers left behind by another thread.
struct alignas(16) FpuState {
    std::uint16_t fcw = 0x037F;
    std::uint8_t pad0[22]{};
    std::uint32_t mxcsr = 0x1F80;
    std::uint8_t rest[484]{};
};
static_assert(sizeof(FpuState) == 512);
static_assert(offsetof(FpuState, mxcsr) == 24);

/// Callee-saved kernel state captured by enter_user and switch_context, plus the thread's x87/SSE
/// state. Opaque to everything but usermode.cpp, whose assembly relies on these offsets.
struct KernelContext {
    std::uint64_t rsp = 0;
    FpuState fpu;
};
static_assert(offsetof(KernelContext, fpu) == 16);

/// Programs the SYSCALL MSRs (STAR, LSTAR, SFMASK, EFER.SCE), the TSS ring-0 stack, and turns on
/// SMEP and SMAP when the CPU has them. Call once after load_gdt.
void init_usermode() noexcept;

/// The per-processor part of init_usermode (MSRs, SMEP, SMAP), for application processors.
void init_usermode_on_this_cpu() noexcept;

/// Drops to ring 3 at `entry` with `stack` and the first two arguments in rdi and rsi, with
/// interrupts enabled. Returns the value later passed to resume_kernel.
std::uint64_t enter_user(KernelContext& ctx, std::uint64_t entry, std::uint64_t stack, std::uint64_t arg0,
                         std::uint64_t arg1) noexcept;

/// Saves callee-saved registers, the stack pointer and the x87/SSE state into `save`, then resumes
/// `load`. A context
/// for a new thread is a stack whose top holds six zero registers and then the address to start at.
void switch_context(KernelContext& save, const KernelContext& load) noexcept;

/// The FS base the kernel runs with (its TLS pointer). Syscall and interrupt entry load it, since
/// ring 3 can change FS.
void set_kernel_fs_base(std::uint64_t base) noexcept;

/// True when the kernel runs with its own FS base and with RFLAGS.AC clear (SMAP in force).
[[nodiscard]] bool kernel_entry_state_ok() noexcept;

/// The stack SYSCALL switches to: the current thread's kernel stack.
void set_syscall_stack(std::uint64_t top) noexcept;

/// Abandons the current (syscall or interrupt) stack and returns `status` from enter_user.
[[noreturn]] void resume_kernel(const KernelContext& ctx, std::uint64_t status) noexcept;

}  // namespace aios::kernel::arch
