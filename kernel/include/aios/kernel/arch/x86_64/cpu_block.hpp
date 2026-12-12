#pragma once

// The per-CPU block that the kernel's GS base points at while the CPU runs kernel code. SYSCALL
// entry uses it to find this CPU's kernel stack, and kernel code reads its CPU index from it.
// Ring 3 never sees it: every entry from ring 3 (SYSCALL, interrupts) runs SWAPGS first and every
// return to ring 3 runs it again, so the kernel's GS base sits in IA32_KERNEL_GS_BASE while user
// code runs. CR4.FSGSBASE stays off, so ring 3 cannot write any GS base directly.

#include <cstddef>
#include <cstdint>

namespace aios::kernel::arch {

struct alignas(64) CpuBlock {
    std::uint64_t syscall_stack_top = 0;  // kernel stack SYSCALL switches to
    std::uint64_t user_rsp = 0;           // ring 3's stack pointer, saved by SYSCALL entry
    std::uint64_t index = 0;              // this CPU's index (0 is the boot CPU)
    std::uint64_t kernel_fs_base = 0;     // this CPU's kernel TLS pointer, reloaded on every entry

    // Offsets used by the entry assembly (usermode.cpp); cpu_block_test.cpp checks them.
    static constexpr std::size_t kSyscallStackTop = 0;
    static constexpr std::size_t kUserRsp = 8;
    static constexpr std::size_t kIndex = 16;
    static constexpr std::size_t kKernelFsBase = 24;
};

/// Points this CPU's GS base at its block and clears the user GS base. Call once per CPU, in
/// ring 0, before it first enters ring 3.
void install_cpu_block(std::uint32_t cpu) noexcept;

/// The calling CPU's index, read from its block. Only valid after install_cpu_block on this CPU.
std::uint32_t cpu_block_index() noexcept;

}  // namespace aios::kernel::arch
