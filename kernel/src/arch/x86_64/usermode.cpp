#include "aios/kernel/arch/x86_64/usermode.hpp"

#include <cstdint>

#include "aios/kernel/arch/x86_64/cpu_block.hpp"
#include "aios/kernel/arch/x86_64/gdt.hpp"

// Called from the syscall entry stub with interrupts off, on the kernel syscall stack.
extern "C" std::uint64_t aios_syscall_dispatch(std::uint64_t nr, std::uint64_t a0, std::uint64_t a1, std::uint64_t a2,
                                               std::uint64_t a3, std::uint64_t a4) noexcept;

extern "C" {
// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)
std::uint64_t aios_enter_user(aios::kernel::arch::KernelContext* ctx, std::uint64_t entry, std::uint64_t stack,
                              std::uint64_t arg0, std::uint64_t arg1);
[[noreturn]] void aios_resume_kernel(const aios::kernel::arch::KernelContext* ctx, std::uint64_t status);
void aios_switch_context(aios::kernel::arch::KernelContext* save, const aios::kernel::arch::KernelContext* load);
}

// SYSCALL: rax = number, rdi/rsi/rdx/r10/r8 = arguments, rcx = user rip, r11 = user rflags.
// Everything but rax, rcx and r11 is preserved for the caller. Ring 3 can change the FS base (by
// loading a segment selector), so entry loads the kernel's and exit hands ring 3 a zero base.
// wrmsr takes ecx/eax/edx: rax moves to r9 (not an argument) and rdx is reloaded from its slot.
// SWAPGS on entry makes GS point at this CPU's CpuBlock (stack top at 0, user rsp at 8); the
// second SWAPGS, just before SYSRET, hands ring 3 its own GS base back.
// clang-format off
asm(R"(
    .section .text
    .global aios_syscall_entry
    .type aios_syscall_entry, @function
aios_syscall_entry:
    swapgs
    movq %rsp, %gs:8
    movq %gs:0, %rsp
    pushq %gs:8
    pushq %rcx
    pushq %r11
    pushq %rdi
    pushq %rsi
    pushq %rdx
    pushq %r8
    pushq %r9
    pushq %r10
    movq %rax, %r9
    movl $0xC0000100, %ecx
    movl %gs:24, %eax
    movl %gs:28, %edx
    wrmsr
    movq %r9, %rax
    movq 24(%rsp), %rdx
    subq $8, %rsp
    movq %r8, %r9
    movq %r10, %r8
    movq %rdx, %rcx
    movq %rsi, %rdx
    movq %rdi, %rsi
    movq %rax, %rdi
    cld
    call aios_syscall_dispatch
    movq %rax, (%rsp)
    movl $0xC0000100, %ecx
    xorl %eax, %eax
    xorl %edx, %edx
    wrmsr
    movq (%rsp), %rax
    addq $8, %rsp
    popq %r10
    popq %r9
    popq %r8
    popq %rdx
    popq %rsi
    popq %rdi
    popq %r11
    popq %rcx
    swapgs
    popq %rsp
    sysretq

    .global aios_enter_user
    .type aios_enter_user, @function
aios_enter_user:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, (%rdi)
    movq %rdx, %r10
    movq %rcx, %r11
    movl $0xC0000100, %ecx
    xorl %eax, %eax
    xorl %edx, %edx
    wrmsr
    pushq $0x1b
    pushq %r10
    pushq $0x202
    pushq $0x23
    pushq %rsi
    movq %r11, %rdi
    movq %r8, %rsi
    xorl %eax, %eax
    xorl %ebx, %ebx
    xorl %ecx, %ecx
    xorl %edx, %edx
    xorl %ebp, %ebp
    xorl %r8d, %r8d
    xorl %r9d, %r9d
    xorl %r10d, %r10d
    xorl %r11d, %r11d
    xorl %r12d, %r12d
    xorl %r13d, %r13d
    xorl %r14d, %r14d
    xorl %r15d, %r15d
    swapgs
    iretq

    .global aios_switch_context
    .type aios_switch_context, @function
aios_switch_context:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, (%rdi)
    fxsave64 16(%rdi)
    fxrstor64 16(%rsi)
    movq (%rsi), %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    ret

    .global aios_resume_kernel
    .type aios_resume_kernel, @function
aios_resume_kernel:
    movq (%rdi), %rsp
    movq %rsi, %rax
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    ret
)");
// clang-format on

extern "C" void aios_syscall_entry();

namespace aios::kernel::arch {
namespace {

constexpr std::size_t kStackSize = 16 * 1024;
// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
alignas(16) std::uint8_t g_syscall_stack[kStackSize];
alignas(16) std::uint8_t g_ring0_stack[kStackSize];
CpuBlock g_cpu_blocks[kMaxCpus];
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

void write_msr(std::uint32_t msr, std::uint64_t value) noexcept {
    asm volatile("wrmsr"
                 :
                 : "c"(msr), "a"(static_cast<std::uint32_t>(value)), "d"(static_cast<std::uint32_t>(value >> 32)));
}

std::uint64_t read_msr(std::uint32_t msr) noexcept {
    std::uint32_t lo = 0;
    std::uint32_t hi = 0;
    asm volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(msr));
    return (static_cast<std::uint64_t>(hi) << 32) | lo;
}

void enable_smep_smap() noexcept {
    std::uint32_t eax = 7;
    std::uint32_t ebx = 0;
    std::uint32_t ecx = 0;
    std::uint32_t edx = 0;
    asm volatile("cpuid" : "+a"(eax), "=b"(ebx), "+c"(ecx), "=d"(edx));
    std::uint64_t cr4 = 0;
    asm volatile("mov %%cr4, %0" : "=r"(cr4));
    if ((ebx & (1U << 7)) != 0) {
        cr4 |= 1ULL << 20;  // SMEP: the kernel never executes user pages
    }
    if ((ebx & (1U << 20)) != 0) {
        cr4 |= 1ULL << 21;  // SMAP: the kernel reads user memory only through the HHDM
    }
    asm volatile("mov %0, %%cr4" : : "r"(cr4));
}

}  // namespace

void init_usermode() noexcept {
    install_cpu_block(0);
    set_syscall_stack(reinterpret_cast<std::uint64_t>(&g_syscall_stack[kStackSize]));
    set_ring0_stack(reinterpret_cast<std::uint64_t>(&g_ring0_stack[kStackSize]));
    init_usermode_on_this_cpu();
}

void init_usermode_on_this_cpu() noexcept {
    constexpr std::uint32_t kEfer = 0xC0000080;
    constexpr std::uint32_t kStar = 0xC0000081;
    constexpr std::uint32_t kLstar = 0xC0000082;
    constexpr std::uint32_t kSfmask = 0xC0000084;
    write_msr(kEfer, read_msr(kEfer) | 1U);  // SCE
    // SYSCALL loads CS = 0x08, SS = 0x10. SYSRET loads SS = 0x10 + 8 = user data, CS = 0x10 + 16 = user code.
    write_msr(kStar, (static_cast<std::uint64_t>(selector::kKernelData) << 48) |
                         (static_cast<std::uint64_t>(selector::kKernelCode) << 32));
    write_msr(kLstar, reinterpret_cast<std::uint64_t>(&aios_syscall_entry));
    // Cleared on entry: TF, IF, DF, NT, and AC (with AC set, SMAP would not stop kernel accesses).
    write_msr(kSfmask, 0x100U | 0x200U | 0x400U | 0x4000U | 0x40000U);
    enable_smep_smap();
}

std::uint64_t enter_user(KernelContext& ctx, std::uint64_t entry, std::uint64_t stack, std::uint64_t arg0,
                         std::uint64_t arg1) noexcept {
    return aios_enter_user(&ctx, entry, stack, arg0, arg1);
}

void resume_kernel(const KernelContext& ctx, std::uint64_t status) noexcept {
    aios_resume_kernel(&ctx, status);
}

void switch_context(KernelContext& save, const KernelContext& load) noexcept {
    aios_switch_context(&save, &load);
}

void set_kernel_fs_base(std::uint64_t base) noexcept {
    g_cpu_blocks[cpu_block_index()].kernel_fs_base = base;
}

bool kernel_entry_state_ok() noexcept {
    constexpr std::uint32_t kFsBase = 0xC0000100;
    constexpr std::uint64_t kAc = 1ULL << 18;
    std::uint64_t rflags = 0;
    asm volatile("pushfq; popq %0" : "=r"(rflags));
    return read_msr(kFsBase) == g_cpu_blocks[cpu_block_index()].kernel_fs_base && (rflags & kAc) == 0;
}

void install_cpu_block(std::uint32_t cpu) noexcept {
    constexpr std::uint32_t kGsBase = 0xC0000101;
    constexpr std::uint32_t kKernelGsBase = 0xC0000102;
    g_cpu_blocks[cpu].index = cpu;
    write_msr(kGsBase, reinterpret_cast<std::uint64_t>(&g_cpu_blocks[cpu]));
    write_msr(kKernelGsBase, 0);
}

std::uint32_t cpu_block_index() noexcept {
    std::uint64_t index = 0;
    asm volatile("movq %%gs:16, %0" : "=r"(index));
    return static_cast<std::uint32_t>(index);
}

void set_syscall_stack(std::uint64_t top) noexcept {
    g_cpu_blocks[cpu_block_index()].syscall_stack_top = top;
}

}  // namespace aios::kernel::arch
