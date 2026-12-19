// Entry of every C++ user program: the kernel starts it with rsp at the top of its stack (four pages) and
// its two arguments in rdi and rsi. _start aligns the stack as a call would and calls aios_main,
// then exits with what aios_main returned.

// clang-format off
asm(R"(
    .section .text._start, "ax"
    .global _start
_start:
    andq $-16, %rsp
    call aios_main
    movq %rax, %rdi
    xorl %eax, %eax
    syscall
    ud2
    .text
)");
// clang-format on
