// The first user program, as position-independent machine code that the kernel copies into a
// fresh domain. Entered with rdi = mode (0: normal, 1: touch kernel memory) and rsi = a console
// capability handle. It checks that the kernel refuses a forged handle and a kernel pointer,
// writes a greeting through its real handle, and exits 0 (3 if the kernel let something through).
// TODO(roadmap M7.1): replace with C++ programs built as separate ELF images and loaded by the kernel.

// clang-format off
asm(R"(
    .section .rodata.aios_init_image, "a"
    .balign 16
    .global aios_init_image_start
    .global aios_init_image_end
aios_init_image_start:
    movq %rsi, %r12
    testq %rdi, %rdi
    jnz 4f
    movl $1, %eax
    movl $200, %edi
    leaq 9f(%rip), %rsi
    movl $(10f - 9f), %edx
    syscall
    testq %rax, %rax
    jz 3f
    movl $1, %eax
    movq %r12, %rdi
    leaq 9f(%rip), %rsi
    movl $(10f - 9f), %edx
    syscall
    testq %rax, %rax
    jnz 3f
    movl $1, %eax
    movq %r12, %rdi
    movabsq $0xffffffff80000000, %rsi
    movl $8, %edx
    syscall
    testq %rax, %rax
    jz 3f
    xorl %edi, %edi
    xorl %eax, %eax
    syscall
3:
    movl $3, %edi
    xorl %eax, %eax
    syscall
4:
    movabsq $0xffffffff80000000, %rax
    movq (%rax), %rax
    ud2
9:
    .ascii "AIOS user: hello from domain 1\n"
10:
aios_init_image_end:
    .text
)");
// clang-format on
