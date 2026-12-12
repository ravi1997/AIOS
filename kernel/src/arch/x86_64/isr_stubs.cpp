// Interrupt entry stubs: the kernel's only hand-written assembly for interrupts. Vectors 0-31 are CPU
// exceptions, 32-255 are hardware and software interrupts (none push an error code). Each stub pushes a
// zero error code when the CPU does not push one, then its vector number, and jumps to the common
// path, which saves the general registers as an InterruptFrame and calls aios_isr_dispatch. The
// dispatcher returns the frame to resume (the same one, or a copy on the interrupted thread's kernel
// stack when it is being preempted); aios_interrupt_exit then runs on that stack and may switch away.
// The common path runs SWAPGS when it comes from or returns to ring 3 (see cpu_block.hpp; an LFENCE after it stops a
// mispredicted branch from using the wrong GS, CVE-2019-1125), clears RFLAGS.AC (interrupt gates keep it, and ring 3
// can set it to lift SMAP), loads the kernel's FS base (ring 3 can change FS), and gives ring 3 a zero FS base on the
// way out. Stack at the call: 5 CPU words + error + vector + 15 registers = 22 words, so RSP stays 16-aligned.

// clang-format off
asm(R"(
    .section .text
    .macro AIOS_ISR_NOERR vector
    .global aios_isr_\vector
    .type aios_isr_\vector, @function
aios_isr_\vector:
    pushq $0
    pushq $\vector
    jmp aios_isr_common
    .endm

    .macro AIOS_ISR_ERR vector
    .global aios_isr_\vector
    .type aios_isr_\vector, @function
aios_isr_\vector:
    pushq $\vector
    jmp aios_isr_common
    .endm

    AIOS_ISR_NOERR 0
    AIOS_ISR_NOERR 1
    AIOS_ISR_NOERR 2
    AIOS_ISR_NOERR 3
    AIOS_ISR_NOERR 4
    AIOS_ISR_NOERR 5
    AIOS_ISR_NOERR 6
    AIOS_ISR_NOERR 7
    AIOS_ISR_ERR   8
    AIOS_ISR_NOERR 9
    AIOS_ISR_ERR   10
    AIOS_ISR_ERR   11
    AIOS_ISR_ERR   12
    AIOS_ISR_ERR   13
    AIOS_ISR_ERR   14
    AIOS_ISR_NOERR 15
    AIOS_ISR_NOERR 16
    AIOS_ISR_ERR   17
    AIOS_ISR_NOERR 18
    AIOS_ISR_NOERR 19
    AIOS_ISR_NOERR 20
    AIOS_ISR_ERR   21
    AIOS_ISR_NOERR 22
    AIOS_ISR_NOERR 23
    AIOS_ISR_NOERR 24
    AIOS_ISR_NOERR 25
    AIOS_ISR_NOERR 26
    AIOS_ISR_NOERR 27
    AIOS_ISR_NOERR 28
    AIOS_ISR_ERR   29
    AIOS_ISR_ERR   30
    AIOS_ISR_NOERR 31

    .altmacro
    .macro AIOS_ISR_NOERR_N n
    AIOS_ISR_NOERR %n
    .endm
    .set aios_vector, 32
    .rept 224
    AIOS_ISR_NOERR_N aios_vector
    .set aios_vector, aios_vector + 1
    .endr

    .type aios_isr_common, @function
aios_isr_common:
    testb $3, 24(%rsp)
    jz 2f
    swapgs
2:
    lfence
    pushq %rax
    pushq %rbx
    pushq %rcx
    pushq %rdx
    pushq %rsi
    pushq %rdi
    pushq %rbp
    pushq %r8
    pushq %r9
    pushq %r10
    pushq %r11
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    cld
    pushfq
    andq $~0x40000, (%rsp)
    popfq
    movl $0xC0000100, %ecx
    movl aios_kernel_fs_base(%rip), %eax
    movl aios_kernel_fs_base+4(%rip), %edx
    wrmsr
    movq %rsp, %rdi
    call aios_isr_dispatch
    movq %rax, %rsp
    call aios_interrupt_exit
    testb $3, 144(%rsp)
    jz 1f
    movl $0xC0000100, %ecx
    xorl %eax, %eax
    xorl %edx, %edx
    wrmsr
1:
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %r11
    popq %r10
    popq %r9
    popq %r8
    popq %rbp
    popq %rdi
    popq %rsi
    popq %rdx
    popq %rcx
    popq %rbx
    popq %rax
    testb $3, 24(%rsp)
    jz 3f
    swapgs
3:
    addq $16, %rsp
    iretq

    .section .rodata
    .balign 8
    .global aios_isr_table
aios_isr_table:
    .macro AIOS_ISR_ENTRY n
    .quad aios_isr_\n
    .endm
    .macro AIOS_ISR_ENTRY_N n
    AIOS_ISR_ENTRY %n
    .endm
    .set aios_vector, 0
    .rept 256
    AIOS_ISR_ENTRY_N aios_vector
    .set aios_vector, aios_vector + 1
    .endr
    .noaltmacro
    .text
)");
// clang-format on
