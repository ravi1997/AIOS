// A user program that uses device capabilities (see syscall.hpp): rdi = a DMA Frame capability
// (Read, Write), rsi = a read-only DeviceFrame capability for the q35 host bridge's PCI
// configuration page. It checks that a kernel address and a second mapping at the same address
// are refused, maps the DMA page and writes the page's physical address
// into its first word (the kernel checks it afterwards through the HHDM), then maps the
// configuration page and exits with the PCI vendor id it reads there (0x8086 on q35), or with
// 1-5 for the first check that failed.
// TODO(roadmap M7.1): write these in C++ once user programs are built as ELF images.

// clang-format off
asm(R"(
    .section .rodata.aios_device_images, "a"
    .balign 16
    .global aios_dma_image_start
    .global aios_dma_image_end
aios_dma_image_start:
    movq %rdi, %r12
    movq %rsi, %r13
    subq $64, %rsp
    movl $6, %eax
    movq %r13, %rdi
    movabsq $0xffff800000000000, %rsi
    syscall
    cmpq $4, %rax
    movl $1, %edi
    jne 9f
    movl $6, %eax
    movq %r12, %rdi
    movq $0x10000000, %rsi
    syscall
    testq %rax, %rax
    movl $2, %edi
    jnz 9f
    movl $6, %eax
    movq %r12, %rdi
    movq $0x10000000, %rsi
    syscall
    cmpq $9, %rax
    movl $3, %edi
    jne 9f
    movl $7, %eax
    movq %r12, %rdi
    movq %rsp, %rsi
    syscall
    testq %rax, %rax
    movl $4, %edi
    jnz 9f
    movq (%rsp), %rax
    movq %rax, 0x10000000
    movl $6, %eax
    movq %r13, %rdi
    movq $0x10001000, %rsi
    syscall
    testq %rax, %rax
    movl $5, %edi
    jnz 9f
    movzwl 0x10001000, %edi
9:
    xorl %eax, %eax
    syscall
aios_dma_image_end:
    .text
)");
// clang-format on
