// Two user programs that talk over an IPC endpoint (see syscall.hpp for the calls and the message
// layout). The server (rdi = endpoint handle with Receive) answers Add requests (tag 0xadd, two
// int64) with Sum replies (tag 0x5a, one int64) until it gets tag 0, and exits 5 unless it received
// exactly the client's two valid requests (so a rejected call that leaked through fails). The client (rdi = endpoint
// handle with Send, rsi = console handle) first checks that it cannot receive on the endpoint, then
// checks that calls with a missing (0) or read-only reply buffer fail with BadUserPointer and an
// oversized message with TooLarge, all before anything reaches the server, then asks for 40 + 2,
// prints a line only if the reply is 42, and tells the server to stop.
// TODO(roadmap M7.1): write these in C++ once user programs are built as ELF images.

// clang-format off
asm(R"(
    .section .rodata.aios_ipc_images, "a"
    .balign 16
    .global aios_server_image_start
    .global aios_server_image_end
aios_server_image_start:
    movq %rdi, %r12
    xorl %r13d, %r13d
    subq $256, %rsp
1:
    movl $3, %eax
    movq %r12, %rdi
    movq %rsp, %rsi
    syscall
    testq %rax, %rax
    jnz 3f
    incq %r13
    cmpq $0, (%rsp)
    je 2f
    movq 16(%rsp), %rax
    addq 24(%rsp), %rax
    movq $0x5a, 128(%rsp)
    movl $8, 140(%rsp)
    movq %rax, 144(%rsp)
    movl $5, %eax
    leaq 128(%rsp), %rdi
    syscall
    testq %rax, %rax
    jnz 3f
    jmp 1b
2:
    movq $0, 128(%rsp)
    movl $0, 140(%rsp)
    movl $5, %eax
    leaq 128(%rsp), %rdi
    syscall
    xorl %edi, %edi
    cmpq $2, %r13
    je 4f
    movl $5, %edi
4:
    xorl %eax, %eax
    syscall
3:
    movl $4, %edi
    xorl %eax, %eax
    syscall
aios_server_image_end:

    .balign 16
    .global aios_client_image_start
    .global aios_client_image_end
aios_client_image_start:
    movq %rdi, %r12
    movq %rsi, %r13
    subq $256, %rsp
    movl $3, %eax
    movq %r12, %rdi
    movq %rsp, %rsi
    syscall
    cmpq $3, %rax
    jne 3f
    movq $0xadd, (%rsp)
    movl $16, 12(%rsp)
    movl $4, %eax
    movq %r12, %rdi
    movq %rsp, %rsi
    xorl %edx, %edx
    syscall
    cmpq $4, %rax
    jne 3f
    movl $4, %eax
    movq %r12, %rdi
    movq %rsp, %rsi
    leaq aios_client_image_start(%rip), %rdx
    syscall
    cmpq $4, %rax
    jne 3f
    movl $113, 12(%rsp)
    movl $4, %eax
    movq %r12, %rdi
    movq %rsp, %rsi
    leaq 128(%rsp), %rdx
    syscall
    cmpq $5, %rax
    jne 3f
    movq $0xadd, (%rsp)
    movl $16, 12(%rsp)
    movq $40, 16(%rsp)
    movq $2, 24(%rsp)
    movl $4, %eax
    movq %r12, %rdi
    movq %rsp, %rsi
    leaq 128(%rsp), %rdx
    syscall
    testq %rax, %rax
    jnz 3f
    cmpq $0x5a, 128(%rsp)
    jne 3f
    cmpq $42, 144(%rsp)
    jne 3f
    movl $1, %eax
    movq %r13, %rdi
    leaq 9f(%rip), %rsi
    movl $(10f - 9f), %edx
    syscall
    movq $0, (%rsp)
    movl $0, 12(%rsp)
    movl $4, %eax
    movq %r12, %rdi
    movq %rsp, %rsi
    leaq 128(%rsp), %rdx
    syscall
    xorl %edi, %edi
    xorl %eax, %eax
    syscall
3:
    movl $3, %edi
    xorl %eax, %eax
    syscall
9:
    .ascii "AIOS user: client got 40 + 2 = 42 over IPC\n"
10:
aios_client_image_end:
    .text
)");
// clang-format on

// Preemption check: the spinner never blocks or exits; the talker (rdi = console handle) prints a
// line and exits. The talker can only run if the timer takes the CPU away from the spinner.
// The spinner also leaves state the kernel must not leak or trust: a marker in xmm0 (the talker
// exits 1 unless it starts with a clean xmm0), a zero FS base, and RFLAGS.AC set. The spinner checks
// its marker on every turn and exits 1 if a switch lost it, so it must end stopped at the deadline.
// clang-format off
asm(R"(
    .section .rodata.aios_spin_images, "a"
    .balign 16
    .global aios_spinner_image_start
    .global aios_spinner_image_end
aios_spinner_image_start:
    movabsq $0x5a5a5a5a5a5a5a5a, %rbx
    movq %rbx, %xmm0
    movl $0x1b, %eax
    movl %eax, %fs
    pushfq
    orq $0x40000, (%rsp)
    popfq
1:
    pause
    movq %xmm0, %rcx
    cmpq %rbx, %rcx
    je 1b
    movl $1, %edi
    xorl %eax, %eax
    syscall
aios_spinner_image_end:

    .balign 16
    .global aios_talker_image_start
    .global aios_talker_image_end
aios_talker_image_start:
    movq %xmm0, %rax
    testq %rax, %rax
    jnz 11f
    movl $1, %eax
    leaq 9f(%rip), %rsi
    movl $(10f - 9f), %edx
    syscall
    xorl %edi, %edi
    xorl %eax, %eax
    syscall
11:
    movl $1, %edi
    xorl %eax, %eax
    syscall
9:
    .ascii "AIOS user: domain 5 ran while domain 4 was spinning\n"
10:
aios_talker_image_end:

    // Waits on the endpoint in rdi for a message that never comes.
    .balign 16
    .global aios_waiter_image_start
    .global aios_waiter_image_end
aios_waiter_image_start:
    subq $256, %rsp
    movl $3, %eax
    movq %rsp, %rsi
    syscall
    movl $2, %edi
    xorl %eax, %eax
    syscall
aios_waiter_image_end:
    .text
)");
// clang-format on
