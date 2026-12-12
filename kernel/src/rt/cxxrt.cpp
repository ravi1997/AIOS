// Glue between GCC's C++ runtime libraries and the kernel.
//
// libgcc_eh finds unwind tables through glibc's _dl_find_object; the kernel answers for its own
// image using the .eh_frame_hdr the linker builds (-Wl,--eh-frame-hdr). libsupc++ keeps its
// per-thread exception state in __thread variables, so the boot CPU gets a static TLS block
// (x86-64 TLS variant II: FS points just past the block, and [FS:0] holds FS itself).
// The pthread calls are single-CPU stubs. TODO(smp): real locks and per-CPU TLS once APs are started.
// Interrupt handlers never throw, and GCC's libraries use the red zone, so hardware interrupts
// run on an IST stack (arch::ist::kInterrupt).

#include <cstddef>
#include <cstdint>
#include <exception>

#include "aios/kernel/arch/x86_64/gdt.hpp"
#include "aios/kernel/arch/x86_64/usermode.hpp"
#include "aios/kernel/qemu.hpp"
#include "aios/kernel/rt.hpp"
#include "aios/kernel/serial.hpp"

// Linker script symbols.
extern "C" {
extern const std::byte __kernel_start[];
extern const std::byte __kernel_end[];
extern const std::byte __eh_frame_hdr_start[];
extern const std::byte __tdata_start[];
extern const std::byte __tdata_end[];
extern const std::byte __tbss_end[];
extern const std::byte __tls_align[];
using InitFn = void (*)();
extern const InitFn __init_array_start[];
extern const InitFn __init_array_end[];
}

// NOLINTBEGIN(readability-identifier-naming, cppcoreguidelines-avoid-non-const-global-variables)
extern "C" {

struct dl_find_object {
    unsigned long long dlfo_flags;
    void* dlfo_map_start;
    void* dlfo_map_end;
    void* dlfo_link_map;
    void* dlfo_eh_frame;
    unsigned long long dlfo_reserved[7];
};

int _dl_find_object(void* pc, dl_find_object* result) {
    const auto* p = static_cast<const std::byte*>(pc);
    if (p < __kernel_start || p >= __kernel_end) {
        return -1;
    }
    *result = dl_find_object{.dlfo_flags = 0,
                             .dlfo_map_start = const_cast<std::byte*>(__kernel_start),
                             .dlfo_map_end = const_cast<std::byte*>(__kernel_end),
                             .dlfo_link_map = nullptr,
                             .dlfo_eh_frame = const_cast<std::byte*>(__eh_frame_hdr_start),
                             .dlfo_reserved = {}};
    return 0;
}

int pthread_mutex_lock(void* /*mutex*/) {
    return 0;
}
int pthread_mutex_unlock(void* /*mutex*/) {
    return 0;
}
int pthread_cond_wait(void* /*cond*/, void* /*mutex*/) {
    return 0;
}
int pthread_cond_broadcast(void* /*cond*/) {
    return 0;
}

int pthread_once(int* once, void (*init)()) {
    if (*once == 0) {
        *once = 1;
        init();
    }
    return 0;
}

}  // extern "C"
// NOLINTEND(readability-identifier-naming, cppcoreguidelines-avoid-non-const-global-variables)

namespace aios::kernel::rt {
namespace {

constexpr std::size_t kTlsArena = 4096;
constexpr std::size_t kTlsArenaAlign = 64;
// One static TLS block per CPU, so thread_local kernel state (the C++ runtime's exception globals
// among it) is never shared between processors.
alignas(kTlsArenaAlign)
    std::byte g_tls[arch::kMaxCpus][kTlsArena];  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

void enable_sse() noexcept {
    std::uint64_t cr0 = 0;
    std::uint64_t cr4 = 0;
    asm volatile("mov %%cr0, %0" : "=r"(cr0));
    cr0 = (cr0 & ~(1ULL << 2)) | (1ULL << 1);  // clear EM, set MP
    asm volatile("mov %0, %%cr0" : : "r"(cr0));
    asm volatile("mov %%cr4, %0" : "=r"(cr4));
    cr4 |= (1ULL << 9) | (1ULL << 10);  // OSFXSR, OSXMMEXCPT
    asm volatile("mov %0, %%cr4" : : "r"(cr4));
    const std::uint32_t mxcsr = 0x1F80;  // all exceptions masked, round to nearest
    asm volatile("fninit; ldmxcsr %0" : : "m"(mxcsr));
}

void write_msr(std::uint32_t msr, std::uint64_t value) noexcept {
    asm volatile("wrmsr"
                 :
                 : "c"(msr), "a"(static_cast<std::uint32_t>(value)), "d"(static_cast<std::uint32_t>(value >> 32)));
}

[[noreturn]] void fatal(const char* message) noexcept {
    serial::write(message);
    serial::write("AIOS kernel: halted\n");
    qemu::exit(qemu::ExitCode::Failure);
    for (;;) {
        asm volatile("cli; hlt");
    }
}

void init_tls(std::uint32_t cpu) noexcept {
    const auto align = reinterpret_cast<std::uintptr_t>(__tls_align);
    const auto tdata = static_cast<std::size_t>(__tdata_end - __tdata_start);
    const auto memsz = static_cast<std::size_t>(__tbss_end - __tdata_start);
    const std::size_t block = (memsz + align - 1) & ~(align - 1);
    if (cpu >= arch::kMaxCpus || align > kTlsArenaAlign || block + sizeof(std::uint64_t) > kTlsArena) {
        fatal("AIOS kernel: static TLS does not fit the boot arena\n");
    }
    for (std::size_t i = 0; i < block; ++i) {
        g_tls[cpu][i] = i < tdata ? __tdata_start[i] : std::byte{0};
    }
    const auto thread_pointer = reinterpret_cast<std::uint64_t>(&g_tls[cpu][block]);
    *reinterpret_cast<std::uint64_t*>(&g_tls[cpu][block]) = thread_pointer;  // [FS:0] = FS
    constexpr std::uint32_t kFsBase = 0xC0000100;
    write_msr(kFsBase, thread_pointer);
    aios::kernel::arch::set_kernel_fs_base(thread_pointer);
}

[[noreturn]] void on_terminate() noexcept {
    fatal("AIOS kernel: terminate called\n");
}

}  // namespace

void init() noexcept {
    enable_sse();
    init_tls(0);
    for (const InitFn* fn = __init_array_start; fn != __init_array_end; ++fn) {
        (*fn)();
    }
    std::set_terminate(on_terminate);
}

void init_cpu(std::uint32_t cpu) noexcept {
    init_tls(cpu);
}

}  // namespace aios::kernel::rt
