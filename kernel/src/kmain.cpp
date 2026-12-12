#include <cstdint>

#include "aios/kernel/arch/x86_64/cpu.hpp"
#include "aios/kernel/arch/x86_64/gdt.hpp"
#include "aios/kernel/arch/x86_64/idt.hpp"
#include "aios/kernel/boot/limine.hpp"
#include "aios/kernel/cmdline.hpp"
#include "aios/kernel/qemu.hpp"
#include "aios/kernel/rt.hpp"
#include "aios/kernel/serial.hpp"

namespace {

[[noreturn]] void halt() noexcept {
    aios::kernel::arch::halt_forever();
}

// Provoke CPU exceptions on request so kernel-tests.sh can check the handlers.
void run_selftests(const char* cmdline) noexcept {
    using aios::kernel::cmdline::has_flag;
    if (has_flag(cmdline, "selftest-int3")) {
        asm volatile("int3");
        aios::kernel::serial::write("AIOS kernel: selftest resumed after #BP\n");
    }
    if (has_flag(cmdline, "selftest-ud2")) {
        asm volatile("ud2");
    }
    if (has_flag(cmdline, "selftest-uncaught")) {
        aios::kernel::rt::throw_uncaught();
    }
    if (has_flag(cmdline, "selftest-pf")) {
        constexpr std::uint64_t kUnmapped = 0x10;  // the lower half is not mapped
        asm volatile("movq $1, (%0)" : : "r"(kUnmapped) : "memory");
    }
}

std::uint64_t usable_bytes(const aios::kernel::limine::BootInfo& info) noexcept {
    std::uint64_t total = 0;
    for (std::uint64_t i = 0; i < info.memmap_count; ++i) {
        const auto* entry = info.memmap[i];
        if (entry->type == aios::kernel::limine::MemmapType::Usable) {
            total += entry->length;
        }
    }
    return total;
}

}  // namespace

// Entered by Limine in 64-bit long mode, higher half, interrupts off, on a bootloader stack.
extern "C" [[noreturn]] void kmain() {
    namespace serial = aios::kernel::serial;
    namespace limine = aios::kernel::limine;

    serial::init();
    if (!limine::base_revision_supported()) {
        serial::write("AIOS kernel: bootloader does not support Limine base revision 6\n");
        halt();
    }
    const limine::BootInfo info = limine::collect();
    if (aios::kernel::cmdline::has_flag(info.cmdline, "qemu-exit")) {
        aios::kernel::qemu::enable_exit();
    }
    if (info.hhdm_offset == 0 || info.memmap == nullptr) {
        serial::write("AIOS kernel: missing HHDM or memory map response\n");
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }

    serial::write("AIOS kernel: booted by Limine (base revision 6)\n");
    serial::write("AIOS kernel: hhdm offset ");
    serial::write_hex(info.hhdm_offset);
    serial::write("\nAIOS kernel: usable memory ");
    serial::write_dec(usable_bytes(info) / 1024);
    serial::write(" KiB in ");
    serial::write_dec(info.memmap_count);
    serial::write(" memory map entries\n");

    aios::kernel::arch::load_gdt();
    aios::kernel::arch::load_idt();
    serial::write("AIOS kernel: descriptor tables loaded\n");

    aios::kernel::rt::init();
    if (!aios::kernel::rt::cxx_selftest()) {
        serial::write("AIOS kernel: C++ runtime selftest failed\n");
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }
    serial::write("AIOS kernel: C++ runtime ok (throw, catch, RTTI)\n");
    run_selftests(info.cmdline);

    serial::write("AIOS kernel: ready\n");
    aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Success);
    halt();
}
