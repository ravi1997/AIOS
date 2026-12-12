#include <cstdint>

#include "aios/kernel/boot/limine.hpp"
#include "aios/kernel/cmdline.hpp"
#include "aios/kernel/qemu.hpp"
#include "aios/kernel/serial.hpp"

namespace {

[[noreturn]] void halt() noexcept {
    for (;;) {
        asm volatile("cli; hlt");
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
    serial::write("AIOS kernel: ready\n");
    aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Success);
    halt();
}
