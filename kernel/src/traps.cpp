// CPU exception policy. A breakpoint is a resumable trap; every other exception is fatal for now and
// prints a register dump on COM1. TODO(roadmap M6.8): faults in user domains go to their handler.

#include <cstdint>

#include "aios/kernel/arch/x86_64/cpu.hpp"
#include "aios/kernel/arch/x86_64/idt.hpp"
#include "aios/kernel/arch/x86_64/smp.hpp"
#include "aios/kernel/domain.hpp"
#include "aios/kernel/qemu.hpp"
#include "aios/kernel/serial.hpp"

namespace {

using aios::kernel::arch::InterruptFrame;
namespace serial = aios::kernel::serial;

constexpr std::uint64_t kBreakpoint = 3;
constexpr std::uint64_t kPageFault = 14;
constexpr std::uint64_t kSpuriousVector = 0xFF;

void reg(const char* name, std::uint64_t value) noexcept {
    serial::write("  ");
    serial::write(name);
    serial::write(" ");
    serial::write_hex(value);
    serial::write("\n");
}

void announce(const char* kind, const InterruptFrame& f) noexcept {
    serial::write("AIOS kernel: ");
    serial::write(kind);
    serial::write(" ");
    serial::write(aios::kernel::arch::exception_mnemonic(f.vector));
    serial::write(" (vector ");
    serial::write_dec(f.vector);
    serial::write(")\n");
}

}  // namespace

extern "C" InterruptFrame* aios_isr_dispatch(InterruptFrame* frame) noexcept {
    const InterruptFrame& f = *frame;
    if (f.vector == kBreakpoint) {
        announce("trap", f);
        return frame;
    }
    if (f.vector >= 32) {
        if (auto handler = aios::kernel::arch::interrupt_handler(f.vector); handler != nullptr) {
            handler(*frame);
            // Only the boot CPU runs domains, so only its frames can belong to a preempted thread.
            return aios::kernel::arch::smp::on_boot_cpu() ? aios::kernel::frame_to_resume(frame) : frame;
        }
        if (f.vector == kSpuriousVector) {
            return frame;  // spurious LAPIC interrupts need no EOI
        }
        serial::write("AIOS kernel: unexpected interrupt vector ");
        serial::write_dec(f.vector);
        serial::write("\n");
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        aios::kernel::arch::halt_forever();
    }

    // A user fault ends the domain, not the kernel. NMI (2), #DF (8) and #MC (18) report the machine
    // or the kernel, not the code that happened to run, so they stay fatal even from ring 3.
    const bool machine_event = f.vector == 2 || f.vector == 8 || f.vector == 18;
    if ((f.cs & 3U) == 3U && !machine_event) {
        aios::kernel::kill_current_domain(f.vector);
    }

    announce("fatal", f);
    reg("rip", f.rip);
    reg("error", f.error_code);
    if (f.vector == kPageFault) {
        reg("cr2", aios::kernel::arch::read_cr2());
    }
    reg("rsp", f.rsp);
    reg("rflags", f.rflags);
    reg("cs", f.cs);
    reg("rax", f.rax);
    reg("rbx", f.rbx);
    reg("rcx", f.rcx);
    reg("rdx", f.rdx);
    reg("rsi", f.rsi);
    reg("rdi", f.rdi);
    reg("rbp", f.rbp);
    serial::write("AIOS kernel: halted\n");
    aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
    aios::kernel::arch::halt_forever();
}
