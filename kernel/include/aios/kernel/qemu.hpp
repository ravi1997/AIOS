#pragma once

#include <cstdint>

namespace aios::kernel::qemu {

/// Values written to QEMU's isa-debug-exit device (iobase 0xf4). QEMU exits with (value << 1) | 1,
/// so Success gives host status 33 and Failure gives 35. Only used when the kernel command line
/// has the `qemu-exit` flag, so real hardware never sees the port write.
enum class ExitCode : std::uint32_t { Success = 0x10, Failure = 0x11 };

/// Enables `exit()`. Called once from kmain when the command line asks for it.
void enable_exit() noexcept;

/// Leaves QEMU with `code` if enabled; otherwise returns and the caller halts as usual.
void exit(ExitCode code) noexcept;

}  // namespace aios::kernel::qemu
