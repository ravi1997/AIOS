#include "aios/kernel/qemu.hpp"

#include "aios/kernel/arch/x86_64/io.hpp"

namespace aios::kernel::qemu {
namespace {

constexpr std::uint16_t kDebugExitPort = 0xf4;
bool g_exit_enabled = false;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

}  // namespace

void enable_exit() noexcept {
    g_exit_enabled = true;
}

void exit(ExitCode code) noexcept {
    if (g_exit_enabled) {
        arch::outl(kDebugExitPort, static_cast<std::uint32_t>(code));
    }
}

}  // namespace aios::kernel::qemu
