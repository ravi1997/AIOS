// PS/2 keyboard driver domain (roadmap M14.1b2b). It holds, by handle: 0 console (Write), 1 the
// i8042 data port 0x60 (Read, Write), 2 its status and command port 0x64 (Read, Write), 3 the
// endpoint the kernel notifies on IRQ 1 (Receive). It sets the controller up (devices off, output
// flushed, self-test, first port's IRQ and scan code translation on, first port on), says it is
// ready, then decodes scan codes on each interrupt and edits a line with them (roadmap M14.1c1:
// echo, Backspace, Ctrl+U) until Enter, and prints the line it got. Exits 0, or the step that failed.

#include <cstdint>

#include "aios/kernel/input/line_editor.hpp"
#include "aios/kernel/input/ps2_keyboard.hpp"
#include "aios/user/sys.hpp"

namespace {

namespace user = aios::user;

constexpr std::uint64_t kData = 1;
constexpr std::uint64_t kCommand = 2;  // reads give the status
constexpr std::uint64_t kIrq = 3;
constexpr std::uint64_t kOutputFull = 1U << 0;
constexpr std::uint64_t kInputFull = 1U << 1;
constexpr int kSpins = 100'000;

std::uint64_t status() noexcept {
    std::uint64_t value = 0;
    return user::port_in(kCommand, value) == user::SysError::Ok ? value : ~std::uint64_t{0};
}

/// Waits until the controller takes a byte, then writes it to `port`.
bool put(std::uint64_t port, std::uint64_t byte) noexcept {
    for (int i = 0; i < kSpins; ++i) {
        if ((status() & kInputFull) == 0) {
            return user::port_out(port, byte) == user::SysError::Ok;
        }
    }
    return false;
}

/// Waits for the controller's next output byte.
bool get(std::uint64_t& byte) noexcept {
    for (int i = 0; i < kSpins; ++i) {
        const std::uint64_t s = status();
        if (s != ~std::uint64_t{0} && (s & kOutputFull) != 0) {
            return user::port_in(kData, byte) == user::SysError::Ok;
        }
    }
    return false;
}

std::uint64_t set_up() noexcept {
    std::uint64_t byte = 0;
    if (!put(kCommand, 0xAD) || !put(kCommand, 0xA7)) {  // both devices off
        return 1;
    }
    for (int i = 0; i < 16 && (status() & kOutputFull) != 0; ++i) {  // flush
        (void)user::port_in(kData, byte);
    }
    if (!put(kCommand, 0xAA) || !get(byte) || byte != 0x55) {  // controller self-test
        return 2;
    }
    std::uint64_t config = 0;
    if (!put(kCommand, 0x20) || !get(config)) {
        return 3;
    }
    config = (config | 0x01U | 0x40U) & ~std::uint64_t{0x10};  // IRQ 1, translation, clock on
    if (!put(kCommand, 0x60) || !put(kData, config & 0xFF) || !put(kCommand, 0xAE)) {
        return 4;
    }
    return 0;
}

}  // namespace

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t /*unused*/) noexcept {
    if (const std::uint64_t failed = set_up(); failed != 0) {
        return failed;
    }
    constexpr char kReady[] = "AIOS user: keyboard ready\n";
    if (user::print(console, kReady) != user::SysError::Ok) {
        return 5;
    }
    aios::kernel::input::ScancodeDecoder decoder;
    aios::kernel::input::LineEditor<32> editor;
    user::Message note;
    while (true) {
        if (user::wait(kIrq, note) != user::SysError::Ok) {
            return 6;
        }
        while ((status() & kOutputFull) != 0) {
            std::uint64_t byte = 0;
            if (user::port_in(kData, byte) != user::SysError::Ok) {
                return 7;
            }
            const auto key = decoder.feed(static_cast<std::uint8_t>(byte));
            if (!key || key->ascii == 0) {
                continue;
            }
            const auto step = editor.feed(key->ascii);
            if (!step.echo.empty() &&
                user::debug_write(console, step.echo.data(), step.echo.size()) != user::SysError::Ok) {
                return 8;
            }
            if (step.done) {
                char line[64] = "AIOS user: keyboard typed '";
                std::size_t at = sizeof "AIOS user: keyboard typed '" - 1;
                for (const char c : editor.line()) {
                    line[at++] = c;
                }
                line[at++] = '\'';
                line[at++] = '\n';
                return user::debug_write(console, line, at) == user::SysError::Ok ? 0 : 9;
            }
        }
    }
}
