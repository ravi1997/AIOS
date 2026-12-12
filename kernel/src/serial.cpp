#include "aios/kernel/serial.hpp"

#include <cstdint>

#include "aios/kernel/arch/x86_64/io.hpp"

namespace aios::kernel::serial {
namespace {

using arch::inb;
using arch::outb;

constexpr std::uint16_t kCom1 = 0x3F8;

}  // namespace

void init() noexcept {
    outb(kCom1 + 1, 0x00);  // disable interrupts
    outb(kCom1 + 3, 0x80);  // DLAB on
    outb(kCom1 + 0, 0x01);  // divisor 1 -> 115200 baud
    outb(kCom1 + 1, 0x00);
    outb(kCom1 + 3, 0x03);  // 8N1, DLAB off
    outb(kCom1 + 2, 0xC7);  // FIFO on, clear, 14-byte threshold
    outb(kCom1 + 4, 0x0B);  // DTR, RTS, OUT2
}

void write(const char* s) noexcept {
    for (; *s != '\0'; ++s) {
        while ((inb(kCom1 + 5) & 0x20U) == 0) {
        }
        outb(kCom1, static_cast<std::uint8_t>(*s));
    }
}

void write(const char* s, std::size_t len) noexcept {
    for (std::size_t i = 0; i < len; ++i) {
        while ((inb(kCom1 + 5) & 0x20U) == 0) {
        }
        outb(kCom1, static_cast<std::uint8_t>(s[i]));
    }
}

void write_hex(std::uint64_t value) noexcept {
    constexpr const char* kDigits = "0123456789abcdef";
    char buf[19] = {'0', 'x'};
    for (int i = 0; i < 16; ++i) {
        buf[2 + i] = kDigits[(value >> (60 - 4 * i)) & 0xFU];
    }
    buf[18] = '\0';
    write(buf);
}

void write_dec(std::uint64_t value) noexcept {
    char buf[21] = {};
    int pos = 20;
    do {
        buf[--pos] = static_cast<char>('0' + value % 10);
        value /= 10;
    } while (value != 0);
    write(&buf[pos]);
}

}  // namespace aios::kernel::serial
