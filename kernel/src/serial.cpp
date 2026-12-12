#include "aios/kernel/serial.hpp"

#include <cstdint>

namespace aios::kernel::serial {
namespace {

constexpr std::uint16_t kCom1 = 0x3F8;

inline void outb(std::uint16_t port, std::uint8_t value) noexcept {
    asm volatile("outb %0, %1" : : "a"(value), "Nd"(port));
}

inline std::uint8_t inb(std::uint16_t port) noexcept {
    std::uint8_t value = 0;
    asm volatile("inb %1, %0" : "=a"(value) : "Nd"(port));
    return value;
}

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
