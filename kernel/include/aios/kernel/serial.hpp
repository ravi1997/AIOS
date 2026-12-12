#pragma once

#include <cstddef>
#include <cstdint>

namespace aios::kernel::serial {

/// COM1 at 115200 8N1. v0.1's only console.
void init() noexcept;
void write(const char* s) noexcept;

/// Writes exactly `len` bytes, NULs included.
void write(const char* s, std::size_t len) noexcept;

/// Writes `value` as 0x-prefixed, 16-digit lower-case hex.
void write_hex(std::uint64_t value) noexcept;

/// Writes `value` in decimal.
void write_dec(std::uint64_t value) noexcept;

}  // namespace aios::kernel::serial
