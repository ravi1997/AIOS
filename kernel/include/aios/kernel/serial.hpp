#pragma once

namespace aios::kernel::serial {

/// COM1 at 115200 8N1. v0.1's only console.
void init() noexcept;
void write(const char* s) noexcept;

}  // namespace aios::kernel::serial
