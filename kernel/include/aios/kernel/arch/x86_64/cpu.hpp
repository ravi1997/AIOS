#pragma once

// Privileged x86-64 instructions the kernel needs, as inline functions.

#include <cstdint>

namespace aios::kernel::arch {

inline std::uint64_t read_cr2() noexcept {
    std::uint64_t value = 0;
    asm volatile("mov %%cr2, %0" : "=r"(value));
    return value;
}

[[noreturn]] inline void halt_forever() noexcept {
    for (;;) {
        asm volatile("cli; hlt");
    }
}

}  // namespace aios::kernel::arch
