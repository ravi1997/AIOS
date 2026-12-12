// Entry point the kernel calls when it was built with a test suite (see kmain.cpp).
#include <doctest/doctest.h>

#include "aios/kernel/serial.hpp"

extern "C" bool aios_kernel_test_suite() noexcept {
    namespace serial = aios::kernel::serial;
    const auto summary = aios::kernel::testing::run_all();
    serial::write("AIOS kernel: governor tests: ");
    serial::write_dec(static_cast<std::uint64_t>(summary.cases - summary.failed_cases));
    serial::write(" of ");
    serial::write_dec(static_cast<std::uint64_t>(summary.cases));
    serial::write(" test cases passed\n");
    return summary.cases > 0 && summary.failed_cases == 0;  // an empty registry is a broken build
}
