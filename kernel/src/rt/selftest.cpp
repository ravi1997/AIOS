// Boot-time check that the freestanding C++ runtime works: throw, catch by base, rethrow, RTTI.
#include <cstddef>
#include <cstdint>
#include <exception>
#include <typeinfo>

#include "aios/kernel/rt.hpp"

// rt/heap.cpp; the freestanding <cstdlib> does not declare them.
extern "C" void* malloc(std::size_t size);
extern "C" void* calloc(std::size_t count, std::size_t size);

namespace aios::kernel::rt {
namespace {

struct KernelError : std::exception {
    explicit KernelError(int code) noexcept : code_(code) {}
    [[nodiscard]] const char* what() const noexcept override { return "KernelError"; }
    [[nodiscard]] int code() const noexcept { return code_; }

private:
    int code_;
};

struct NestedError final : KernelError {
    using KernelError::KernelError;
};

[[gnu::noinline]] void thrower(int code) {
    throw NestedError(code);
}

[[gnu::noinline]] int rethrower(int code) {
    try {
        thrower(code);
    } catch (...) {
        throw;
    }
    return -1;
}

}  // namespace

bool cxx_selftest() noexcept {
    // Requests the heap can never satisfy fail cleanly instead of wrapping during rounding.
    if (malloc(SIZE_MAX) != nullptr || calloc(1, SIZE_MAX) != nullptr) {
        return false;
    }
    try {
        rethrower(42);
    } catch (const std::exception& e) {
        const auto* kernel_error = dynamic_cast<const KernelError*>(&e);
        return kernel_error != nullptr && kernel_error->code() == 42 && typeid(e) == typeid(NestedError) &&
               typeid(e) != typeid(KernelError);
    } catch (...) {
        return false;
    }
    return false;
}

[[noreturn]] void throw_uncaught() {
    throw KernelError(7);
}

}  // namespace aios::kernel::rt
