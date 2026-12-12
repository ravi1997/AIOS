#pragma once

// A doctest-compatible shim for running hosted test files inside the kernel image. It supports the
// subset the core suites use: TEST_CASE, CHECK, CHECK_FALSE, REQUIRE and REQUIRE_FALSE. Failures are
// printed on COM1; REQUIRE throws (exceptions work in the kernel) to abandon the test case.
// Test cases register themselves from static constructors, which rt::init runs.

namespace aios::kernel::testing {

struct TestCase {
    const char* name;
    void (*body)();
    TestCase* next;
};

struct RequireFailed {};

void register_test(TestCase* test) noexcept;
void report_failure(const char* file, int line, const char* expression) noexcept;

struct Registrar {
    explicit Registrar(TestCase* test) noexcept { register_test(test); }
};

struct Summary {
    int cases = 0;
    int failed_cases = 0;
    int failed_checks = 0;
};

/// Runs every registered test case in registration order and prints one line per failure.
Summary run_all() noexcept;

}  // namespace aios::kernel::testing

#define AIOS_DOCTEST_CAT_(a, b) a##b
#define AIOS_DOCTEST_CAT(a, b) AIOS_DOCTEST_CAT_(a, b)
#define AIOS_DOCTEST_CASE(id, name)                                                                                 \
    static void id();                                                                                               \
    static ::aios::kernel::testing::TestCase AIOS_DOCTEST_CAT(id, _case){name, &id, nullptr};                       \
    static const ::aios::kernel::testing::Registrar AIOS_DOCTEST_CAT(id, _registrar){&AIOS_DOCTEST_CAT(id, _case)}; \
    static void id()
#define TEST_CASE(name) AIOS_DOCTEST_CASE(AIOS_DOCTEST_CAT(aios_test_case_, __COUNTER__), name)

#define CHECK(...) \
    ((__VA_ARGS__) ? static_cast<void>(0) : ::aios::kernel::testing::report_failure(__FILE__, __LINE__, #__VA_ARGS__))
#define CHECK_FALSE(...) CHECK(!(__VA_ARGS__))
#define REQUIRE(...)                                                                   \
    do {                                                                               \
        if (!(__VA_ARGS__)) {                                                          \
            ::aios::kernel::testing::report_failure(__FILE__, __LINE__, #__VA_ARGS__); \
            throw ::aios::kernel::testing::RequireFailed{};                            \
        }                                                                              \
    } while (false)
#define REQUIRE_FALSE(...) REQUIRE(!(__VA_ARGS__))
