#include <doctest/doctest.h>

#include "aios/kernel/serial.hpp"

namespace aios::kernel::testing {
namespace {

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
TestCase* g_first = nullptr;
TestCase* g_last = nullptr;
int g_failures_in_case = 0;
const char* g_current = "";
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

}  // namespace

void register_test(TestCase* test) noexcept {
    test->next = nullptr;
    if (g_last == nullptr) {
        g_first = test;
    } else {
        g_last->next = test;
    }
    g_last = test;
}

void report_failure(const char* file, int line, const char* expression) noexcept {
    ++g_failures_in_case;
    serial::write("AIOS kernel: test failed: ");
    serial::write(g_current);
    serial::write(" at ");
    serial::write(file);
    serial::write(":");
    serial::write_dec(static_cast<std::uint64_t>(line));
    serial::write(": ");
    serial::write(expression);
    serial::write("\n");
}

Summary run_all() noexcept {
    Summary summary;
    for (TestCase* t = g_first; t != nullptr; t = t->next) {
        g_current = t->name;
        g_failures_in_case = 0;
        try {
            t->body();
        } catch (const RequireFailed&) {
            // already reported
        } catch (...) {
            report_failure("", 0, "unexpected exception");
        }
        ++summary.cases;
        summary.failed_checks += g_failures_in_case;
        summary.failed_cases += g_failures_in_case > 0 ? 1 : 0;
    }
    return summary;
}

}  // namespace aios::kernel::testing
