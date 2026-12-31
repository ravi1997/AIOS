// M5.91 review: the optional candidate timing of `aios-nn-bench --eval <file>` runs after the score is
// printed, so an allocation failure in it must never escape and turn a passing score into exit 1.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/bench.hpp"
#include "aios/nn/command_completer.hpp"
#include "aios/nn/gguf_transformer.hpp"
#include "alloc_counter.hpp"

using namespace aios::nn;

TEST_CASE("candidate timing survives an allocation failure anywhere and reports no rows (M5.91)") {
    const std::vector<std::uint8_t> file = save_gguf(CommandCompleter::train_default().model(), GgufWeights::Q8_0);
    const std::size_t before = g_allocations.load();
    const std::string full = candidate_timing_json(file, "hist", 1);
    const std::size_t total = g_allocations.load() - before;
    REQUIRE(full.find("\"engine\":\"candidate\"") != std::string::npos);
    REQUIRE(total > 8);
    // Fail the first allocations, then points spread across loading, training, timing and JSON.
    std::vector<std::size_t> points{0, 1, 2, 3};
    for (std::size_t i = 1; i < 8; ++i) {
        points.push_back(total * i / 8);
    }
    points.push_back(total - 1);
    for (const std::size_t n : points) {
        CAPTURE(n);
        std::string out;
        {
            const FailAllocation fail(n);
            CHECK_NOTHROW(out = candidate_timing_json(file, "hist", 1));
        }
        CHECK((out.empty() || out == R"({"completions":[]})"));
    }
}

TEST_CASE("naming the CPU on the optional timing line survives an allocation failure (M5.114 review)") {
    const std::string timing = R"({"completions":[]})";
    const std::string full = try_with_cpu(timing, "Some CPU");
    REQUIRE(full == R"({"completions":[],"cpu":"Some CPU"})");
    for (std::size_t n = 0; n < 4; ++n) {
        CAPTURE(n);
        std::string out = "unset";
        {
            const FailAllocation fail(n);
            CHECK_NOTHROW(out = try_with_cpu(timing, "Some CPU"));
        }
        // Either the decorated line or nothing, so the caller prints the plain timing line instead.
        CHECK((out.empty() || out == full));
    }
    CHECK(try_with_cpu("not json", "x").empty());  // never throws, even on a malformed line
}
