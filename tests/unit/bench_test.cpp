#include "aios/nn/bench.hpp"

#include <stdexcept>
#include <string>

#include <doctest/doctest.h>

#include "aios/nn/avx2_ops.hpp"

using namespace aios::nn;

TEST_CASE("forcing the reference backend switches avx2:: off and back") {
    const bool before = avx2::available();
    {
        const avx2::ForceReference force;
        CHECK_FALSE(avx2::available());
        {
            const avx2::ForceReference nested;
            CHECK_FALSE(avx2::available());
        }
        CHECK_FALSE(avx2::available());  // still inside the outer scope
    }
    CHECK(avx2::available() == before);
}

TEST_CASE("the benchmark times every workload on every backend and the outputs agree") {
    const BenchConfig config{
        .model = TransformerConfig{.vocab = 32, .d_model = 32, .n_heads = 2, .d_ff = 32, .n_layers = 1, .max_seq = 16},
        .prompt_tokens = 4,
        .decode_tokens = 8,
        .repeats = 2};
    const BenchReport report = run_bench(config);
    const std::size_t backends = avx2::available() ? 2 : 1;
    REQUIRE(report.results.size() == 3 * backends);
    CHECK(report.outputs_match);
    for (const BenchResult& r : report.results) {
        CAPTURE(r.workload);
        CAPTURE(r.backend);
        CHECK((r.backend == "reference" || r.backend == "avx2"));
        CHECK((r.workload == "forward" || r.workload == "decode_cached" || r.workload == "decode_q8"));
        CHECK(r.tokens > 0);
        CHECK(r.seconds >= 0.0);
    }
    // forward runs the full context once per repeat; decoding produces decode_tokens per repeat.
    CHECK(report.results[0].workload == "forward");
    CHECK(report.results[0].tokens == 2 * 16);
    CHECK(report.results[1].tokens == 2 * 8);

    const std::string json = to_json(report);
    CHECK(json.find("\"outputs_match\":true") != std::string::npos);
    CHECK(json.find("\"workload\":\"decode_q8\"") != std::string::npos);
    CHECK(json.find("\"tokens_per_second\":") != std::string::npos);
}

TEST_CASE("a benchmark that cannot fit its context is refused") {
    BenchConfig config{};
    config.prompt_tokens = config.model.max_seq;  // no room to decode
    CHECK_THROWS_AS((void)run_bench(config), std::invalid_argument);
    BenchConfig none{};
    none.repeats = 0;
    CHECK_THROWS_AS((void)run_bench(none), std::invalid_argument);
}
