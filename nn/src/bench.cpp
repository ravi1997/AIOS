#include "aios/nn/bench.hpp"

#include <chrono>
#include <cstdint>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "aios/nn/avx2_ops.hpp"
#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/q8_transformer.hpp"
#include "aios/nn/tensor.hpp"

namespace aios::nn {
namespace {

using Clock = std::chrono::steady_clock;

double since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

/// What one backend produced, kept to compare backends bit for bit.
struct Outputs {
    Tensor logits{Shape{}};
    std::vector<std::uint32_t> cached;
    std::vector<std::uint32_t> q8;
};

Outputs run_backend(const BenchConfig& c, const TinyTransformer& model, const Q8Transformer& q8,
                    const std::vector<std::uint32_t>& full, const std::string& backend,
                    std::vector<BenchResult>& results) {
    Outputs out;
    const std::span<const std::uint32_t> prompt = std::span(full).first(c.prompt_tokens);

    auto start = Clock::now();
    for (std::size_t r = 0; r < c.repeats; ++r) {
        out.logits = model.forward(full);
    }
    results.push_back(
        {.workload = "forward", .backend = backend, .tokens = c.repeats * full.size(), .seconds = since(start)});

    start = Clock::now();
    for (std::size_t r = 0; r < c.repeats; ++r) {
        out.cached = model.generate_cached(prompt, c.decode_tokens);
    }
    results.push_back({.workload = "decode_cached",
                       .backend = backend,
                       .tokens = c.repeats * c.decode_tokens,
                       .seconds = since(start)});

    start = Clock::now();
    for (std::size_t r = 0; r < c.repeats; ++r) {
        out.q8 = q8.generate_cached(prompt, c.decode_tokens);
    }
    results.push_back(
        {.workload = "decode_q8", .backend = backend, .tokens = c.repeats * c.decode_tokens, .seconds = since(start)});
    return out;
}

}  // namespace

BenchReport run_bench(const BenchConfig& config) {
    const std::size_t max_seq = config.model.max_seq;
    if (config.repeats == 0 || config.prompt_tokens == 0 || config.decode_tokens == 0 ||
        config.prompt_tokens > max_seq || config.decode_tokens > max_seq - config.prompt_tokens) {
        throw std::invalid_argument("aios::nn::run_bench: prompt and decode must fit the context, repeats >= 1");
    }
    const TinyTransformer model(config.model, 1);
    auto q8 = load_gguf_q8_transformer(save_gguf(model, GgufWeights::Q8_0));
    if (!q8) {
        throw std::logic_error("aios::nn::run_bench: Q8_0 round trip failed");
    }
    std::vector<std::uint32_t> full(max_seq);
    for (std::size_t i = 0; i < full.size(); ++i) {
        full[i] = static_cast<std::uint32_t>(((i * 7) + 3) % config.model.vocab);
    }

    BenchReport report{.config = config, .results = {}, .outputs_match = true};
    Outputs reference;
    {
        const avx2::ForceReference force;
        reference = run_backend(config, model, *q8, full, "reference", report.results);
    }
    if (avx2::available()) {
        const Outputs fast = run_backend(config, model, *q8, full, "avx2", report.results);
        report.outputs_match =
            bit_equal(fast.logits, reference.logits) && fast.cached == reference.cached && fast.q8 == reference.q8;
    }
    return report;
}

std::string to_json(const BenchReport& report) {
    const BenchConfig& c = report.config;
    std::string out =
        std::format(R"({{"config":{{"vocab":{},"d_model":{},"n_heads":{},"d_ff":{},"n_layers":{},"max_seq":{},)"
                    R"("prompt_tokens":{},"decode_tokens":{},"repeats":{}}},"outputs_match":{},"results":[)",
                    c.model.vocab, c.model.d_model, c.model.n_heads, c.model.d_ff, c.model.n_layers, c.model.max_seq,
                    c.prompt_tokens, c.decode_tokens, c.repeats, report.outputs_match);
    for (std::size_t i = 0; i < report.results.size(); ++i) {
        const BenchResult& r = report.results[i];
        out += std::format(R"({}{{"workload":"{}","backend":"{}","tokens":{},"seconds":{},"tokens_per_second":{}}})",
                           i == 0 ? "" : ",", r.workload, r.backend, r.tokens, r.seconds, r.tokens_per_second());
    }
    out += "]}";
    return out;
}

}  // namespace aios::nn
