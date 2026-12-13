#include "aios/nn/bench.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "aios/nn/avx2_ops.hpp"
#include "aios/nn/command_completer.hpp"
#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/intent_classifier.hpp"
#include "aios/nn/intent_parser.hpp"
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
    std::vector<std::uint32_t> q4;
};

struct Quantized {
    const Q8Transformer* q8;
    const Q4Transformer* q4;
};

Outputs run_backend(const BenchConfig& c, const TinyTransformer& model, Quantized q,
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
        out.q8 = q.q8->generate_cached(prompt, c.decode_tokens);
    }
    results.push_back(
        {.workload = "decode_q8", .backend = backend, .tokens = c.repeats * c.decode_tokens, .seconds = since(start)});

    start = Clock::now();
    for (std::size_t r = 0; r < c.repeats; ++r) {
        out.q4 = q.q4->generate_cached(prompt, c.decode_tokens);
    }
    results.push_back(
        {.workload = "decode_q4", .backend = backend, .tokens = c.repeats * c.decode_tokens, .seconds = since(start)});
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
    auto q4 = load_gguf_q4_transformer(save_gguf(model, GgufWeights::Q4_0));
    if (!q4) {
        throw std::logic_error("aios::nn::run_bench: Q4_0 round trip failed");
    }
    const Quantized quantized{.q8 = &*q8, .q4 = &*q4};
    std::vector<std::uint32_t> full(max_seq);
    for (std::size_t i = 0; i < full.size(); ++i) {
        full[i] = static_cast<std::uint32_t>(((i * 7) + 3) % config.model.vocab);
    }

    BenchReport report{.config = config, .results = {}, .outputs_match = true};
    Outputs reference;
    {
        const avx2::ForceReference force;
        reference = run_backend(config, model, quantized, full, "reference", report.results);
    }
    if (avx2::available()) {
        const Outputs fast = run_backend(config, model, quantized, full, "avx2", report.results);
        report.outputs_match = bit_equal(fast.logits, reference.logits) && fast.cached == reference.cached &&
                               fast.q8 == reference.q8 && fast.q4 == reference.q4;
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

namespace {

/// Cost of one input: the fastest of `repeats` runs, so a preempted run on a shared machine does not
/// count as the judge's cost.
template <typename F>
std::uint64_t input_ns(std::size_t repeats, F f) {
    std::uint64_t best = UINT64_MAX;
    for (std::size_t r = 0; r < repeats; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        f();
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0);
        best = std::min(best, static_cast<std::uint64_t>(ns.count()));
    }
    return best;
}

}  // namespace

std::vector<JudgeCost> measure_judge_costs(std::size_t repeats) {
    if (repeats == 0) {
        throw std::invalid_argument("measure_judge_costs: repeats must be at least 1");
    }
    std::vector<JudgeCost> out;

    const IntentClassifier intent = IntentClassifier::train_default();
    std::string text(IntentClassifier::kMaxTextBytes, 'w');  // words of 7 letters: the most features
    for (std::size_t i = 7; i < text.size(); i += 8) {
        text[i] = ' ';
    }
    out.push_back({.judge = "intent_classifier",
                   .judgments = 1,
                   .worst_ns = input_ns(repeats, [&] { (void)intent.classify(text); }),
                   .budget_ns = IntentClassifier::kCost.cpu_ns});

    const CommandCompleter completer = CommandCompleter::train_default();
    std::vector<std::string> prefixes{""};
    for (const char c : kCommandAlphabet) {
        if (c != '\n') {
            prefixes.emplace_back(1, c);
        }
    }
    std::uint64_t worst = 0;
    for (const std::string& p : prefixes) {
        worst = std::max(worst, input_ns(repeats, [&] { (void)completer.complete(p); }));
    }
    out.push_back({.judge = "command_completer",
                   .judgments = prefixes.size(),
                   .worst_ns = worst,
                   .budget_ns = CommandCompleter::kCost.cpu_ns});

    // The parser's worst case: kMaxSlotTokens tokens filling the classifier's kMaxTextBytes.
    const IntentParser parser = IntentParser::train_default();
    std::string request;
    const std::size_t word = (IntentClassifier::kMaxTextBytes / IntentParser::kMaxSlotTokens) - 1;
    for (std::size_t i = 0; i < IntentParser::kMaxSlotTokens; ++i) {
        request.append(word, i % 2 == 0 ? 'f' : '/');
        request += ' ';
    }
    out.push_back({.judge = "intent_parser",
                   .judgments = 1,
                   .worst_ns = input_ns(repeats, [&] { (void)parser.parse(request); }),
                   .budget_ns = IntentParser::kCost.cpu_ns});
    return out;
}

std::string to_json(const std::vector<JudgeCost>& costs) {
    std::string s = R"({"judges":[)";
    for (std::size_t i = 0; i < costs.size(); ++i) {
        const JudgeCost& c = costs[i];
        s += std::format(R"({}{{"judge":"{}","judgments":{},"worst_ns":{},"budget_ns":{},"within_budget":{}}})",
                         i == 0 ? "" : ",", c.judge, c.judgments, c.worst_ns, c.budget_ns, c.within_budget());
    }
    return s + "]}";
}

}  // namespace aios::nn
