#include "aios/nn/bench.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "aios/nn/avx2_ops.hpp"
#include "aios/nn/command_completer.hpp"
#include "aios/nn/freestanding/completer_model.hpp"
#include "aios/nn/freestanding/completer_q8_model.hpp"
#include "aios/nn/freestanding/intent_service.hpp"
#include "aios/nn/freestanding/transformer.hpp"
#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/intent_classifier.hpp"
#include "aios/nn/intent_parser.hpp"
#include "aios/nn/q8_transformer.hpp"
#include "aios/nn/tensor.hpp"

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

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

    // M5.70: the freestanding intent service (the kernel's) on requests filling its whole text with
    // words of 1..12 characters, held to the parser's budget: it does the parser's work.
    namespace svc = aios::nn::fs::intent_service;
    constexpr std::size_t kWordLengths = 12;
    std::uint64_t service_worst = 0;
    for (std::size_t w = 1; w <= kWordLengths; ++w) {
        svc::Request req;
        for (std::size_t i = 0; i < svc::kMaxText; ++i) {
            const char letter = (i / (w + 1)) % 2 == 0 ? 'f' : '/';
            req.text[i] = i % (w + 1) == w ? ' ' : letter;  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
        }
        req.length = svc::kMaxText;
        service_worst = std::max(service_worst, input_ns(repeats, [&] { (void)svc::answer(req); }));
    }
    out.push_back({.judge = "intent_service",
                   .judgments = kWordLengths,
                   .worst_ns = service_worst,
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

namespace {

template <typename Model>
std::vector<CompletionCost> completion_steps(const Model& m, std::string_view weights, std::string_view prefix,
                                             std::size_t repeats) {
    namespace fs = aios::nn::fs;
    const char* alphabet = static_cast<const char*>(fs::kCompleterAlphabet);
    const std::size_t alen = sizeof fs::kCompleterAlphabet - 1;
    std::vector<float> kv(fs::kv_floats(m));
    std::vector<float> work(fs::complete_floats(m));
    constexpr std::size_t kSlot = 64;
    std::vector<char> out(fs::kMaxTop * kSlot);
    std::vector<long> lengths(fs::kMaxTop);
    std::vector<float> confidences(fs::kMaxTop);
    // Runs `once` `repeats` times; returns its steps (the same every time) and the fastest time.
    const auto timed = [repeats](const auto& once) {
        std::size_t steps = 0;
        std::uint64_t best = UINT64_MAX;
        for (std::size_t r = 0; r < repeats; ++r) {
            const auto start = std::chrono::steady_clock::now();
            if (!once(steps)) {
                throw std::invalid_argument("measure_completion_steps: the completer refused the prefix");
            }
            const auto ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start);
            best = std::min(best, static_cast<std::uint64_t>(std::max<std::int64_t>(ns.count(), 1)));
        }
        return std::pair{steps, best};
    };
    const std::uint64_t bytes = (kv.size() + work.size()) * sizeof(float);
    std::vector<CompletionCost> costs;
    const auto [one, one_ns] = timed([&](std::size_t& steps) {
        float confidence = 0.0F;
        return fs::complete(m, alphabet, alen, prefix.data(), prefix.size(), kv.data(), work.data(), out.data(), kSlot,
                            &confidence, &steps) >= 0;
    });
    costs.push_back({.workload = "complete",
                     .weights = std::string(weights),
                     .k = 1,
                     .steps = one,
                     .naive_steps = one,
                     .ns = one_ns,
                     .memory_bytes = bytes});
    for (std::size_t k = 1; k <= 3; ++k) {
        const auto [steps, ns] = timed([&](std::size_t& counted) {
            return fs::complete_k(m, alphabet, alen, prefix.data(), prefix.size(), kv.data(), work.data(), k,
                                  out.data(), kSlot, lengths.data(), confidences.data(), &counted) >= 0;
        });
        costs.push_back({.workload = "complete_k",
                         .weights = std::string(weights),
                         .k = k,
                         .steps = steps,
                         .naive_steps = k * one,
                         .ns = ns,
                         .memory_bytes = bytes});
    }
    return costs;
}

}  // namespace

std::vector<CompletionCost> measure_completion_steps(std::string_view prefix, std::size_t repeats,
                                                     CompleterWeights weights) {
    if (repeats == 0) {
        throw std::invalid_argument("measure_completion_steps: repeats must be at least 1");
    }
    namespace fs = aios::nn::fs;
    if (weights == CompleterWeights::Q8_0) {
        return completion_steps(fs::completer_q8_model(), "q8_0", prefix, repeats);
    }
    return completion_steps(fs::completer_model(), "f32", prefix, repeats);
}

namespace {

template <typename Completer>
std::vector<CompletionCost> hosted_completion(const Completer& c, std::uint64_t bytes, std::string_view weights,
                                              std::string_view prefix, std::size_t repeats,
                                              std::string_view engine = "hosted") {
    const auto timed = [repeats](const auto& once) {
        std::uint64_t best = UINT64_MAX;
        for (std::size_t r = 0; r < repeats; ++r) {
            const auto start = std::chrono::steady_clock::now();
            if (!once()) {
                throw std::invalid_argument("measure_hosted_completion: the completer refused the prefix");
            }
            const auto ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start);
            best = std::min(best, static_cast<std::uint64_t>(std::max<std::int64_t>(ns.count(), 1)));
        }
        return best;
    };
    std::vector<CompletionCost> costs;
    costs.push_back({.workload = "complete",
                     .weights = std::string(weights),
                     .engine = std::string(engine),
                     .k = 1,
                     .ns = timed([&] { return c.complete(prefix).has_value(); }),
                     .memory_bytes = bytes});
    for (std::size_t k = 1; k <= 3; ++k) {
        costs.push_back({.workload = "complete_k",
                         .weights = std::string(weights),
                         .engine = std::string(engine),
                         .k = k,
                         .ns = timed([&] { return c.complete_k(prefix, k).has_value(); }),
                         .memory_bytes = bytes});
    }
    return costs;
}

}  // namespace

namespace {

// Runs fn(completer, bytes, weights) on the hosted default completer with the chosen weights.
template <typename Fn>
auto with_hosted(CompleterWeights weights, const char* who, Fn&& fn) {
    const CommandCompleter f32 = CommandCompleter::train_default();
    const std::uint64_t bytes = completer_working_set_bytes(f32.model().config());
    if (weights == CompleterWeights::Q8_0) {
        auto q8 = load_gguf_q8_transformer(save_gguf(f32.model(), GgufWeights::Q8_0));
        if (!q8) {
            throw std::logic_error(std::string(who) + ": the default completer did not round-trip as Q8_0");
        }
        const Q8CommandCompleter c(std::move(*q8), fs::kCompleterQ8FileHash);
        return std::forward<Fn>(fn)(c, bytes, std::string_view("q8_0"));
    }
    return std::forward<Fn>(fn)(f32, bytes, std::string_view("f32"));
}

std::string_view current_backend() noexcept {
    return avx2::available() ? "avx2" : "reference";
}

// What a completer answers for `prefix`: complete() then complete_k(3); empty when it refuses.
template <typename Completer>
std::vector<CommandCompleter::Completion> answers(const Completer& c, std::string_view prefix) {
    std::vector<CommandCompleter::Completion> out;
    if (auto one = c.complete(prefix)) {
        out.push_back(std::move(*one));
    }
    if (auto top = c.complete_k(prefix, 3)) {
        out.insert(out.end(), top->begin(), top->end());
    }
    return out;
}

}  // namespace

std::vector<CompletionCost> measure_hosted_completion(std::string_view prefix, std::size_t repeats,
                                                      CompleterWeights weights) {
    if (repeats == 0) {
        throw std::invalid_argument("measure_hosted_completion: repeats must be at least 1");
    }
    return with_hosted(weights, "measure_hosted_completion",
                       [&](const auto& c, std::uint64_t bytes, std::string_view w) {
                           auto costs = hosted_completion(c, bytes, w, prefix, repeats);
                           for (CompletionCost& cost : costs) {
                               cost.backend = current_backend();
                           }
                           return costs;
                       });
}

bool same_completions(std::span<const CommandCompleter::Completion> a,
                      std::span<const CommandCompleter::Completion> b) noexcept {
    return std::ranges::equal(a, b, [](const auto& x, const auto& y) {
        return x.text == y.text &&
               std::bit_cast<std::uint32_t>(x.confidence) == std::bit_cast<std::uint32_t>(y.confidence);
    });
}

std::vector<CompletionCost> measure_hosted_backends(std::string_view prefix, std::size_t repeats,
                                                    CompleterWeights weights) {
    if (repeats == 0) {
        throw std::invalid_argument("measure_hosted_backends: repeats must be at least 1");
    }
    return with_hosted(weights, "measure_hosted_backends", [&](const auto& c, std::uint64_t bytes, std::string_view w) {
        std::vector<CompletionCost> costs;
        std::vector<CommandCompleter::Completion> reference;
        {
            const avx2::ForceReference force;
            reference = answers(c, prefix);
            costs = hosted_completion(c, bytes, w, prefix, repeats);
            for (CompletionCost& cost : costs) {
                cost.backend = "reference";
            }
        }
        if (avx2::available()) {
            if (!same_completions(reference, answers(c, prefix))) {
                throw std::logic_error("measure_hosted_backends: AVX2 and the reference backend answered differently");
            }
            auto fast = hosted_completion(c, bytes, w, prefix, repeats);
            for (CompletionCost& cost : fast) {
                cost.backend = "avx2";
            }
            costs.insert(costs.end(), fast.begin(), fast.end());
        }
        return costs;
    });
}

std::vector<CompletionCost> measure_completer_file(const CompleterFile& file, std::string_view prefix,
                                                   std::size_t repeats) {
    if (repeats == 0) {
        throw std::invalid_argument("measure_completer_file: repeats must be at least 1");
    }
    if (!file.complete || !file.complete_k) {
        throw std::invalid_argument("measure_completer_file: the file has no completer");
    }
    // hosted_completion calls c.complete / c.complete_k; adapt the file's two functions to that shape.
    struct Adapter {
        const CompleterFile* f;
        [[nodiscard]] auto complete(std::string_view p) const { return f->complete(p); }
        [[nodiscard]] auto complete_k(std::string_view p, std::size_t k) const { return f->complete_k(p, k); }
    };
    auto costs = hosted_completion(Adapter{&file}, file.working_set_bytes, "file", prefix, repeats, "candidate");
    for (CompletionCost& cost : costs) {
        cost.backend = current_backend();
    }
    return costs;
}

std::string candidate_timing_json(std::span<const std::uint8_t> file, std::string_view prefix,
                                  std::size_t repeats) noexcept {
    try {
        std::vector<CompletionCost> costs;
        if (const auto loaded = load_completer_file(file)) {
            try {
                costs = measure_hosted_completion(prefix, repeats);
                const auto candidate = measure_completer_file(*loaded, prefix, repeats);
                costs.insert(costs.end(), candidate.begin(), candidate.end());
            } catch (const std::invalid_argument&) {  // the candidate refused the prefix: no rows
                costs.clear();
            }
        }
        return to_json(costs);
    } catch (...) {  // NOLINT(bugprone-empty-catch): the empty report below
    }
    try {
        return R"({"completions":[]})";
    } catch (...) {
        return {};
    }
}

bool all_save(const std::vector<CompletionCost>& costs) noexcept {
    return std::ranges::all_of(costs, [](const CompletionCost& c) { return c.saves(); });
}

std::string to_json(const std::vector<CompletionCost>& costs) {
    std::string s = R"({"completions":[)";
    for (std::size_t i = 0; i < costs.size(); ++i) {
        const CompletionCost& c = costs[i];
        s += std::format(
            R"({}{{"workload":"{}","weights":"{}","engine":"{}","backend":"{}","k":{},"steps":{},"naive_steps":{},"ns":{},"memory_bytes":{},"saves":{}}})",
            i == 0 ? "" : ",", c.workload, c.weights, c.engine, c.backend, c.k, c.steps, c.naive_steps, c.ns,
            c.memory_bytes, c.saves());
    }
    return s + "]}";
}

std::string cpu_brand() {
    std::string brand;
#if defined(__x86_64__) || defined(__i386__)
    unsigned int max_leaf = 0;
    unsigned int unused = 0;
    if (__get_cpuid(0x80000000U, &max_leaf, &unused, &unused, &unused) != 0 && max_leaf >= 0x80000004U) {
        for (unsigned int leaf = 0x80000002U; leaf <= 0x80000004U; ++leaf) {
            unsigned int a = 0;
            unsigned int b = 0;
            unsigned int c = 0;
            unsigned int d = 0;
            if (__get_cpuid(leaf, &a, &b, &c, &d) == 0) {
                return "unknown";
            }
            for (const unsigned int r : {a, b, c, d}) {
                for (unsigned int shift = 0; shift < 32; shift += 8) {
                    brand.push_back(static_cast<char>((r >> shift) & 0xffU));
                }
            }
        }
    }
#endif
    brand = brand.substr(0, brand.find('\0'));
    const auto first = brand.find_first_not_of(' ');
    if (first == std::string::npos) {
        return "unknown";
    }
    return brand.substr(first, brand.find_last_not_of(' ') - first + 1);
}

std::string with_cpu(std::string_view json, std::string_view cpu) {
    if (json.size() < 2 || json.front() != '{' || json.back() != '}') {
        throw std::invalid_argument("with_cpu: not a JSON object");
    }
    std::string out(json.substr(0, json.size() - 1));
    // An object with only whitespace inside is empty too, and takes no comma (M5.114 review).
    const bool empty = json.substr(1, json.size() - 2).find_first_not_of(" \t\r\n") == std::string_view::npos;
    out += empty ? R"("cpu":")" : R"(,"cpu":")";
    for (const char c : cpu) {
        const auto byte = static_cast<unsigned char>(c);
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (byte < 0x20) {
            out += std::format("\\u{:04x}", byte);
        } else {
            out += c;
        }
    }
    return out + "\"}";
}

std::string try_with_cpu(std::string_view json, std::string_view cpu) noexcept {
    try {
        return with_cpu(json, cpu);
    } catch (...) {  // NOLINT(bugprone-empty-catch): the caller prints the plain line instead
    }
    return {};
}

}  // namespace aios::nn
