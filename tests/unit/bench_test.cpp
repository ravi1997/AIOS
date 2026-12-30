#include "aios/nn/bench.hpp"

#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/avx2_ops.hpp"
#include "aios/nn/command_completer.hpp"
#include "aios/nn/eval.hpp"
#include "aios/nn/freestanding/complete_service.hpp"
#include "aios/nn/freestanding/completer_model.hpp"
#include "aios/nn/freestanding/completer_q8_model.hpp"
#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/intent_classifier.hpp"
#include "aios/nn/intent_parser.hpp"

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
    REQUIRE(report.results.size() == 4 * backends);
    CHECK(report.outputs_match);
    for (const BenchResult& r : report.results) {
        CAPTURE(r.workload);
        CAPTURE(r.backend);
        CHECK((r.backend == "reference" || r.backend == "avx2"));
        CHECK((r.workload == "forward" || r.workload == "decode_cached" || r.workload == "decode_q8" ||
               r.workload == "decode_q4"));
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
    CHECK(json.find("\"workload\":\"decode_q4\"") != std::string::npos);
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

TEST_CASE("judge cost measurement reports every judge against its declared kCost (M5.27)") {
    const std::vector<JudgeCost> costs = measure_judge_costs(1);
    REQUIRE(costs.size() == 4);
    CHECK(costs[1].judgments == kCommandAlphabet.size());  // the empty prefix and each character but newline
    CHECK(costs[0].judge == "intent_classifier");
    CHECK(costs[0].budget_ns == IntentClassifier::kCost.cpu_ns);
    CHECK(costs[1].judge == "command_completer");
    CHECK(costs[2].judge == "intent_parser");
    CHECK(costs[1].budget_ns == CommandCompleter::kCost.cpu_ns);
    // M5.70: the kernel's freestanding intent service, over requests filling its whole text with
    // words of every length, is held to the hosted parser's declared cost.
    CHECK(costs[3].judge == "intent_service");
    CHECK(costs[3].budget_ns == IntentParser::kCost.cpu_ns);
    CHECK(costs[3].judgments == 12);
    for (const JudgeCost& c : costs) {
        CHECK(c.worst_ns > 0);
        CHECK(c.judgments >= 1);
        CHECK(c.within_budget() == (c.worst_ns <= c.budget_ns));
    }
    const std::string json = to_json(costs);
    CHECK(json.find("\"judge\":\"intent_classifier\"") != std::string::npos);
    CHECK(json.find("\"within_budget\":") != std::string::npos);
    CHECK_THROWS_AS((void)measure_judge_costs(0), std::invalid_argument);
}

TEST_CASE("the completion bench counts the steps complete_k saves by reading the prompt once (M5.59)") {
    const std::vector<CompletionCost> costs = measure_completion_steps("hist", 1);
    REQUIRE(costs.size() == 4);
    CHECK(costs[0].workload == "complete");
    CHECK(costs[0].k == 1);
    const std::size_t one = costs[0].steps;
    CHECK(one > 4);  // the prompt and its continuation
    for (std::size_t k = 1; k <= 3; ++k) {
        const CompletionCost& c = costs[k];
        CAPTURE(k);
        CHECK(c.workload == "complete_k");
        CHECK(c.k == k);
        CHECK(c.naive_steps == k * one);  // k separate complete() calls
        CHECK(c.steps <= c.naive_steps);
        CHECK(c.ns > 0);
    }
    CHECK(costs[1].steps == one);                  // one alternative is one completion
    CHECK(costs[3].steps < costs[3].naive_steps);  // the prompt is read once, not three times
    const std::string json = to_json(costs);
    CHECK(json.find("\"workload\":\"complete_k\"") != std::string::npos);
    CHECK(json.find("\"naive_steps\":") != std::string::npos);
    CHECK_THROWS_AS((void)measure_completion_steps("hist", 0), std::invalid_argument);
    CHECK_THROWS_AS((void)measure_completion_steps("HIST", 1), std::invalid_argument);  // outside the alphabet
}

TEST_CASE("the completion bench takes any prefix and flags a complete_k that costs more than k completions (M5.65)") {
    for (const std::string_view prefix : {"hist", "s", "rem"}) {
        CAPTURE(prefix);
        const std::vector<CompletionCost> costs = measure_completion_steps(prefix, 1);
        REQUIRE(costs.size() == 4);
        CHECK(all_save(costs));
        CHECK(costs[3].saves());
    }
    CompletionCost worse{.workload = "complete_k", .k = 2, .steps = 11, .naive_steps = 10, .ns = 1};
    CHECK_FALSE(worse.saves());
    CompletionCost even = worse;
    even.steps = 10;
    CHECK(even.saves());  // equal cost is not a regression
    CHECK_FALSE(all_save({even, worse}));
    CHECK(all_save({}));
    CHECK(to_json(std::vector{worse}).find("\"saves\":false") != std::string::npos);
    CHECK(to_json(std::vector{even}).find("\"saves\":true") != std::string::npos);
}

TEST_CASE("the completion bench measures the Q8_0 completer next to the F32 one (M5.71)") {
    const std::vector<CompletionCost> f32 = measure_completion_steps("hist", 1);
    const std::vector<CompletionCost> q8 = measure_completion_steps("hist", 1, CompleterWeights::Q8_0);
    REQUIRE(q8.size() == 4);
    for (std::size_t i = 0; i < 4; ++i) {
        CAPTURE(i);
        CHECK(f32[i].weights == "f32");
        CHECK(q8[i].weights == "q8_0");
        CHECK(q8[i].workload == f32[i].workload);
        CHECK(q8[i].k == f32[i].k);
        CHECK(q8[i].ns > 0);
        CHECK(q8[i].saves());
    }
    // "hist" completes to "history" with either weights, so the step counts agree.
    CHECK(q8[0].steps == f32[0].steps);
    const std::string json = to_json(q8);
    CHECK(json.find("\"weights\":\"q8_0\"") != std::string::npos);
    CHECK_THROWS_AS((void)measure_completion_steps("HIST", 1, CompleterWeights::Q8_0), std::invalid_argument);
}

TEST_CASE("the completion bench times the hosted completer beside the freestanding one, F32 and Q8_0 (M5.84)") {
    for (const CompleterWeights w : {CompleterWeights::F32, CompleterWeights::Q8_0}) {
        const std::vector<CompletionCost> fs_costs = measure_completion_steps("hist", 1, w);
        const std::vector<CompletionCost> hosted = measure_hosted_completion("hist", 1, w);
        REQUIRE(hosted.size() == fs_costs.size());
        for (std::size_t i = 0; i < hosted.size(); ++i) {
            CAPTURE(i);
            CHECK(fs_costs[i].engine == "freestanding");
            CHECK(hosted[i].engine == "hosted");
            CHECK(hosted[i].workload == fs_costs[i].workload);
            CHECK(hosted[i].weights == fs_costs[i].weights);
            CHECK(hosted[i].k == fs_costs[i].k);
            CHECK(hosted[i].ns > 0);
            CHECK(hosted[i].steps == 0);  // the hosted completer counts no steps
            CHECK(hosted[i].saves());
        }
        CHECK_THROWS_AS((void)measure_hosted_completion("hist", 0, w), std::invalid_argument);
        CHECK_THROWS_AS((void)measure_hosted_completion("HIST", 1, w), std::invalid_argument);
    }
    const std::string json = to_json(measure_hosted_completion("hist", 1));
    CHECK(json.find("\"engine\":\"hosted\"") != std::string::npos);
    CHECK(to_json(measure_completion_steps("hist", 1)).find("\"engine\":\"freestanding\"") != std::string::npos);
}

TEST_CASE("the completion bench reports each engine's working memory beside its time (M5.88)") {
    namespace fs = aios::nn::fs;
    const CommandCompleter f32 = CommandCompleter::train_default();
    const std::uint64_t hosted_bytes = completer_working_set_bytes(f32.model().config());
    REQUIRE(hosted_bytes > 0);
    const std::uint64_t fs_f32 =
        (fs::kv_floats(fs::completer_model()) + fs::complete_floats(fs::completer_model())) * sizeof(float);
    const std::uint64_t fs_q8 =
        (fs::kv_floats(fs::completer_q8_model()) + fs::complete_floats(fs::completer_q8_model())) * sizeof(float);
    for (const CompleterWeights w : {CompleterWeights::F32, CompleterWeights::Q8_0}) {
        CAPTURE(static_cast<int>(w));
        for (const CompletionCost& c : measure_completion_steps("hist", 1, w)) {
            // The freestanding engine holds one KV cache and its step buffers: what the kernel service
            // keeps on its stack (fits_service_stack).
            CHECK(c.memory_bytes == (w == CompleterWeights::F32 ? fs_f32 : fs_q8));
            CHECK(c.memory_bytes <= fs::completion::kServiceBufferBytes);
        }
        for (const CompletionCost& c : measure_hosted_completion("hist", 1, w)) {
            // The hosted engine is charged its judge's bound, two KV caches plus activations.
            CHECK(c.memory_bytes == hosted_bytes);
        }
    }
    CHECK(to_json(measure_completion_steps("hist", 1)).find(std::format("\"memory_bytes\":{}", fs_f32)) !=
          std::string::npos);
}

TEST_CASE("the completion bench times a candidate completer file on the same workloads (M5.91)") {
    const CommandCompleter f32 = CommandCompleter::train_default();
    for (const GgufWeights w : {GgufWeights::F32, GgufWeights::Q8_0}) {
        CAPTURE(static_cast<int>(w));
        const auto file = load_completer_file(save_gguf(f32.model(), w));
        REQUIRE(file.has_value());
        CHECK(file->working_set_bytes == completer_working_set_bytes(f32.model().config()));
        const std::vector<CompletionCost> hosted = measure_hosted_completion("hist", 1);
        const std::vector<CompletionCost> candidate = measure_completer_file(*file, "hist", 1);
        REQUIRE(candidate.size() == hosted.size());
        for (std::size_t i = 0; i < candidate.size(); ++i) {
            CAPTURE(i);
            CHECK(candidate[i].engine == "candidate");
            CHECK(candidate[i].weights == "file");
            CHECK(candidate[i].workload == hosted[i].workload);
            CHECK(candidate[i].k == hosted[i].k);
            CHECK(candidate[i].ns > 0);
            CHECK(candidate[i].memory_bytes == file->working_set_bytes);
        }
        CHECK_THROWS_AS((void)measure_completer_file(*file, "hist", 0), std::invalid_argument);
        CHECK_THROWS_AS((void)measure_completer_file(*file, "HIST", 1), std::invalid_argument);
    }
}

TEST_CASE("the completion bench times the hosted completer on each backend with identical answers (M5.93)") {
    const bool fast = avx2::available();
    for (const CompleterWeights w : {CompleterWeights::F32, CompleterWeights::Q8_0}) {
        CAPTURE(static_cast<int>(w));
        const std::vector<CompletionCost> one = measure_hosted_completion("hist", 1, w);
        const std::vector<CompletionCost> both = measure_hosted_backends("hist", 1, w);
        // The reference rows first, then (when the CPU has it) the same workloads on AVX2.
        REQUIRE(both.size() == one.size() * (fast ? 2 : 1));
        for (std::size_t i = 0; i < both.size(); ++i) {
            CAPTURE(i);
            const CompletionCost& c = both[i];
            const CompletionCost& same = one[i % one.size()];
            CHECK(c.backend == (i < one.size() ? "reference" : "avx2"));
            CHECK(c.engine == "hosted");
            CHECK(c.workload == same.workload);
            CHECK(c.weights == same.weights);
            CHECK(c.k == same.k);
            CHECK(c.ns > 0);
            CHECK(c.memory_bytes == same.memory_bytes);
        }
        // Each row of measure_hosted_completion names the backend it ran on.
        for (const CompletionCost& c : one) {
            CHECK(c.backend == (fast ? "avx2" : "reference"));
        }
        CHECK_THROWS_AS((void)measure_hosted_backends("hist", 0, w), std::invalid_argument);
        CHECK_THROWS_AS((void)measure_hosted_backends("HIST", 1, w), std::invalid_argument);
    }
    // The freestanding engine has one scalar path; its rows say so.
    for (const CompletionCost& c : measure_completion_steps("hist", 1)) {
        CHECK(c.backend == "scalar");
    }
    const std::string json = to_json(measure_hosted_backends("hist", 1));
    CHECK(json.find("\"backend\":\"reference\"") != std::string::npos);
    CHECK((json.find("\"backend\":\"avx2\"") != std::string::npos) == fast);
}

TEST_CASE("the backend comparison refuses completers whose answers differ between backends (M5.93)") {
    using Completion = CommandCompleter::Completion;
    const std::vector<Completion> a{{.text = "ory", .confidence = 0.5F}};
    std::vector<Completion> b = a;
    CHECK(same_completions(a, b));
    b[0].confidence = std::nextafter(0.5F, 1.0F);  // one ulp apart is a different answer
    CHECK_FALSE(same_completions(a, b));
    b = a;
    b[0].text = "orx";
    CHECK_FALSE(same_completions(a, b));
    b = a;
    b.push_back(a[0]);
    CHECK_FALSE(same_completions(a, b));
    // NaN confidences compare by their bits, not with ==.
    const std::vector<Completion> nan{{.text = "ory", .confidence = std::numeric_limits<float>::quiet_NaN()}};
    CHECK(same_completions(nan, nan));
}

TEST_CASE("replay: every held-out line completes to the same bits on the reference backend and AVX2 (M5.97)") {
    if (!avx2::available()) {
        MESSAGE("no AVX2 on this CPU: the reference backend is the only one");
        return;
    }
    namespace fs = aios::nn::fs;
    const CommandCompleter f32 = CommandCompleter::train_default();
    auto loaded = load_gguf_q8_transformer(save_gguf(f32.model(), GgufWeights::Q8_0));
    REQUIRE(loaded.has_value());
    const Q8CommandCompleter q8(std::move(*loaded), fs::kCompleterQ8FileHash);

    const auto replay = [](const auto& completer, const char* weights) {
        CAPTURE(weights);
        // What one backend answers for every prefix of every held-out line: complete_k(3) (empty on refusal).
        const auto answers = [&completer] {
            std::vector<std::vector<CommandCompleter::Completion>> out;
            std::size_t lines = 0;
            const EvalScore score = evaluate_completer([&](std::string_view line) -> std::optional<std::string> {
                ++lines;
                for (std::size_t n = 0; n <= line.size(); ++n) {
                    auto top = completer.complete_k(line.substr(0, n), 3);
                    out.push_back(top ? std::move(*top) : std::vector<CommandCompleter::Completion>{});
                }
                auto done = completer.complete(line);
                return done ? std::optional<std::string>(std::move(done->text)) : std::nullopt;
            });
            CHECK(lines == score.total);
            return std::pair{score.correct, out};
        };
        const auto fast = answers();
        const auto reference = [&] {
            const avx2::ForceReference force;
            return answers();
        }();
        CHECK(fast.first == reference.first);  // the same eval score
        REQUIRE(fast.second.size() == reference.second.size());
        CHECK(fast.second.size() > 21);  // every prefix of the 21 held-out lines
        std::size_t answered = 0;
        for (std::size_t i = 0; i < fast.second.size(); ++i) {
            CAPTURE(i);
            CHECK(same_completions(fast.second[i], reference.second[i]));
            answered += fast.second[i].empty() ? 0U : 1U;
        }
        CHECK(answered > 0);
    };
    replay(f32, "f32");
    replay(q8, "q8_0");
}

TEST_CASE("bench JSON lines name the CPU they were measured on (M5.114)") {
    const std::string cpu = cpu_brand();
    CHECK_FALSE(cpu.empty());   // the CPUID brand string, or "unknown"
    CHECK(cpu.front() != ' ');  // padding trimmed
    CHECK(cpu.back() != ' ');
    CHECK(cpu.find('\0') == std::string::npos);
    CHECK(cpu_brand() == cpu);  // the same machine every time

    CHECK(with_cpu(R"({"intent":[]})", "Some CPU @ 2.00GHz") == R"({"intent":[],"cpu":"Some CPU @ 2.00GHz"})");
    CHECK(with_cpu("{}", "x") == R"({"cpu":"x"})");  // no stray comma on an empty object
    CHECK(with_cpu("{ \n\t}", "x") == R"({ 
	"cpu":"x"})");                               // nor on one with whitespace inside
    // A brand string is data: quotes, backslashes and control bytes are escaped, never break the line.
    CHECK(with_cpu("{}", "a\"b\\c\n") == R"({"cpu":"a\"b\\c\u000a"})");
    CHECK_THROWS_AS((void)with_cpu("not json", "x"), std::invalid_argument);
    CHECK_THROWS_AS((void)with_cpu("", "x"), std::invalid_argument);
}
