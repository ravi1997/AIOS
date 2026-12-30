#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "aios/nn/command_completer.hpp"
#include "aios/nn/transformer.hpp"

/// Inference benchmark harness (roadmap M5.22c): tokens per second for a full-context forward pass,
/// KV-cached greedy decoding and Q8_0 and Q4_0 decoding, on the scalar reference and (when the CPU has it) the
/// AVX2 backend. Timings are wall-clock and only reported; they never feed back into any result. The
/// backends must produce identical bits, so the report also says whether every output matched.
/// Hosted only (std::chrono); it lives in aios::nn_bench, outside the engine library.
namespace aios::nn {

struct BenchConfig {
    TransformerConfig model{.vocab = 256, .d_model = 64, .n_heads = 4, .d_ff = 256, .n_layers = 2, .max_seq = 64};
    std::size_t prompt_tokens = 8;
    std::size_t decode_tokens = 48;
    std::size_t repeats = 5;
};

struct BenchResult {
    std::string workload;  ///< "forward", "decode_cached", "decode_q8" or "decode_q4"
    std::string backend;   ///< "reference" or "avx2"
    std::size_t tokens{0};
    double seconds{0.0};
    [[nodiscard]] double tokens_per_second() const noexcept {
        return seconds > 0.0 ? static_cast<double>(tokens) / seconds : 0.0;
    }
};

struct BenchReport {
    BenchConfig config;
    std::vector<BenchResult> results;  ///< per backend: forward, decode_cached, decode_q8, decode_q4
    bool outputs_match{true};          ///< every backend gave bit-identical logits and the same tokens
};

/// Runs every workload `repeats` times per backend on a model built from a fixed seed. Throws
/// std::invalid_argument unless repeats >= 1, prompt_tokens >= 1, decode_tokens >= 1 and
/// prompt_tokens + decode_tokens <= max_seq, and the model is valid with d_model and d_ff multiples of
/// 32 (whole Q8_0 and Q4_0 blocks).
[[nodiscard]] BenchReport run_bench(const BenchConfig& config);

/// One JSON object: the configuration, outputs_match and each result with its tokens_per_second.
[[nodiscard]] std::string to_json(const BenchReport& report);

/// Wall-clock time of a judge's costliest input against its declared kCost.cpu_ns (roadmap M5.27). The
/// scheduler charges kCost before running a judge, so kCost must bound what is measured. Each input's
/// time is the fastest of the repeats (noise from preemption removed); worst_ns is the slowest input.
struct JudgeCost {
    std::string judge;         ///< "intent_classifier", "command_completer", "intent_parser" or "intent_service"
    std::size_t judgments{0};  ///< distinct inputs timed
    std::uint64_t worst_ns{0};
    std::uint64_t budget_ns{0};
    [[nodiscard]] bool within_budget() const noexcept { return worst_ns <= budget_ns; }
};

/// Trains the default IntentClassifier and CommandCompleter and times their costliest inputs `repeats`
/// times each: intent text of kMaxTextBytes, and completions of every prefix of length 0 and 1 (the longest
/// generations). Throws std::invalid_argument when repeats is 0.
[[nodiscard]] std::vector<JudgeCost> measure_judge_costs(std::size_t repeats);
/// One JSON object: {"judges":[{judge, judgments, worst_ns, budget_ns, within_budget}...]}.
[[nodiscard]] std::string to_json(const std::vector<JudgeCost>& costs);

/// Model steps and time of one completion by the baked freestanding completer (roadmap M5.59):
/// "complete" (k = 1) and "complete_k" for k = 1..3. naive_steps is what k separate complete() calls
/// would take, so naive_steps - steps is what reading the prompt once saves (M5.57). ns is the fastest
/// of the repeats.
struct CompletionCost {
    std::string workload;                ///< "complete" or "complete_k"
    std::string weights{"f32"};          ///< "f32" (completer_model.hpp) or "q8_0" (completer_q8_model.hpp, M5.71)
    std::string engine{"freestanding"};  ///< "freestanding" (fs::complete) or "hosted" (CommandCompleter, M5.84)
    /// Which kernels ran (M5.93): "scalar" for the freestanding engine's one path; for hosted and
    /// candidate rows "reference" (the scalar reference backend) or "avx2".
    std::string backend{"scalar"};
    std::size_t k{1};
    std::size_t steps{0};
    std::size_t naive_steps{0};
    std::uint64_t ns{0};
    /// Working memory of the engine in bytes (M5.88): for "freestanding", one KV cache plus step
    /// buffers, (kv_floats + complete_floats) * 4, what the kernel service holds on its stack; for
    /// "hosted", completer_working_set_bytes, the bound the hosted judge is charged.
    std::uint64_t memory_bytes{0};
    /// complete_k may never cost more model steps than k separate completions (M5.65).
    [[nodiscard]] bool saves() const noexcept { return steps <= naive_steps; }
};

/// True when every measured completion saves() (M5.65); `aios-nn-bench --completer` exits 1 otherwise.
[[nodiscard]] bool all_save(const std::vector<CompletionCost>& costs) noexcept;

/// Which baked completer the bench runs (M5.71): the F32 weights or their Q8_0 quantisation, which
/// the kernel completer serves since M5.46c3.
enum class CompleterWeights : std::uint8_t { F32, Q8_0 };

/// Completes `prefix` with complete() and complete_k(k = 1..3), `repeats` times each. Throws
/// std::invalid_argument when repeats is 0 or the completer refuses the prefix.
[[nodiscard]] std::vector<CompletionCost> measure_completion_steps(std::string_view prefix, std::size_t repeats,
                                                                   CompleterWeights weights = CompleterWeights::F32);
/// The same workloads on the hosted completer (M5.84): CommandCompleter::train_default() for F32, or
/// Q8CommandCompleter over its save_gguf Q8_0 file, which is what the baked Q8_0 blob holds. engine is
/// "hosted"; steps and naive_steps are 0, since the hosted completer counts no steps. Throws
/// std::invalid_argument when repeats is 0 or the completer refuses the prefix.
[[nodiscard]] std::vector<CompletionCost> measure_hosted_completion(std::string_view prefix, std::size_t repeats,
                                                                    CompleterWeights weights = CompleterWeights::F32);
/// measure_hosted_completion's workloads twice (M5.93): first on the reference backend (under
/// avx2::ForceReference), then, when avx2::available(), on AVX2, each row named by its backend. Before
/// timing, both backends complete `prefix` with complete() and complete_k(3); throws std::logic_error
/// unless their answers are the same bits (same_completions), and std::invalid_argument as
/// measure_hosted_completion does.
[[nodiscard]] std::vector<CompletionCost> measure_hosted_backends(std::string_view prefix, std::size_t repeats,
                                                                  CompleterWeights weights = CompleterWeights::F32);
/// True when both lists hold the same completions in the same order: equal text and confidences with
/// the same float bits (so one ulp apart differs, and a NaN equals the same NaN).
[[nodiscard]] bool same_completions(std::span<const CommandCompleter::Completion> a,
                                    std::span<const CommandCompleter::Completion> b) noexcept;
/// The same workloads on a candidate completer file as load_completer_file loaded it (M5.91), so
/// `aios-nn-bench --eval <file>` shows a slower replacement before `model use`: engine "candidate",
/// weights "file", steps 0, memory_bytes the file's completer_working_set_bytes. Throws
/// std::invalid_argument when repeats is 0 or the candidate refuses the prefix.
[[nodiscard]] std::vector<CompletionCost> measure_completer_file(const CompleterFile& file, std::string_view prefix,
                                                                 std::size_t repeats);
/// The `--eval <file>` timing line (M5.91): to_json of the hosted default's workloads on `prefix`
/// followed by the candidate's, or {"completions":[]} when the file does not load or refuses the
/// prefix. Never throws (M5.91 review): any failure, allocation included, yields the empty report, or
/// an empty string when even that cannot be built, so optional timing can never change the score's
/// exit code.
[[nodiscard]] std::string candidate_timing_json(std::span<const std::uint8_t> file, std::string_view prefix,
                                                std::size_t repeats) noexcept;
/// One JSON object: {"completions":[{workload, weights, engine, k, steps, naive_steps, ns, memory_bytes, saves}...]}.
[[nodiscard]] std::string to_json(const std::vector<CompletionCost>& costs);

/// The machine a bench line was measured on (M5.114): the CPUID brand string with its padding trimmed, or
/// "unknown" where the CPU has none.
[[nodiscard]] std::string cpu_brand();
/// `json` (one JSON object, as every aios-nn-bench line is) with a last "cpu" member naming `cpu`,
/// escaped so any brand string stays one valid line. Throws std::invalid_argument unless `json` is an
/// object ({...}).
[[nodiscard]] std::string with_cpu(std::string_view json, std::string_view cpu);
/// with_cpu for an optional line (M5.114 review): never throws, and returns an empty string when the
/// line cannot be decorated, so a caller prints the undecorated line and keeps its exit code.
[[nodiscard]] std::string try_with_cpu(std::string_view json, std::string_view cpu) noexcept;

}  // namespace aios::nn
