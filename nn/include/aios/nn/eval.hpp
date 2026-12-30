#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "aios/nn/command_completer.hpp"

/// Held-out evaluation of the native judges (roadmap M5.39). Each default model is scored on sentences
/// that are never in its training set, and each score has a pinned floor: a training change that loses
/// held-out accuracy fails `aios-nn-bench --eval` (run in CI) instead of slipping through. Training is
/// deterministic, so the scores are exact; raise a floor when a change improves its score.
namespace aios::nn {

/// The held-out floors of the intent classifier (per sentence) and the slot tagger (per token), pinned from
/// the deterministic scores (M5.39): raise them when a training change improves them.
inline constexpr std::size_t kIntentEvalFloor = 32;
inline constexpr std::size_t kSlotEvalFloor = 62;
/// The kernel intent service's slot floor (M5.106, per slot: object, destination and goal of each held-out
/// slot sentence), pinned from its deterministic score.
inline constexpr std::size_t kSlotServiceFloor = 60;

struct EvalScore {
    std::string
        model;  ///< "intent_classifier" (per sentence), "slot_tagger" (per token) or "command_completer" (per line)
    std::size_t correct{0};
    std::size_t total{0};
    std::size_t floor{0};  ///< the fewest correct answers accepted
    /// A scored completer file's weight type, "f32", "q8_0" or "q4_0" (M5.102); empty for the built-in
    /// models, whose JSON then has no "weights" key.
    std::string weights{};
    [[nodiscard]] bool passes() const noexcept { return correct >= floor; }
};

/// Trains the default IntentClassifier and CommandCompleter and uses SlotTagger::default_model(), then
/// scores all three. The completer is scored on whole unseen shell lines: it passes a line when it ends it.
[[nodiscard]] std::vector<EvalScore> evaluate_default_models();

/// Scores any completer on the 21 held-out shell lines with the default floor (M5.47a). `complete`
/// returns the rest of a line, or nullopt for a refusal, which counts as a miss. A line passes when
/// its completion is empty (the completer ends it at once). Deterministic for a deterministic model.
[[nodiscard]] EvalScore evaluate_completer(const std::function<std::optional<std::string>(std::string_view)>& complete);

/// Loads a candidate completer file, native or GGUF (load_completer_file, M5.73), and scores it on the
/// held-out lines through its judge, as `model use completer` does before activating it (M5.77). A file
/// that does not load as a completer is the load error; a score below the floor still returns the score.
[[nodiscard]] std::expected<EvalScore, ModelFileRegistration> evaluate_completer_file(
    std::span<const std::uint8_t> file);

/// FNV-1a 64 over the held-out lines and the floor, so an activation can record which set it passed.
[[nodiscard]] std::uint64_t completer_eval_set_hash() noexcept;

/// The held-out sentences the intent classifier and the slot tagger are scored on, in scoring order
/// (M5.101), so a test can replay them on each backend.
[[nodiscard]] std::vector<std::string_view> intent_eval_inputs();
[[nodiscard]] std::vector<std::string_view> slot_eval_inputs();

/// FNV-1a 64 over the intent classifier's held-out sentences, their kinds and the floor (M5.55).
[[nodiscard]] std::uint64_t intent_eval_set_hash() noexcept;

/// FNV-1a 64 over the slot tagger's held-out sentences, their tag letters and the floor (M5.55).
[[nodiscard]] std::uint64_t slot_eval_set_hash() noexcept;

/// One held-out score with its time (M5.96): the same EvalScore as evaluate_default_models, beside
/// the cost of judging each held-out input (one classify() or tag() call per sentence), each input's
/// time being the fastest of the repeats.
struct IntentEvalCost {
    EvalScore score;
    std::size_t inputs{0};      ///< held-out sentences judged
    std::uint64_t worst_ns{0};  ///< the slowest input
    std::uint64_t total_ns{0};  ///< all inputs together
    /// Each input's time in the order they were judged (M5.112): worst_ns is their maximum and total_ns
    /// their sum.
    std::vector<std::uint64_t> input_ns;
    /// The median input time (the lower middle on an even count, so always a time some input took), or 0
    /// before any input is timed. One slow outlier moves worst_ns but not this.
    [[nodiscard]] std::uint64_t median_ns() const;
    /// What ran it (M5.105): "avx2" or "reference" for the hosted models, "scalar" for the freestanding
    /// intent service, which never uses AVX2.
    std::string backend;
    /// First-layer multiply-adds over all inputs (M5.124): set input features times the layer's width,
    /// as the freestanding steps' fs::matvec_rows does them. Counted, not timed, so it does not move with
    /// the runner's load. 0 (and absent from the JSON) for entries that do not count it.
    std::uint64_t first_layer_macs{0};
    /// The dense hidden-to-output layer's multiply-adds over all inputs (M5.131): hidden width times
    /// outputs, per sentence (intents) or per token (slots). 0 (and absent) where first_layer_macs is.
    std::uint64_t second_layer_macs{0};
};

/// `aios-nn-bench --intent`: the intent classifier, the slot tagger and the freestanding intent service
/// (M5.100, scored on the classifier's held-out sentences by the reply's kind) and that service's slot
/// spans (M5.106, "intent_service_slots", on the slot tagger's held-out sentences), then the hosted
/// SlotTagger::extract on those sentences by the same per-slot rule (M5.108, "slot_spans"), in that order, scored on
/// their held-out sentences and timed per sentence. Throws std::invalid_argument when repeats is 0.
[[nodiscard]] std::vector<IntentEvalCost> measure_intent_eval(std::size_t repeats);

/// One JSON object: {"intent":[{model, correct, total, floor, passes, inputs, worst_ns, total_ns, median_ns,
/// backend}...]}. `aios-nn-bench --completer`'s second line (M5.111): the hosted default completer
/// ("command_completer", as --eval scores it) and the kernel completer service ("completer_service",
/// fs::completion::answer over the baked Q8_0 blob, weights "q8_0", backend "scalar"), then the hosted
/// Q8CommandCompleter over the GGUF Q8_0 file that blob was baked from (M5.113, "completer_q8", weights "q8_0"),
/// each scored on the completer's held-out lines against kCompleterFloor and timed per line. Throws
/// std::invalid_argument when repeats is 0.
[[nodiscard]] std::vector<IntentEvalCost> measure_completer_eval(std::size_t repeats);

/// One JSON object: {"<key>":[{model, correct, total, floor, passes, inputs, worst_ns, total_ns, median_ns,
/// backend[, first_layer_macs, second_layer_macs]}...]}; key is "intent" for --intent and "completer_eval" for
/// --completer's second line. first_layer_macs appears only where it is nonzero (M5.124; the hosted classifier and
/// tagger too, M5.129).
[[nodiscard]] std::string to_json(const std::vector<IntentEvalCost>& costs, std::string_view key = "intent");

/// One JSON object: {"eval":[{model, correct, total, floor, passes}...]}.
[[nodiscard]] std::string to_json(const std::vector<EvalScore>& scores);

}  // namespace aios::nn
