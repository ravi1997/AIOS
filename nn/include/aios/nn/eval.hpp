#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

/// Held-out evaluation of the native judges (roadmap M5.39). Each default model is scored on sentences
/// that are never in its training set, and each score has a pinned floor: a training change that loses
/// held-out accuracy fails `aios-nn-bench --eval` (run in CI) instead of slipping through. Training is
/// deterministic, so the scores are exact; raise a floor when a change improves its score.
namespace aios::nn {

struct EvalScore {
    std::string
        model;  ///< "intent_classifier" (per sentence), "slot_tagger" (per token) or "command_completer" (per line)
    std::size_t correct{0};
    std::size_t total{0};
    std::size_t floor{0};  ///< the fewest correct answers accepted
    [[nodiscard]] bool passes() const noexcept { return correct >= floor; }
};

/// Trains the default IntentClassifier and CommandCompleter and uses SlotTagger::default_model(), then
/// scores all three. The completer is scored on whole unseen shell lines: it passes a line when it ends it.
[[nodiscard]] std::vector<EvalScore> evaluate_default_models();

/// Scores any completer on the 21 held-out shell lines with the default floor (M5.47a). `complete`
/// returns the rest of a line, or nullopt for a refusal, which counts as a miss. A line passes when
/// its completion is empty (the completer ends it at once). Deterministic for a deterministic model.
[[nodiscard]] EvalScore evaluate_completer(const std::function<std::optional<std::string>(std::string_view)>& complete);

/// FNV-1a 64 over the held-out lines and the floor, so an activation can record which set it passed.
[[nodiscard]] std::uint64_t completer_eval_set_hash() noexcept;

/// One JSON object: {"eval":[{model, correct, total, floor, passes}...]}.
[[nodiscard]] std::string to_json(const std::vector<EvalScore>& scores);

}  // namespace aios::nn
