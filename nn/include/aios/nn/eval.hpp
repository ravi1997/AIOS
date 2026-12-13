#pragma once

#include <cstddef>
#include <string>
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

/// One JSON object: {"eval":[{model, correct, total, floor, passes}...]}.
[[nodiscard]] std::string to_json(const std::vector<EvalScore>& scores);

}  // namespace aios::nn
