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
    std::string model;  ///< "intent_classifier" (per sentence) or "slot_tagger" (per token)
    std::size_t correct{0};
    std::size_t total{0};
    std::size_t floor{0};  ///< the fewest correct answers accepted
    [[nodiscard]] bool passes() const noexcept { return correct >= floor; }
};

/// Trains the default IntentClassifier and uses SlotTagger::default_model(), then scores both.
[[nodiscard]] std::vector<EvalScore> evaluate_default_models();

/// One JSON object: {"eval":[{model, correct, total, floor, passes}...]}.
[[nodiscard]] std::string to_json(const std::vector<EvalScore>& scores);

}  // namespace aios::nn
