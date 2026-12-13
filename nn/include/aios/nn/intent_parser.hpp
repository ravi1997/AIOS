#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>

#include "aios/core/budget.hpp"
#include "aios/core/judge.hpp"
#include "aios/nn/intent_classifier.hpp"
#include "aios/nn/slot_tagger.hpp"

/// Intent parsing (roadmap M5.31b1): the intent classifier and the slot tagger together read the
/// user's raw request and propose what it asks (kind) and about what (slots). This is only a
/// Proposal. A deterministic resolver in planning (M5.31b2) maps slot text to objects and asks the
/// user to confirm; only the confirmation becomes the UserAsserted intent Claim the planner uses.
namespace aios::nn {

struct ParsedIntent {
    IntentKind kind{IntentKind::Find};
    IntentSlots slots;
};

class IntentParser {
public:
    using output_type = ParsedIntent;

    /// Trains both models on their built-in datasets. Same bits on every machine.
    [[nodiscard]] static IntentParser train_default();

    [[nodiscard]] ParsedIntent parse(std::string_view text) const;

    /// Reads the first UserAsserted Claim with predicate "intent" (the raw request text) and proposes
    /// its kind and slots. Confidence is the classifier's; the justification is that Claim.
    [[nodiscard]] std::expected<core::Proposal<ParsedIntent>, core::JudgeError> judge(const core::ContextView& view,
                                                                                      core::Budget budget) const;

    /// Both models' hashes mixed: identifies the pair. Also used as the JudgeId.
    [[nodiscard]] std::uint64_t model_hash() const noexcept;

    /// Longest request tagged, in slot tokens. Longer requests are refused as OverBudget, so kCost
    /// stays an upper bound (the classifier's own kMaxTextBytes limit applies too).
    static constexpr std::size_t kMaxSlotTokens = 64;
    /// The classifier's cost plus the tagger's: kMaxSlotTokens feature rows and activations, rounded up.
    /// cpu_ns is about 4x the worst case measured by `aios-nn-bench --judges` (~180 us on a desktop
    /// x86-64 Release build); CI fails if a measured judgment exceeds it.
    static constexpr core::Budget kCost{.cpu_ns = 800'000, .memory_bytes = 192 * 1024, .tokens = 0};

private:
    IntentParser(IntentClassifier classifier, SlotTagger tagger)
        : classifier_(std::move(classifier)), tagger_(std::move(tagger)) {}

    IntentClassifier classifier_;
    SlotTagger tagger_;
};

}  // namespace aios::nn
