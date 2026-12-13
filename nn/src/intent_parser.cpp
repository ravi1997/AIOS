#include "aios/nn/intent_parser.hpp"

#include <utility>

namespace aios::nn {

IntentParser IntentParser::train_default() {
    return {IntentClassifier::train_default(), SlotTagger::train_default()};
}

ParsedIntent IntentParser::parse(std::string_view text) const {
    return ParsedIntent{.kind = classifier_.classify(text).kind, .slots = tagger_.extract(text)};
}

std::uint64_t IntentParser::model_hash() const noexcept {
    // FNV-1a over the two hashes' bytes, classifier first.
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const std::uint64_t part : {classifier_.model_hash(), tagger_.model_hash()}) {
        for (int shift = 0; shift < 64; shift += 8) {
            h ^= (part >> shift) & 0xffU;
            h *= 0x100000001b3ULL;
        }
    }
    return h;
}

std::expected<core::Proposal<ParsedIntent>, core::JudgeError> IntentParser::judge(const core::ContextView& view,
                                                                                  core::Budget budget) const {
    if (!budget.covers(kCost)) {
        return std::unexpected(core::JudgeError{.code = core::JudgeErrorCode::OverBudget, .detail = "intent parser"});
    }
    for (const core::Claim& claim : view.claims()) {
        if (claim.predicate != "intent" || claim.status != core::EpistemicStatus::UserAsserted) {
            continue;
        }
        if (claim.object.size() > IntentClassifier::kMaxTextBytes ||
            slot_tokens(claim.object).size() > kMaxSlotTokens) {
            return std::unexpected(
                core::JudgeError{.code = core::JudgeErrorCode::OverBudget, .detail = "intent text too long"});
        }
        const auto kind = classifier_.classify(claim.object);
        return core::Proposal<ParsedIntent>{
            .value = ParsedIntent{.kind = kind.kind, .slots = tagger_.extract(claim.object)},
            .confidence = kind.confidence,
            .justification = {claim.id},
            .label = claim.label,
            .cost = kCost,
            .judge = core::JudgeId{model_hash()}};
    }
    return std::unexpected(core::JudgeError{.code = core::JudgeErrorCode::NoAnswer, .detail = "no intent claim"});
}

}  // namespace aios::nn
