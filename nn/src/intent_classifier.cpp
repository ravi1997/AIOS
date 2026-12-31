#include "aios/nn/intent_classifier.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <utility>

#include "aios/nn/math.hpp"
#include "aios/nn/tensor.hpp"

namespace aios::nn {
namespace {

struct Example {
    std::string_view text;
    IntentKind kind;
};

using enum IntentKind;

// The v0.1 training set. Held-out phrasings live in the tests, never here.
constexpr std::array kDataset{
    Example{"find my notes about the kernel", Find},
    Example{"search for the budget spreadsheet", Find},
    Example{"where is the photo from the trip", Find},
    Example{"locate the contract pdf", Find},
    Example{"show me files about taxes", Find},
    Example{"which document mentions the deadline", Find},
    Example{"get me the report I wrote yesterday", Find},
    Example{"find emails from my manager", Find},
    Example{"look for the presentation", Find},
    Example{"search my documents for invoices", Find},
    Example{"organize my photos by date", Organize},
    Example{"sort the downloads into folders", Organize},
    Example{"tidy up my desktop", Organize},
    Example{"move all invoices into the finance folder", Organize},
    Example{"archive old projects", Organize},
    Example{"group the music by artist", Organize},
    Example{"rename the pictures with their dates", Organize},
    Example{"clean up duplicate files", Organize},
    Example{"put the screenshots in one folder", Organize},
    Example{"reorganise my documents folder", Organize},
    Example{"move the budget into the notes folder", Organize},
    Example{"put the receipts in the budget folder", Organize},
    Example{"move object#3 into object#4", Organize},
    Example{"organize the old drafts", Organize},
    Example{"what is the system status", Status},
    Example{"how much disk space is left", Status},
    Example{"is anything running right now", Status},
    Example{"show cpu usage", Status},
    Example{"how is the machine doing", Status},
    Example{"list running goals", Status},
    Example{"what are you working on", Status},
    Example{"report memory and battery", Status},
    Example{"how full is the disk", Status},
    Example{"give me a health check", Status},
    Example{"why did you do that", Explain},
    Example{"explain your plan", Explain},
    Example{"why was that file archived", Explain},
    Example{"what led to this decision", Explain},
    Example{"justify the last action", Explain},
    Example{"tell me why you chose this", Explain},
    Example{"how did you decide to delete it", Explain},
    Example{"explain why the request was denied", Explain},
    Example{"what evidence did you use", Explain},
    Example{"why did you move the photos", Explain},
    Example{"cancel that", Cancel},
    Example{"stop the current goal", Cancel},
    Example{"never mind", Cancel},
    Example{"abort", Cancel},
    Example{"undo and stop", Cancel},
    Example{"cancel the reorganisation", Cancel},
    Example{"stop what you are doing", Cancel},
    Example{"halt the task", Cancel},
    Example{"forget it, do not continue", Cancel},
    Example{"cancel the running job", Cancel},
};

constexpr std::uint64_t kSeed = 0x5eed'0005'0005ULL;
constexpr int kSteps = 300;
constexpr float kLearningRate = 0.5F;
constexpr std::array<std::size_t, 3> kSizes{kIntentFeatures, 16, kIntentKinds};

std::size_t bucket(std::string_view s) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const char c : s) {
        h ^= static_cast<unsigned char>(c);
        h *= 0x100000001b3ULL;
    }
    return h % kIntentFeatures;
}

char lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}
bool is_word(char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '\'';
}

Tensor features_of(std::span<const std::string_view> texts) {
    Tensor x(Shape{texts.size(), kIntentFeatures});
    for (std::size_t r = 0; r < texts.size(); ++r) {
        const auto f = text_features(texts[r]);
        for (std::size_t c = 0; c < kIntentFeatures; ++c) {
            x.at(r, c) = f[c];
        }
    }
    return x;
}

std::size_t argmax(std::span<const float> v) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) {
            best = i;
        }
    }
    return best;
}

}  // namespace

std::vector<float> text_features(std::string_view text) {
    std::vector<float> f(kIntentFeatures, 0.0F);
    std::string word;
    auto flush = [&] {
        if (word.empty()) {
            return;
        }
        f[bucket("w:" + word)] = 1.0F;
        const std::string padded = " " + word + " ";
        for (std::size_t i = 0; i + 3 <= padded.size(); ++i) {
            f[bucket(std::string_view(padded).substr(i, 3))] = 1.0F;
        }
        word.clear();
    };
    for (const char raw : text) {
        const char c = lower(raw);
        if (is_word(c)) {
            word.push_back(c);
        } else {
            flush();
        }
    }
    flush();
    return f;
}

IntentClassifier IntentClassifier::train_default() {
    std::array<std::string_view, kDataset.size()> texts{};
    std::array<std::size_t, kDataset.size()> labels{};
    for (std::size_t i = 0; i < kDataset.size(); ++i) {
        texts.at(i) = kDataset.at(i).text;
        labels.at(i) = static_cast<std::size_t>(kDataset.at(i).kind);
    }
    const Tensor x = features_of(texts);
    Mlp net(kSizes, Activation::Tanh, kSeed);
    for (int step = 0; step < kSteps; ++step) {
        (void)net.train_step_sparse(x, labels, kLearningRate);
    }

    IntentClassifier c(std::move(net));
    const Tensor logits = c.net_.forward(x);
    std::size_t correct = 0;
    for (std::size_t r = 0; r < labels.size(); ++r) {
        const auto row = logits.data().subspan(r * kIntentKinds, kIntentKinds);
        if (argmax(row) == labels.at(r)) {
            ++correct;
        }
    }
    c.training_accuracy_ = static_cast<float>(correct) / static_cast<float>(labels.size());
    return c;
}

IntentClassifier::Prediction IntentClassifier::classify(std::string_view text) const {
    const std::array<std::string_view, 1> one{text};
    const Tensor logits = run_net(features_of(one));
    const auto row = logits.data();
    const std::size_t best = argmax(row);
    // Softmax probability of the winner, shifted by the max logit: 1 / sum_j exp(z_j - z_best).
    float s = 0.0F;
    for (const float z : row) {
        s = s + math::exp(z - row[best]);
    }
    return {.kind = static_cast<IntentKind>(best), .confidence = 1.0F / s};
}

std::expected<core::Proposal<IntentKind>, core::JudgeError> IntentClassifier::judge(const core::ContextView& view,
                                                                                    core::Budget budget) const {
    if (!budget.covers(kCost)) {
        return std::unexpected(
            core::JudgeError{.code = core::JudgeErrorCode::OverBudget, .detail = "intent classifier"});
    }
    for (const core::Claim& claim : view.claims()) {
        if (claim.predicate != "intent" || claim.status != core::EpistemicStatus::UserAsserted) {
            continue;
        }
        if (claim.object.size() > kMaxTextBytes) {
            return std::unexpected(
                core::JudgeError{.code = core::JudgeErrorCode::OverBudget, .detail = "intent text too long"});
        }
        const Prediction p = classify(claim.object);
        return core::Proposal<IntentKind>{.value = p.kind,
                                          .confidence = p.confidence,
                                          .justification = {claim.id},
                                          .label = claim.label,
                                          .cost = kCost,
                                          .judge = core::JudgeId{model_hash()}};
    }
    return std::unexpected(core::JudgeError{.code = core::JudgeErrorCode::NoAnswer, .detail = "no intent claim"});
}

std::uint64_t IntentClassifier::first_layer_macs(std::string_view text) const {
    const std::array<std::string_view, 1> one{text};
    const Tensor x = features_of(one);
    return static_cast<std::uint64_t>(std::ranges::count_if(x.data(), [](float v) { return v != 0.0F; })) *
           net_.layers()[0].w.shape()[1];
}

}  // namespace aios::nn
