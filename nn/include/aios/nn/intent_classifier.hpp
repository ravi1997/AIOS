#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string_view>
#include <vector>

#include "aios/core/judge.hpp"
#include "aios/nn/mlp.hpp"

namespace aios::nn {

/// What the user is asking the system to do, at the coarse grain the v0.1 planner needs.
// TODO(roadmap M4.5): align these kinds with the L0 planner's goal templates.
enum class IntentKind : std::uint8_t { Find, Organize, Status, Explain, Cancel };
inline constexpr std::size_t kIntentKinds = 5;

/// Width of the hashed bag-of-features vector.
inline constexpr std::size_t kIntentFeatures = 128;

/// Hashed features of an utterance: lowercase ASCII words and the character trigrams of " word ",
/// each FNV-1a hashed into kIntentFeatures buckets; a bucket is 1 when any feature lands in it, else 0.
[[nodiscard]] std::vector<float> text_features(std::string_view text);

/// Small native intent classifier (roadmap M5.5): hashed text features into an Mlp, trained
/// deterministically on the in-repo dataset. As a Judge it only proposes; it holds no authority.
class IntentClassifier {
public:
    using output_type = IntentKind;

    struct Prediction {
        IntentKind kind;
        float confidence;  ///< softmax probability of kind
    };

    /// Trains on the built-in dataset from a fixed seed. Same bits on every machine.
    [[nodiscard]] static IntentClassifier train_default();

    [[nodiscard]] Prediction classify(std::string_view text) const;

    /// Reads the first UserAsserted Claim with predicate "intent" and proposes its IntentKind.
    [[nodiscard]] std::expected<core::Proposal<IntentKind>, core::JudgeError> judge(const core::ContextView& view,
                                                                                    core::Budget budget) const;

    /// Identifies the model (weights and architecture). Also used as the JudgeId.
    [[nodiscard]] std::uint64_t model_hash() const noexcept { return net_.param_hash(); }
    /// The first-layer multiply-adds classify(text) does (M5.129): its nonzero features times the
    /// first layer's width, as fs::matvec_rows counts them for the freestanding step.
    [[nodiscard]] std::uint64_t first_layer_macs(std::string_view text) const;
    [[nodiscard]] float training_accuracy() const noexcept { return training_accuracy_; }
    /// The trained network, read-only (exported as a freestanding blob by aios-nn-export-intent).
    [[nodiscard]] const Mlp& net() const noexcept { return net_; }

    /// Longest intent text judged. Longer claims are refused as OverBudget, so kCost stays an upper bound.
    static constexpr std::size_t kMaxTextBytes = 4096;

    /// Conservative cost charged per judgment, for inputs up to kMaxTextBytes: the feature vector, a
    /// word buffer and padded copy (each at most kMaxTextBytes), and the MLP activations, rounded up.
    /// cpu_ns is about 4x the kMaxTextBytes judgment measured by `aios-nn-bench --judges` (M5.27:
    /// ~24 us on a desktop x86-64 Release build); CI fails if a measured judgment exceeds it.
    static constexpr core::Budget kCost{.cpu_ns = 100'000, .memory_bytes = 64 * 1024, .tokens = 0};

private:
    explicit IntentClassifier(Mlp net) : net_(std::move(net)), sparse_ok_(net_.first_layer_finite()) {}

    /// Logits of hashed features: forward_sparse when the first layer is finite, checked once here (M5.125).
    [[nodiscard]] Tensor run_net(const Tensor& x) const {
        return sparse_ok_ ? net_.forward_sparse(x) : net_.forward(x);
    }

    Mlp net_;
    bool sparse_ok_;
    float training_accuracy_{0.0F};
};

}  // namespace aios::nn
