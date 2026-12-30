#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "aios/nn/mlp.hpp"

/// Intent slots (roadmap M5.31a): a small native token tagger that finds the arguments of an intent,
/// so the planner gets "which file" or "which goal" and not only the intent kind. Each token is
/// tagged from hashed features of itself and its neighbours plus a few shape flags (slash, dot,
/// digits) by an Mlp trained deterministically on the in-repo dataset. It only proposes: the planner
/// still resolves the text to objects through the ordinary, governed path.
namespace aios::nn {

enum class SlotTag : std::uint8_t { None, Object, Destination, Goal };
inline constexpr std::size_t kSlotTags = 4;
/// Width of a token's feature vector.
inline constexpr std::size_t kSlotFeatures = 201;

/// What an utterance names. Empty strings and nullopt mean "not mentioned".
struct IntentSlots {
    std::string object;                 ///< the thing acted on: a path, file or folder name
    std::string destination;            ///< where it goes (organize/move intents)
    std::optional<std::uint64_t> goal;  ///< a goal id, when the text names one by number
    /// How sure the tagger is of each slot (M5.61): the least of its span's token confidences, 0 when
    /// the slot is absent.
    float object_confidence = 0.0F;
    float destination_confidence = 0.0F;
    float goal_confidence = 0.0F;
};

/// The tokens the tagger sees: maximal runs of non-space bytes, with trailing , . ? ! ; : stripped,
/// so "~/notes/todo.txt," is one token "~/notes/todo.txt".
[[nodiscard]] std::vector<std::string_view> slot_tokens(std::string_view text);

class SlotTagger {
public:
    /// Trains on the built-in dataset from a fixed seed. Same bits on every machine.
    [[nodiscard]] static SlotTagger train_default();
    /// train_default(), trained once per process.
    [[nodiscard]] static const SlotTagger& default_model();

    /// One tag per slot_tokens(text) token.
    [[nodiscard]] std::vector<SlotTag> tag(std::string_view text) const;
    /// One confidence per token (M5.61): the softmax probability of its tag, 1 / sum_j exp(z_j - z_best),
    /// summed in tag order.
    [[nodiscard]] std::vector<float> confidences(std::string_view text) const;
    /// The first span of each slot. A span is adjacent tokens with the same tag, taken from the
    /// original text. A goal span must be one token of decimal digits (optionally after '#') that fits 64 bits.
    [[nodiscard]] IntentSlots extract(std::string_view text) const;

    /// The first-layer multiply-adds tag(text) does (M5.129): the nonzero features of every token
    /// times the first layer's width, as fs::matvec_rows counts them for the freestanding step.
    [[nodiscard]] std::uint64_t first_layer_macs(std::string_view text) const;
    [[nodiscard]] std::uint64_t model_hash() const noexcept { return net_.param_hash(); }
    /// The trained network, for the freestanding exporter (M5.34).
    [[nodiscard]] const Mlp& net() const noexcept { return net_; }
    [[nodiscard]] float training_accuracy() const noexcept { return training_accuracy_; }

private:
    explicit SlotTagger(Mlp net) : net_(std::move(net)), sparse_ok_(net_.first_layer_finite()) {}

    /// Logits of hashed features: forward_sparse when the first layer is finite, checked once here (M5.125).
    [[nodiscard]] Tensor run_net(const Tensor& x) const {
        return sparse_ok_ ? net_.forward_sparse(x) : net_.forward(x);
    }

    Mlp net_;
    bool sparse_ok_;
    float training_accuracy_{0.0F};
};

}  // namespace aios::nn
