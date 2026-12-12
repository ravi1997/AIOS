#include "aios/nn/transformer_grad.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/model_file.hpp"
#include "aios/nn/tensor.hpp"
#include "aios/nn/transformer.hpp"

using aios::nn::TinyTransformer;
using aios::nn::TransformerConfig;

namespace {

constexpr TransformerConfig kConfig{.vocab = 7, .d_model = 4, .n_heads = 2, .d_ff = 8, .n_layers = 2, .max_seq = 6};
constexpr std::array<std::uint32_t, 5> kTokens{1, 4, 4, 0, 6};  // token 4 repeats: its gradient accumulates
constexpr std::array<std::uint32_t, 5> kTargets{4, 4, 0, 6, 2};

/// A copy of `model` with one weight changed, through the native file format (the only public way to
/// write weights): parameter `which`, element `at`, set to `value`.
TinyTransformer with_weight(const TinyTransformer& model, std::size_t which, std::size_t at, float value) {
    std::vector<std::uint8_t> bytes = aios::nn::save_model(model);
    // Header: 8 magic + 4 version + 4 kind + 6 x 8 config + 4 count, then per tensor rank, dims, data.
    std::size_t off = 8 + 4 + 4 + 48 + 4;
    const std::vector<const aios::nn::Tensor*> params = model.parameters();
    for (std::size_t i = 0; i < which; ++i) {
        off += 4 + (8 * params[i]->shape().rank()) + (4 * params[i]->numel());
    }
    off += 4 + (8 * params[which]->shape().rank()) + (4 * at);
    const auto bits = std::bit_cast<std::uint32_t>(value);
    for (std::size_t b = 0; b < 4; ++b) {
        bytes[off + b] = static_cast<std::uint8_t>(bits >> (8U * b));
    }
    const std::size_t body = bytes.size() - 8;
    const std::uint64_t h = aios::nn::fnv1a64(std::span(bytes).first(body));
    for (std::size_t b = 0; b < 8; ++b) {
        bytes[body + b] = static_cast<std::uint8_t>(h >> (8U * b));
    }
    return aios::nn::load_model(bytes).value();
}

}  // namespace

TEST_CASE("the training forward pass reproduces forward() and cross_entropy exactly") {
    const TinyTransformer model(kConfig, 3);
    const auto g = aios::nn::loss_and_gradients(model, kTokens, kTargets);
    CHECK(std::bit_cast<std::uint32_t>(g.loss) ==
          std::bit_cast<std::uint32_t>(aios::nn::cross_entropy(model.forward(kTokens), kTargets)));
    REQUIRE(g.grads.size() == model.parameters().size());
    for (std::size_t i = 0; i < g.grads.size(); ++i) {
        CHECK(g.grads[i].shape() == model.parameters()[i]->shape());
    }
}

TEST_CASE("every parameter's gradient matches finite differences of the loss") {
    const TinyTransformer model(kConfig, 3);
    const auto g = aios::nn::loss_and_gradients(model, kTokens, kTargets);
    const std::vector<const aios::nn::Tensor*> params = model.parameters();
    constexpr float kH = 1e-2F;
    std::size_t checked = 0;
    for (std::size_t which = 0; which < params.size(); ++which) {
        for (std::size_t at = 0; at < params[which]->numel(); ++at) {
            const float w = params[which]->data()[at];
            const auto up = static_cast<double>(
                aios::nn::cross_entropy(with_weight(model, which, at, w + kH).forward(kTokens), kTargets));
            const auto down = static_cast<double>(
                aios::nn::cross_entropy(with_weight(model, which, at, w - kH).forward(kTokens), kTargets));
            const double numeric = (up - down) / (2.0 * static_cast<double>(kH));
            const auto analytic = static_cast<double>(g.grads[which].data()[at]);
            INFO("parameter " << which << " element " << at);
            CHECK(std::abs(analytic - numeric) <= 1e-3 + (1e-2 * std::abs(analytic)));
            ++checked;
        }
    }
    CHECK(checked == (7 * 4) + (6 * 4) + (2 * (4 + (4 * 16) + 4 + 32 + 32)) + 4 + 28);
    // Token 3 and 5 never appear: their embedding rows get no gradient; position 5 is unused too.
    for (std::size_t col = 0; col < kConfig.d_model; ++col) {
        CHECK(g.grads[0].at(3, col) == 0.0F);
        CHECK(g.grads[1].at(5, col) == 0.0F);
    }
}

TEST_CASE("gradients are deterministic and inputs are validated") {
    const TinyTransformer model(kConfig, 8);
    const auto a = aios::nn::loss_and_gradients(model, kTokens, kTargets);
    const auto b = aios::nn::loss_and_gradients(model, kTokens, kTargets);
    for (std::size_t i = 0; i < a.grads.size(); ++i) {
        CHECK(aios::nn::bit_equal(a.grads[i], b.grads[i]));
    }
    const std::array<std::uint32_t, 4> short_targets{1, 2, 3, 4};
    CHECK_THROWS_AS((void)aios::nn::loss_and_gradients(model, kTokens, short_targets), std::invalid_argument);
    const std::array<std::uint32_t, 5> bad_target{1, 2, 3, 4, 7};
    CHECK_THROWS_AS((void)aios::nn::loss_and_gradients(model, kTokens, bad_target), std::invalid_argument);
    const std::array<std::uint32_t, 7> too_long{0, 0, 0, 0, 0, 0, 0};
    CHECK_THROWS_AS((void)aios::nn::loss_and_gradients(model, too_long, too_long), std::invalid_argument);
    CHECK_THROWS_AS((void)aios::nn::cross_entropy(model.forward(kTokens), short_targets), std::invalid_argument);
}
