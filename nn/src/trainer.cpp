#include "aios/nn/trainer.hpp"

#include <cmath>
#include <stdexcept>

#include "aios/nn/transformer_grad.hpp"

namespace aios::nn {

Trainer::Trainer(TinyTransformer& model, AdamConfig config) : model_(model), config_(config) {
    // Written positively so that a NaN setting fails every comparison and is refused.
    const bool ok = config.lr > 0.0F && config.beta1 >= 0.0F && config.beta1 < 1.0F && config.beta2 >= 0.0F &&
                    config.beta2 < 1.0F && config.eps > 0.0F;
    if (!ok) {
        throw std::invalid_argument("aios::nn::Trainer: bad Adam configuration");
    }
    for (const Tensor* p : model.parameters()) {
        m_.emplace_back(p->shape());
        v_.emplace_back(p->shape());
    }
}

float Trainer::step(std::span<const std::uint32_t> tokens, std::span<const std::uint32_t> targets) {
    const TransformerGrad g = loss_and_gradients(model_, tokens, targets);
    if (!std::isfinite(g.loss)) {
        throw std::domain_error("aios::nn::Trainer: loss is not finite");
    }
    for (const Tensor& d : g.grads) {
        for (const float x : d.data()) {
            if (!std::isfinite(x)) {
                throw std::domain_error("aios::nn::Trainer: gradient is not finite");
            }
        }
    }
    ++t_;
    beta1_t_ = beta1_t_ * config_.beta1;
    beta2_t_ = beta2_t_ * config_.beta2;
    const float c1 = 1.0F - beta1_t_;
    const float c2 = 1.0F - beta2_t_;
    const std::vector<Tensor*> params = model_.mutable_parameters();  // also retires old KV caches
    for (std::size_t i = 0; i < params.size(); ++i) {
        const auto w = params[i]->data();
        const auto gi = g.grads[i].data();
        const auto m = m_[i].data();
        const auto v = v_[i].data();
        for (std::size_t j = 0; j < w.size(); ++j) {
            m[j] = (config_.beta1 * m[j]) + ((1.0F - config_.beta1) * gi[j]);
            v[j] = (config_.beta2 * v[j]) + ((1.0F - config_.beta2) * (gi[j] * gi[j]));
            const float m_hat = m[j] / c1;
            const float v_hat = v[j] / c2;
            w[j] = w[j] - ((config_.lr * m_hat) / (std::sqrt(v_hat) + config_.eps));
        }
    }
    return g.loss;
}

std::vector<float> train_language_model(Trainer& trainer, std::span<const std::uint32_t> stream, std::size_t seq_len,
                                        std::size_t steps) {
    if (seq_len == 0 || stream.size() <= seq_len) {
        throw std::invalid_argument("aios::nn::train_language_model: need 1 <= seq_len < stream size");
    }
    std::vector<float> losses;
    losses.reserve(steps);
    std::vector<std::uint32_t> window(seq_len + 1);
    std::size_t at = 0;
    for (std::size_t s = 0; s < steps; ++s) {
        for (std::size_t i = 0; i <= seq_len; ++i) {
            window[i] = stream[(at + i) % stream.size()];
        }
        at = (at + seq_len) % stream.size();
        const std::span<const std::uint32_t> w(window);
        losses.push_back(trainer.step(w.first(seq_len), w.subspan(1)));
    }
    return losses;
}

}  // namespace aios::nn
