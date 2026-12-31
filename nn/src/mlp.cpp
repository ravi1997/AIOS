#include "aios/nn/mlp.hpp"

#include <bit>
#include <cmath>
#include <stdexcept>

#include "aios/nn/avx2_ops.hpp"
#include "aios/nn/math.hpp"
#include "aios/nn/reduce.hpp"
#include "aios/nn/reference_ops.hpp"
#include "aios/nn/rng.hpp"

namespace aios::nn {

/// Pre-activations z and activations a of every layer; acts[0] is the input.
struct Mlp::Trace {
    std::vector<Tensor> pre;
    std::vector<Tensor> acts;
};

namespace {

Tensor unwrap(std::expected<Tensor, TensorError> t, const char* what) {
    if (!t) {
        throw std::invalid_argument(what);
    }
    return *std::move(t);
}

/// x * w + b, b broadcast over rows. The product goes through avx2::matmul, which is bit-identical to
/// ref::matmul and falls back to it without AVX2 (M5.101).
Tensor affine(const Tensor& x, const Dense& layer, bool sparse = false) {
    // A sparse input skips its zero terms, to the same bits, on either backend (M5.125, M5.126).
    Tensor z = unwrap(sparse ? avx2::sparse_matmul(x, layer.w) : avx2::matmul(x, layer.w),
                      "aios::nn::Mlp: input width does not match the layer");
    const std::size_t cols = z.shape()[1];
    if (layer.b.shape().rank() != 1 || layer.b.shape()[0] != cols) {
        throw std::invalid_argument("aios::nn::Mlp: bias must have one entry per output");
    }
    const auto bias = layer.b.data();
    for (std::size_t r = 0; r < z.shape()[0]; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            z.at(r, c) = z.at(r, c) + bias[c];
        }
    }
    return z;
}

Tensor activate(const Tensor& z, Activation act) {
    if (act == Activation::Relu) {
        return ref::relu(z);
    }
    Tensor a(z.shape());
    for (std::size_t i = 0; i < a.numel(); ++i) {
        a.data()[i] = math::tanh(z.data()[i]);
    }
    return a;
}

/// dL/dz from dL/da for the hidden activation.
void activation_backward(Tensor& grad, const Tensor& z, const Tensor& a, Activation act) {
    for (std::size_t i = 0; i < grad.numel(); ++i) {
        float d = 0.0F;
        if (act == Activation::Relu) {
            d = z.data()[i] > 0.0F ? 1.0F : 0.0F;
        } else {
            const float t = a.data()[i];
            d = 1.0F - (t * t);
        }
        grad.data()[i] = grad.data()[i] * d;
    }
}

void sgd(Tensor& param, const Tensor& grad, float lr) {
    for (std::size_t i = 0; i < param.numel(); ++i) {
        const float step = lr * grad.data()[i];
        param.data()[i] = param.data()[i] - step;
    }
}

}  // namespace

Mlp::Mlp(std::span<const std::size_t> sizes, Activation activation, std::uint64_t seed) : activation_(activation) {
    if (sizes.size() < 2) {
        throw std::invalid_argument("aios::nn::Mlp: need input and output sizes");
    }
    SplitMix64 rng(seed);
    for (std::size_t l = 0; l + 1 < sizes.size(); ++l) {
        const std::size_t in = sizes[l];
        const std::size_t out = sizes[l + 1];
        Dense layer{.w = Tensor(Shape{in, out}), .b = Tensor(Shape{out})};
        // sqrt is correctly rounded by IEEE 754, so it is as deterministic as + and *.
        const float limit = std::sqrt(6.0F / static_cast<float>(in + out));
        for (float& w : layer.w.data()) {
            w = ((2.0F * rng.uniform()) - 1.0F) * limit;
        }
        layers_.push_back(std::move(layer));
    }
}

Mlp::Trace Mlp::run(const Tensor& x, bool sparse_input) const {
    if (x.shape().rank() != 2 || x.shape()[1] != layers_.front().w.shape()[0]) {
        throw std::invalid_argument("aios::nn::Mlp: input must be [batch, inputs]");
    }
    Trace t;
    t.acts.push_back(x);
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        t.pre.push_back(affine(t.acts.back(), layers_[l], sparse_input && l == 0));
        const bool hidden = l + 1 < layers_.size();
        t.acts.push_back(hidden ? activate(t.pre.back(), activation_) : t.pre.back());
    }
    return t;
}

Tensor Mlp::forward(const Tensor& x) const {
    return run(x).acts.back();
}

Tensor Mlp::forward_sparse(const Tensor& x) const {
    return run(x, true).acts.back();
}

bool Mlp::first_layer_finite() const noexcept {
    return ref::all_finite(layers_.front().w);
}

float Mlp::loss_and_grad(const Tensor& x, std::span<const std::size_t> labels, std::vector<Dense>* grads,
                         bool sparse_input) const {
    // The sparse first layer is bit-identical only for finite weights (M5.127).
    const Trace t = run(x, sparse_input && first_layer_finite());
    const Tensor& logits = t.acts.back();
    const std::size_t batch = logits.shape()[0];
    const std::size_t classes = logits.shape()[1];
    if (batch == 0) {
        throw std::invalid_argument("aios::nn::Mlp: empty batch");
    }
    if (labels.size() != batch) {
        throw std::invalid_argument("aios::nn::Mlp: one label per row");
    }

    // Softmax cross-entropy per row, shifted by the row max for range safety.
    Tensor dz(logits.shape());
    std::vector<float> row_loss(batch);
    std::vector<float> e(classes);
    const auto inv_batch = 1.0F / static_cast<float>(batch);
    for (std::size_t r = 0; r < batch; ++r) {
        if (labels[r] >= classes) {
            throw std::invalid_argument("aios::nn::Mlp: label out of range");
        }
        float m = logits.at(r, 0);
        for (std::size_t c = 1; c < classes; ++c) {
            m = logits.at(r, c) > m ? logits.at(r, c) : m;
        }
        for (std::size_t c = 0; c < classes; ++c) {
            e[c] = math::exp(logits.at(r, c) - m);
        }
        const float s = ref::sum(e);
        // log s - (z_label - m): the difference is taken first so a large shared offset cancels exactly.
        row_loss[r] = math::log(s) - (logits.at(r, labels[r]) - m);
        for (std::size_t c = 0; c < classes; ++c) {
            const float p = e[c] / s;
            dz.at(r, c) = (p - (c == labels[r] ? 1.0F : 0.0F)) * inv_batch;
        }
    }
    const float mean_loss = ref::sum(row_loss) * inv_batch;
    if (grads == nullptr) {
        return mean_loss;
    }

    // The weight and input gradients go through avx2::matmul too, bit-identical to ref::matmul (M5.103).
    grads->assign(layers_.size(), Dense{.w = Tensor(Shape{}), .b = Tensor(Shape{})});
    for (std::size_t l = layers_.size(); l-- > 0;) {
        const Tensor& a_prev = t.acts[l];
        Dense& g = (*grads)[l];
        const Tensor a_t = unwrap(ref::transpose(a_prev), "transpose");
        // dW of a sparse input skips its zero entries when dz is finite, to the same bits (M5.127). On
        // AVX2 the dense row kernel is already faster here: x^T has one row per feature, and folding
        // 16 lanes per row costs more than the zeros it skips.
        g.w = unwrap(sparse_input && l == 0 && !avx2::available() && ref::all_finite(dz) ? ref::sparse_matmul(a_t, dz)
                                                                                         : avx2::matmul(a_t, dz),
                     "dW");
        g.b = Tensor(Shape{dz.shape()[1]});
        for (std::size_t c = 0; c < dz.shape()[1]; ++c) {
            g.b.data()[c] = ref::sum_strided(&dz.data()[c], dz.shape()[1], dz.shape()[0]);
        }
        if (l == 0) {
            break;
        }
        Tensor da = unwrap(avx2::matmul(dz, unwrap(ref::transpose(layers_[l].w), "transpose")), "dA");
        activation_backward(da, t.pre[l - 1], t.acts[l], activation_);
        dz = std::move(da);
    }
    return mean_loss;
}

float Mlp::loss(const Tensor& x, std::span<const std::size_t> labels) const {
    return loss_and_grad(x, labels, nullptr);
}

std::vector<Dense> Mlp::gradients(const Tensor& x, std::span<const std::size_t> labels) const {
    std::vector<Dense> g;
    (void)loss_and_grad(x, labels, &g);
    return g;
}

float Mlp::train_step(const Tensor& x, std::span<const std::size_t> labels, float lr) {
    return train_step_with(x, labels, lr, false);
}

float Mlp::train_step_sparse(const Tensor& x, std::span<const std::size_t> labels, float lr) {
    return train_step_with(x, labels, lr, true);
}

float Mlp::train_step_with(const Tensor& x, std::span<const std::size_t> labels, float lr, bool sparse_input) {
    std::vector<Dense> g;
    const float l = loss_and_grad(x, labels, &g, sparse_input);
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        sgd(layers_[i].w, g[i].w, lr);
        sgd(layers_[i].b, g[i].b, lr);
    }
    return l;
}

std::uint64_t Mlp::param_hash() const noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    auto mix = [&h](const Tensor& t) {
        for (const float v : t.data()) {
            auto bits = std::bit_cast<std::uint32_t>(v);
            for (int i = 0; i < 4; ++i) {
                h ^= bits & 0xffU;
                h *= 0x100000001b3ULL;
                bits >>= 8U;
            }
        }
    };
    for (const Dense& d : layers_) {
        mix(d.w);
        mix(d.b);
    }
    return h;
}

}  // namespace aios::nn
