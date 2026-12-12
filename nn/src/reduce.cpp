#include "aios/nn/reduce.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace aios::nn::ref {
namespace {

using Lanes = std::array<float, kReduceLanes>;

float fold(Lanes& lane) noexcept {
    for (std::size_t h = kReduceLanes / 2; h >= 1; h /= 2) {
        for (std::size_t l = 0; l < h; ++l) {
            lane[l] = lane[l] + lane[l + h];
        }
    }
    return lane[0];
}

/// Shared skeleton: term(i) yields the i-th rounded term; blocks, lanes and the fold follow the spec.
template <typename Term>
float canonical(std::size_t n, Term term) noexcept {
    float total = 0.0F;
    for (std::size_t begin = 0; begin < n; begin += kReduceBlock) {
        const std::size_t end = std::min(n, begin + kReduceBlock);
        Lanes lane{};
        for (std::size_t i = begin; i < end; ++i) {
            const float t = term(i);
            float& acc = lane[(i - begin) % kReduceLanes];
            acc = acc + t;
        }
        total = total + fold(lane);
    }
    return canonical_nan(total);
}

}  // namespace

float sum(std::span<const float> x) noexcept {
    return canonical(x.size(), [x](std::size_t i) { return x[i]; });
}

float sum_strided(const float* x, std::size_t stride, std::size_t n) noexcept {
    return canonical(n, [=](std::size_t i) { return x[i * stride]; });
}

float dot(std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("aios::nn::ref::dot: length mismatch");
    }
    return dot_strided(a.data(), 1, b.data(), 1, a.size());
}

float dot_strided(const float* a, std::size_t stride_a, const float* b, std::size_t stride_b, std::size_t n) noexcept {
    return canonical(n, [=](std::size_t i) {
        const float p = a[i * stride_a] * b[i * stride_b];
        return p;
    });
}

}  // namespace aios::nn::ref
