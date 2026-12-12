#pragma once

#include <expected>
#include <span>

#include "aios/nn/tensor.hpp"

/// AVX2 backend (roadmap M5.10). Implements the canonical reduction order of reduce.hpp with two 8-wide
/// registers per 16 lanes, so every result is bit-identical to the scalar reference. Uses only separate
/// vmulps and vaddps (never FMA). Callers must check available() first; on other CPUs the functions
/// fall back to the reference.
namespace aios::nn::avx2 {

/// True when this build has the AVX2 kernels and the CPU supports them.
[[nodiscard]] bool available() noexcept;

[[nodiscard]] float sum(std::span<const float> x) noexcept;
/// Throws std::invalid_argument when the lengths differ, like ref::dot.
[[nodiscard]] float dot(std::span<const float> a, std::span<const float> b);
[[nodiscard]] std::expected<Tensor, TensorError> matmul(const Tensor& a, const Tensor& b);

}  // namespace aios::nn::avx2
