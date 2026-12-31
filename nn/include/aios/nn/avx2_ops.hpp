#pragma once

#include <cstdint>
#include <expected>
#include <span>

#include "aios/nn/q4.hpp"
#include "aios/nn/q8.hpp"
#include "aios/nn/tensor.hpp"

/// AVX2 backend (roadmap M5.10). Implements the canonical reduction order of reduce.hpp with two 8-wide
/// registers per 16 lanes, so every result is bit-identical to the scalar reference. Uses only separate
/// vmulps and vaddps (never FMA). Callers must check available() first; on other CPUs the functions
/// fall back to the reference.
namespace aios::nn::avx2 {

/// True when this build has the AVX2 kernels, the CPU supports them and no ForceReference is alive.
[[nodiscard]] bool available() noexcept;

/// While any ForceReference exists, available() is false and every avx2:: op runs the reference (for
/// benchmarks and cross-checks; the bits are the same either way). Nestable and thread-safe.
class ForceReference {
public:
    ForceReference() noexcept;
    ~ForceReference();
    ForceReference(const ForceReference&) = delete;
    ForceReference& operator=(const ForceReference&) = delete;
    ForceReference(ForceReference&&) = delete;
    ForceReference& operator=(ForceReference&&) = delete;
};

/// How many successful avx2::matmul calls in this process ran the AVX2 row kernel at least once (M5.101),
/// or avx2::sparse_matmul calls that ran its row kernel (M5.126), so a replay test can show the
/// accelerated path actually executed. Calls that fall back to the reference, fail, have an empty
/// product (or no nonzero term) or fewer than 8 output columns do not count. Always 0
/// without AVX2 kernels.
[[nodiscard]] std::uint64_t matmul_kernel_calls() noexcept;

[[nodiscard]] float sum(std::span<const float> x) noexcept;
/// Throws std::invalid_argument when the lengths differ, like ref::dot.
[[nodiscard]] float dot(std::span<const float> a, std::span<const float> b);
[[nodiscard]] std::expected<Tensor, TensorError> matmul(const Tensor& a, const Tensor& b);
/// ref::sparse_matmul with each kept row added into the 16 lanes of all output columns eight columns at a
/// time (roadmap M5.126): every lane of every column sees the same additions in the same order, so the
/// bits are ref::sparse_matmul's, and matmul's when b is finite. Same errors.
[[nodiscard]] std::expected<Tensor, TensorError> sparse_matmul(const Tensor& a, const Tensor& b);

/// ref::rms_norm_rows with the AVX2 dot and an 8-wide scale; same bits, same std::invalid_argument rules.
[[nodiscard]] Tensor rms_norm_rows(const Tensor& x, const Tensor& gain, float eps);
/// ref::causal_attention with AVX2 score dots and an 8-columns-at-a-time weighted sum of v over the
/// visible prefix and the AVX2 softmax; same bits, same std::invalid_argument rules.
[[nodiscard]] Tensor causal_attention(const Tensor& q, const Tensor& k, const Tensor& v);

/// out[i] = math::exp(x[i]), eight at a time, replicating math::exp operation for operation (same bits,
/// NaN payloads included). Throws std::invalid_argument when the lengths differ.
void exp(std::span<const float> x, std::span<float> out);
/// nn::q8_matmul with each weight row dequantised eight lanes at a time and the AVX2 canonical dot; same
/// bits and the same errors.
[[nodiscard]] std::expected<Tensor, TensorError> q8_matmul(const Tensor& x, const Q8Matrix& w_t);
/// nn::q4_matmul likewise (roadmap M5.30c): nibbles widened eight lanes at a time; same bits, same errors.
[[nodiscard]] std::expected<Tensor, TensorError> q4_matmul(const Tensor& x, const Q4Matrix& w_t);
/// ref::softmax_rows with the 8-wide exp and the AVX2 canonical sum; same bits, same rules.
[[nodiscard]] Tensor softmax_rows(const Tensor& x);

}  // namespace aios::nn::avx2
