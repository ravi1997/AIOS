#include "aios/nn/reduce.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <thread>
#include <vector>

#include <doctest/doctest.h>

using namespace aios::nn;

namespace {

/// Deterministic data with a wide dynamic range, so any change of summation order changes the bits.
std::vector<float> adversarial(std::size_t n, std::uint64_t seed) {
    std::vector<float> v(n);
    std::uint64_t s = seed;
    for (float& x : v) {
        s = (s * 6364136223846793005ULL) + 1442695040888963407ULL;
        const auto mant = static_cast<float>((s >> 40U) & 0xFFFFU) / 65536.0F;
        const auto exp = static_cast<int>((s >> 33U) % 40U) - 20;
        const float sign = ((s >> 63U) != 0U) ? -1.0F : 1.0F;
        x = sign * (1.0F + mant) * std::bit_cast<float>(static_cast<std::uint32_t>(127 + exp) << 23U);
    }
    return v;
}

std::uint32_t bits(float f) {
    return std::bit_cast<std::uint32_t>(f);
}

/// How a SIMD backend of `width` lanes with `threads` workers would implement the canonical order:
/// kReduceLanes / width registers per block, a register-wise then in-register halving tree, and
/// per-block partials combined in block order after all workers finish.
float simulated_sum(std::span<const float> x, std::size_t width, std::size_t threads) {
    const std::size_t blocks = (x.size() + kReduceBlock - 1) / kReduceBlock;
    std::vector<float> partial(blocks, 0.0F);
    auto worker = [&](std::size_t t) {
        for (std::size_t b = t; b < blocks; b += threads) {
            std::array<float, kReduceLanes> reg{};  // kReduceLanes/width registers of `width` lanes
            const std::size_t begin = b * kReduceBlock;
            const std::size_t end = std::min(x.size(), begin + kReduceBlock);
            for (std::size_t i = begin; i < end; i += width) {
                for (std::size_t w = 0; w < width && i + w < end; ++w) {
                    const std::size_t lane = (i - begin + w) % kReduceLanes;
                    reg.at(lane) = reg.at(lane) + x[i + w];
                }
            }
            for (std::size_t h = kReduceLanes / 2; h >= 1; h /= 2) {
                for (std::size_t l = 0; l < h; ++l) reg.at(l) = reg.at(l) + reg.at(l + h);
            }
            partial[b] = reg[0];
        }
    };
    {
        std::vector<std::jthread> pool;
        for (std::size_t t = 0; t < threads; ++t) pool.emplace_back(worker, t);
    }
    float acc = 0.0F;
    for (const float p : partial) acc = acc + p;
    return acc;
}

}  // namespace

TEST_CASE("canonical sum of small inputs") {
    CHECK(bits(ref::sum(std::span<const float>{})) == bits(0.0F));
    const std::array<float, 3> a{1e8F, 1.0F, -1e8F};
    CHECK(ref::sum(a) == 1.0F);  // the fold adds lane 2 to lane 0 first: (1e8 + -1e8) + 1
    const std::array<float, 2> negzero{-0.0F, -0.0F};
    CHECK(bits(ref::sum(negzero)) == bits(0.0F));  // lanes start at +0
}

TEST_CASE("element i of a block lands in lane i mod kReduceLanes") {
    // Lane 0 gets 1e8 then -1e8 (index 16); lane 1 gets 1. Sequential order would give 0, lanes give 1.
    std::vector<float> v(kReduceLanes + 1, 0.0F);
    v[0] = 1e8F;
    v[1] = 1.0F;
    v[kReduceLanes] = -1e8F;
    CHECK(ref::sum(v) == 1.0F);
}

TEST_CASE("canonical sum is identical for every SIMD width and thread count") {
    for (const std::size_t n :
         {0UZ, 1UZ, 15UZ, 17UZ, 1000UZ, kReduceBlock, kReduceBlock + 3, (5 * kReduceBlock) + 77}) {
        const auto v = adversarial(n, 42 + n);
        const std::uint32_t expected = bits(ref::sum(v));
        for (const std::size_t width : {1UZ, 2UZ, 4UZ, 8UZ, 16UZ}) {
            for (const std::size_t threads : {1UZ, 2UZ, 3UZ, 7UZ}) {
                CAPTURE(n);
                CAPTURE(width);
                CAPTURE(threads);
                CHECK(bits(simulated_sum(v, width, threads)) == expected);
            }
        }
    }
}

TEST_CASE("the canonical order differs from naive left-to-right on adversarial data") {
    // Guards against the reference silently degrading to a sequential loop.
    const auto v = adversarial(5000, 7);
    float naive = 0.0F;
    for (const float x : v) naive = naive + x;
    CHECK(bits(naive) != bits(ref::sum(v)));
}

TEST_CASE("dot uses the canonical order on rounded products") {
    const auto a = adversarial(3000, 1);
    const auto b = adversarial(3000, 2);
    std::vector<float> prod(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) prod[i] = a[i] * b[i];
    CHECK(bits(ref::dot(a, b)) == bits(ref::sum(prod)));
}
