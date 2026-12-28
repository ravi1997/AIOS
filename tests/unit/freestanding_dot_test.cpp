// M5.74: the vectorised contiguous dot is the scalar canonical 16-lane dot, bit for bit.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/freestanding/mlp.hpp"
#include "aios/nn/rng.hpp"

namespace fs = aios::nn::fs;

TEST_CASE("fs::dot_strided's 4-wide contiguous path equals the scalar canonical order (M5.74)") {
    aios::nn::SplitMix64 rng(74);
    for (const std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{15}, std::size_t{16},
                                std::size_t{17}, std::size_t{31}, std::size_t{32}, std::size_t{100}, std::size_t{4095},
                                std::size_t{4096}, std::size_t{4097}, std::size_t{8192 + 21}}) {
        CAPTURE(n);
        std::vector<float> a(n);
        std::vector<float> b(n);
        for (std::size_t i = 0; i < n; ++i) {
            // Widely spread magnitudes, so any change of order changes the rounding.
            a[i] = (rng.uniform() - 0.5F) * static_cast<float>(1U << (rng.next() % 20U));
            b[i] = (rng.uniform() - 0.5F) / static_cast<float>(1U << (rng.next() % 12U));
        }
        const float fast = fs::dot_strided(a.data(), 1, b.data(), 1, n);
        const float scalar = fs::dot_strided_scalar(a.data(), 1, b.data(), 1, n);
        CHECK(std::bit_cast<std::uint32_t>(fast) == std::bit_cast<std::uint32_t>(scalar));
    }
}

TEST_CASE("fs::dot_strided's contiguous path keeps the NaN, infinity and signed-zero results (M5.74)") {
    const float inf = __builtin_inff();
    const float nan = __builtin_nanf("0x123");
    struct Case {
        std::vector<float> a;
        std::vector<float> b;
    };
    std::vector<Case> cases;
    std::vector<float> ones(40, 1.0F);
    std::vector<float> with_nan = ones;
    with_nan[19] = nan;  // payload must not leak: canonical NaN
    cases.push_back({with_nan, ones});
    std::vector<float> with_inf = ones;
    with_inf[3] = inf;
    cases.push_back({with_inf, ones});
    std::vector<float> both_inf = with_inf;
    both_inf[35] = -inf;  // inf + -inf: NaN
    cases.push_back({both_inf, ones});
    cases.push_back({std::vector<float>(40, -0.0F), ones});  // -0 sums
    cases.push_back({std::vector<float>(40, 0.0F), std::vector<float>(40, -1.0F)});
    for (const Case& c : cases) {
        const float fast = fs::dot_strided(c.a.data(), 1, c.b.data(), 1, c.a.size());
        const float scalar = fs::dot_strided_scalar(c.a.data(), 1, c.b.data(), 1, c.a.size());
        CHECK(std::bit_cast<std::uint32_t>(fast) == std::bit_cast<std::uint32_t>(scalar));
    }
    CHECK(std::bit_cast<std::uint32_t>(fs::dot_strided(with_nan.data(), 1, ones.data(), 1, 40)) == 0x7fc00000U);
}

TEST_CASE("fs::dot_strided keeps the scalar path for strided operands (M5.74)") {
    std::vector<float> a(64);
    std::vector<float> b(64);
    for (std::size_t i = 0; i < 64; ++i) {
        a[i] = static_cast<float>(i) * 0.37F;
        b[i] = 1.0F / static_cast<float>(i + 1);
    }
    CHECK(std::bit_cast<std::uint32_t>(fs::dot_strided(a.data(), 2, b.data(), 1, 32)) ==
          std::bit_cast<std::uint32_t>(fs::dot_strided_scalar(a.data(), 2, b.data(), 1, 32)));
    CHECK(std::bit_cast<std::uint32_t>(fs::dot_strided(a.data(), 1, b.data(), 3, 21)) ==
          std::bit_cast<std::uint32_t>(fs::dot_strided_scalar(a.data(), 1, b.data(), 3, 21)));
}
