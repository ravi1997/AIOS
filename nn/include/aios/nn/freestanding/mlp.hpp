#pragma once

#include <cstddef>
#include <cstdint>

#include "aios/nn/math.hpp"

/// Freestanding MLP inference (roadmap M5.24a): no heap, no exceptions thrown, no libstdc++ beyond the
/// freestanding headers <cstddef>, <cstdint>, <bit> and <limits> (via math.hpp). The caller owns every
/// buffer. Results are bit-identical to Mlp::forward on the hosted engine: the same canonical reduction
/// order (reduce.hpp) and the same in-house tanh, written out here so nothing hosted is pulled in.
/// Built for the kernel's user programs (-ffreestanding, -nostdlib); a link check in tests/ keeps it so.
namespace aios::nn::fs {

inline constexpr std::size_t kLanes = 16;    // must equal kReduceLanes (checked in the hosted test)
inline constexpr std::size_t kBlock = 4096;  // must equal kReduceBlock

/// One dense layer: w row-major [in, out] (Mlp's layout), b [out].
struct DenseRef {
    const float* w;
    const float* b;
    std::size_t in;
    std::size_t out;
};

enum class Act : std::uint8_t { Relu, Tanh };

/// x, or the canonical quiet NaN 0x7fc00000 when x is any NaN (reduce.hpp's policy).
[[nodiscard]] constexpr float canonical_nan(float x) noexcept {
    return x != x ? __builtin_bit_cast(float, 0x7fc00000U) : x;
}

/// Canonical dot of n terms a[i * sa] * b[i * sb] (ref::dot_strided), one term at a time.
[[nodiscard]] inline float dot_strided_scalar(const float* a, std::size_t sa, const float* b, std::size_t sb,
                                              std::size_t n) noexcept {
    float total = 0.0F;
    for (std::size_t begin = 0; begin < n; begin += kBlock) {
        const std::size_t end = n - begin < kBlock ? n : begin + kBlock;
        float lane[kLanes] = {};  // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        for (std::size_t i = begin; i < end; ++i) {
            const float t = a[i * sa] * b[i * sb];
            lane[(i - begin) % kLanes] = lane[(i - begin) % kLanes] + t;
        }
        for (std::size_t h = kLanes / 2; h >= 1; h /= 2) {
            for (std::size_t l = 0; l < h; ++l) {
                lane[l] = lane[l] + lane[l + h];
            }
        }
        total = total + lane[0];
    }
    return canonical_nan(total);
}

namespace detail {

/// Four float lanes. GCC and Clang compile its + and * to SSE (no AVX needed, so kernel user
/// programs can run it) as separate IEEE operations; -ffp-contract=off keeps them unfused.
using F4 = float __attribute__((vector_size(16)));

[[nodiscard]] inline F4 load4(const float* p) noexcept {
    F4 v;
    __builtin_memcpy(&v, p, sizeof v);
    return v;
}

}  // namespace detail

/// Canonical dot of n terms a[i * sa] * b[i * sb] (ref::dot_strided). Contiguous operands (sa ==
/// sb == 1) run 16 lanes as four F4 accumulators (M5.74): lane l of the scalar order is element l % 4
/// of accumulator l / 4, every term is added to its lane in the same order, and the lanes fold in the
/// same tree (8, 4, 2, 1 apart), so the result equals dot_strided_scalar bit for bit.
[[nodiscard]] inline float dot_strided(const float* a, std::size_t sa, const float* b, std::size_t sb,
                                       std::size_t n) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-constant-array-index)
    if (sa != 1 || sb != 1) {
        return dot_strided_scalar(a, sa, b, sb, n);
    }
    float total = 0.0F;
    for (std::size_t begin = 0; begin < n; begin += kBlock) {
        const std::size_t end = n - begin < kBlock ? n : begin + kBlock;
        detail::F4 acc[4] = {};  // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        std::size_t i = begin;
        for (; i + kLanes <= end; i += kLanes) {
            for (std::size_t q = 0; q < 4; ++q) {
                acc[q] = acc[q] + (detail::load4(a + i + (4 * q)) * detail::load4(b + i + (4 * q)));
            }
        }
        float lane[kLanes];  // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
        for (std::size_t l = 0; l < kLanes; ++l) {
            lane[l] = acc[l / 4][l % 4];
        }
        for (; i < end; ++i) {  // the last partial row of 16, lane by lane as the scalar order
            const float t = a[i] * b[i];
            lane[(i - begin) % kLanes] = lane[(i - begin) % kLanes] + t;
        }
        for (std::size_t h = kLanes / 2; h >= 1; h /= 2) {
            for (std::size_t l = 0; l < h; ++l) {
                lane[l] = lane[l] + lane[l + h];
            }
        }
        total = total + lane[0];
    }
    return canonical_nan(total);
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-constant-array-index)
}

/// out[j] = x . w[:, j] for w row-major [k, n] (ref::matmul of a [1, k] row). Four columns at a time
/// (M5.79): w[i, j..j+3] is contiguous, so one F4 product x[i] * w[i, j..j+3] feeds four columns, and
/// each of the 16 lane accumulators holds that lane for the four columns. Every column sees the same
/// adds in the same order as dot_strided_scalar (term i into lane (i - begin) % 16, the 8-4-2-1 fold,
/// block totals in order), so each out[j] is bit-identical to the scalar canonical dot. The last
/// n % 4 columns take dot_strided.
inline void matvec(const float* x, std::size_t k, const float* w, std::size_t n, float* out) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-constant-array-index)
    if (k == 0) {  // empty dots are +0; w may be null then, so no pointer arithmetic on it
        for (std::size_t j = 0; j < n; ++j) {
            out[j] = 0.0F;
        }
        return;
    }
    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        detail::F4 total = {};
        for (std::size_t begin = 0; begin < k; begin += kBlock) {
            const std::size_t end = k - begin < kBlock ? k : begin + kBlock;
            detail::F4 lane[kLanes] = {};  // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
            for (std::size_t i = begin; i < end; ++i) {
                const detail::F4 xi = {x[i], x[i], x[i], x[i]};
                lane[(i - begin) % kLanes] = lane[(i - begin) % kLanes] + (xi * detail::load4(w + (i * n) + j));
            }
            for (std::size_t h = kLanes / 2; h >= 1; h /= 2) {
                for (std::size_t l = 0; l < h; ++l) {
                    lane[l] = lane[l] + lane[l + h];
                }
            }
            total = total + lane[0];
        }
        for (std::size_t c = 0; c < 4; ++c) {
            out[j + c] = canonical_nan(total[c]);
        }
    }
    for (; j < n; ++j) {
        out[j] = dot_strided(x, 1, w + j, n, k);
    }
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-constant-array-index)
}

namespace detail {
/// matvec_rows for n = 4 * Groups columns (M5.128): each listed row is read once and added
/// into all n / 4 column groups, instead of once per group. Each column still gets the same terms in
/// the same lanes and order, the same 8-4-2-1 fold and the same block totals, so out is bit-identical.
template <std::size_t Groups>
inline void matvec_rows_wide(const float* x, const std::uint16_t* rows, std::size_t count, const float* w,
                             float* out) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-constant-array-index,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    constexpr std::size_t groups = Groups;
    constexpr std::size_t n = Groups * 4;
    F4 total[Groups] = {};
    for (std::size_t r = 0; r < count;) {
        const std::size_t begin = (rows[r] / kBlock) * kBlock;
        // The lanes are zeroed by stores of a +0 the compiler cannot see through: a plain = {} of
        // this size becomes a memset call, which freestanding images do not have.
        F4 zero = {};
        asm("" : "+x"(zero));  // NOLINT(hicpp-no-assembler)
        F4 lane[kLanes][Groups];
        for (std::size_t l = 0; l < kLanes; ++l) {
            for (std::size_t g = 0; g < groups; ++g) {
                lane[l][g] = zero;
            }
        }
        for (; r < count && rows[r] < begin + kBlock; ++r) {
            const std::size_t i = rows[r];
            const F4 xi = {x[i], x[i], x[i], x[i]};
            F4* acc = lane[(i - begin) % kLanes];
            const float* wi = w + (i * n);
            for (std::size_t g = 0; g < groups; ++g) {
                acc[g] = acc[g] + (xi * load4(wi + (g * 4)));
            }
        }
        for (std::size_t h = kLanes / 2; h >= 1; h /= 2) {
            for (std::size_t l = 0; l < h; ++l) {
                for (std::size_t g = 0; g < groups; ++g) {
                    lane[l][g] = lane[l][g] + lane[l + h][g];
                }
            }
        }
        for (std::size_t g = 0; g < groups; ++g) {
            total[g] = total[g] + lane[0][g];
        }
    }
    for (std::size_t g = 0; g < groups; ++g) {
        for (std::size_t c = 0; c < 4; ++c) {
            out[(g * 4) + c] = canonical_nan(total[g][c]);
        }
    }
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-constant-array-index,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
}
}  // namespace detail

/// matvec over a mostly-zero row, such as one-hot features (M5.121): only the terms rows[0, count)
/// name are summed (ascending row indices), each in the block and lane matvec gives it. A lane is a
/// sum that starts at +0 and never becomes -0 (round to nearest gives +0 on exact cancellation), and
/// adding +-0 to it changes nothing, so when x is +-0 at every row not listed and those rows of w are
/// finite (0 * inf would have been NaN), each out[j] is bit-identical to matvec's.
inline void matvec_rows(const float* x, const std::uint16_t* rows, std::size_t count, const float* w, std::size_t n,
                        float* out) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-constant-array-index)
    std::size_t j = 0;
    switch (n) {  // the baked widths read each row once for all columns (M5.128)
        case 16: detail::matvec_rows_wide<4>(x, rows, count, w, out); return;
        case 24: detail::matvec_rows_wide<6>(x, rows, count, w, out); return;
        case 32: detail::matvec_rows_wide<8>(x, rows, count, w, out); return;
        default: break;
    }
    for (; j + 4 <= n; j += 4) {
        detail::F4 total = {};
        for (std::size_t r = 0; r < count;) {
            const std::size_t begin = (rows[r] / kBlock) * kBlock;
            detail::F4 lane[kLanes] = {};  // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
            for (; r < count && rows[r] < begin + kBlock; ++r) {
                const std::size_t i = rows[r];
                const detail::F4 xi = {x[i], x[i], x[i], x[i]};
                lane[(i - begin) % kLanes] = lane[(i - begin) % kLanes] + (xi * detail::load4(w + (i * n) + j));
            }
            for (std::size_t h = kLanes / 2; h >= 1; h /= 2) {
                for (std::size_t l = 0; l < h; ++l) {
                    lane[l] = lane[l] + lane[l + h];
                }
            }
            total = total + lane[0];
        }
        for (std::size_t c = 0; c < 4; ++c) {
            out[j + c] = canonical_nan(total[c]);
        }
    }
    for (; j < n; ++j) {
        float total = 0.0F;
        for (std::size_t r = 0; r < count;) {
            const std::size_t begin = (rows[r] / kBlock) * kBlock;
            float lane[kLanes] = {};  // NOLINT(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
            for (; r < count && rows[r] < begin + kBlock; ++r) {
                const std::size_t i = rows[r];
                lane[(i - begin) % kLanes] = lane[(i - begin) % kLanes] + (x[i] * w[(i * n) + j]);
            }
            for (std::size_t h = kLanes / 2; h >= 1; h /= 2) {
                for (std::size_t l = 0; l < h; ++l) {
                    lane[l] = lane[l] + lane[l + h];
                }
            }
            total = total + lane[0];
        }
        out[j] = canonical_nan(total);
    }
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-constant-array-index)
}

/// Floats of scratch mlp_forward needs: two buffers of the widest hidden layer.
[[nodiscard]] constexpr std::size_t mlp_scratch_floats(const DenseRef* layers, std::size_t n) noexcept {
    std::size_t widest = 0;
    for (std::size_t l = 0; l + 1 < n; ++l) {
        widest = layers[l].out > widest ? layers[l].out : widest;
    }
    return 2 * widest;
}

/// Logits of one input row x (layers[0].in floats) into logits (layers[n-1].out floats), like
/// Mlp::forward on a batch of one: hidden layers z = x w + b then act(z); the last layer is linear.
/// Returns false, writing nothing, when n == 0, consecutive widths disagree or scratch is too small.
[[nodiscard]] inline bool mlp_forward(const DenseRef* layers, std::size_t n, Act act, const float* x, float* scratch,
                                      std::size_t scratch_floats, float* logits) noexcept {
    if (n == 0 || scratch_floats < mlp_scratch_floats(layers, n)) {
        return false;
    }
    for (std::size_t l = 1; l < n; ++l) {
        if (layers[l].in != layers[l - 1].out) {
            return false;
        }
    }
    const std::size_t half = scratch_floats / 2;
    const float* in = x;
    for (std::size_t l = 0; l < n; ++l) {
        const DenseRef& d = layers[l];
        const bool last = l + 1 == n;
        float* out = last ? logits : scratch + ((l % 2) * half);
        matvec(in, d.in, d.w, d.out, out);  // four columns at a time, each the canonical dot (M5.104)
        for (std::size_t j = 0; j < d.out; ++j) {
            const float z = out[j] + d.b[j];
            if (last) {
                out[j] = z;
            } else if (act == Act::Relu) {
                out[j] = z > 0.0F ? z : 0.0F;
            } else {
                out[j] = math::tanh(z);
            }
        }
        in = out;
    }
    return true;
}

/// Index of the largest value, lowest index on ties (NaN never wins). n must be at least 1.
[[nodiscard]] inline std::size_t argmax(const float* v, std::size_t n) noexcept {
    std::size_t best = 0;
    for (std::size_t i = 1; i < n; ++i) {
        if (v[i] > v[best]) {
            best = i;
        }
    }
    return best;
}

/// FNV-1a over the little-endian bytes of every parameter, layer by layer (w then b): Mlp::param_hash.
[[nodiscard]] inline std::uint64_t param_hash(const DenseRef* layers, std::size_t n) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    auto mix = [&h](const float* v, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            auto bits = __builtin_bit_cast(std::uint32_t, v[i]);
            for (int b = 0; b < 4; ++b) {
                h = (h ^ (bits & 0xffU)) * 0x100000001b3ULL;
                bits >>= 8U;
            }
        }
    };
    for (std::size_t l = 0; l < n; ++l) {
        mix(layers[l].w, layers[l].in * layers[l].out);
        mix(layers[l].b, layers[l].out);
    }
    return h;
}

}  // namespace aios::nn::fs
