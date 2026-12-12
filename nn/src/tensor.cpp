#include "aios/nn/tensor.hpp"

#include <bit>
#include <cstdint>

namespace aios::nn {

bool bit_equal(const Tensor& a, const Tensor& b) noexcept {
    if (a.shape() != b.shape()) {
        return false;
    }
    const auto x = a.data();
    const auto y = b.data();
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(x[i]) != std::bit_cast<std::uint32_t>(y[i])) {
            return false;
        }
    }
    return true;
}

}  // namespace aios::nn
