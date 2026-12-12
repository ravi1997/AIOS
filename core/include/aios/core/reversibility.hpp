#pragma once

#include <algorithm>
#include <cstdint>

namespace aios::core {

/// How far an effect can be undone. Taken from the service contract, never from a model.
/// Ordered from least to most dangerous so that std::max gives the worst class.
enum class Reversibility : std::uint8_t {
    Pure,          ///< No effect on the world.
    Reversible,    ///< Undo is recorded and exact.
    Compensable,   ///< An inverse action exists, but the world saw the effect.
    Irreversible,  ///< Email sent, data left the machine.
};

constexpr Reversibility worst(Reversibility a, Reversibility b) noexcept {
    return std::max(a, b);
}

}  // namespace aios::core
