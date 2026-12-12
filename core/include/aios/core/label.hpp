#pragma once

#include <cstdint>

namespace aios::core {

/// Integrity of data: did it come from a trusted principal or from an untrusted source
/// (a web page, a received document, model output)?
enum class Integrity : std::uint8_t { Trusted, Untrusted };

/// Information-flow label carried by every Claim and Proposal.
///
/// TODO(phase-zero): the confidentiality half of the label (who may read) is not designed yet.
/// Only integrity (taint) is modelled so experiment E5 can run.
struct Label {
    Integrity integrity{Integrity::Trusted};

    [[nodiscard]] constexpr bool tainted() const noexcept { return integrity == Integrity::Untrusted; }

    /// Least upper bound: the result is as tainted as the most tainted input.
    [[nodiscard]] constexpr Label join(Label other) const noexcept {
        return Label{tainted() || other.tainted() ? Integrity::Untrusted : Integrity::Trusted};
    }

    /// True when this label is more tainted than `limit` allows.
    [[nodiscard]] constexpr bool exceeds(Label limit) const noexcept { return tainted() && !limit.tainted(); }

    constexpr bool operator==(const Label&) const = default;
};

inline constexpr Label kTrusted{Integrity::Trusted};
inline constexpr Label kUntrusted{Integrity::Untrusted};

}  // namespace aios::core
