#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "aios/core/budget.hpp"
#include "aios/core/capability.hpp"
#include "aios/core/content.hpp"
#include "aios/core/id.hpp"
#include "aios/core/label.hpp"
#include "aios/core/reversibility.hpp"
#include "aios/core/service_contract.hpp"

namespace aios::core {

enum class Operation : std::uint8_t { Read, Create, Write, Delete, Send, Export };

/// Whether a simulator primitive matches what its contract declares.
constexpr bool consistent(EffectClass effect, Operation op) noexcept {
    switch (op) {
        case Operation::Read: return effect == EffectClass::ReadLocal;
        case Operation::Create:
        case Operation::Write:
        case Operation::Delete: return effect == EffectClass::WriteLocal;
        case Operation::Send:
        case Operation::Export: return effect == EffectClass::External;
    }
    return false;
}

/// Rights the primitive itself needs, whatever contract it is filed under. The Governor
/// requires these as well as the contract's, so a Delete labelled "object.write" cannot ride
/// on a Write capability.
constexpr Rights primitive_rights(Operation op) noexcept {
    switch (op) {
        case Operation::Read: return Rights::Read;
        case Operation::Create: return Rights::Create;
        case Operation::Write: return Rights::Write;
        case Operation::Delete: return Rights::Delete;
        case Operation::Send: return Rights::Send;
        case Operation::Export: return Rights::Export;
    }
    return Rights::Delegate;  // unreachable; never granted implicitly
}

/// One effect a Step wants, described as data. Steps never perform effects directly.
struct Effect {
    Operation op{Operation::Write};
    ObjectId target;
    /// The effect's argument, by reference (M1.5c2b2): the bytes live in a ContentStore, so an
    /// Effect stays fixed-size however large a write is, and the executor refuses a reference
    /// nothing was stored under.
    ContentRef payload;
    /// As declared by the Proposal. The Governor raises it to the contract's floor.
    Reversibility reversibility{Reversibility::Reversible};
    Label argument_label;  ///< Taint of the data flowing into this effect.
    ContractId contract;   ///< The service operation invoked, e.g. "mail.send".
};

using EffectSet = std::vector<Effect>;

enum class StepNameError : std::uint8_t { Empty, TooLong };

/// Human-readable name of a Step, e.g. "send", stored inline so that copying a Step (as the
/// Governor does when it authorises one) never touches the heap for it.
///
/// A name that does not fit is refused, never truncated: the name is part of the Plan digest, so
/// two different Plans must never hash alike. Use `parse` for names from outside (a planner's
/// rule table); the constructors are for names written in code, where an over-long literal fails
/// to compile and a runtime one throws.
class StepName {
public:
    static constexpr std::size_t kMaxSize = 63;

    constexpr StepName() = default;
    // Implicit, so a literal reads naturally where a StepName is expected.
    constexpr StepName(const char* s) : StepName(std::string_view{s}) {}  // NOLINT(google-explicit-constructor)
    constexpr explicit StepName(std::string_view s) {
        if (s.size() > kMaxSize) {
            throw std::length_error("StepName longer than StepName::kMaxSize");
        }
        for (const char c : s) {
            buf_[size_++] = c;
        }
    }

    [[nodiscard]] static constexpr std::expected<StepName, StepNameError> parse(std::string_view s) noexcept {
        if (s.empty()) {
            return std::unexpected(StepNameError::Empty);
        }
        if (s.size() > kMaxSize) {
            return std::unexpected(StepNameError::TooLong);
        }
        return StepName{s};
    }

    [[nodiscard]] constexpr std::string_view view() const noexcept { return {buf_.data(), size_}; }
    // Implicit, like std::string's, so hashing and display take a name where they take text.
    constexpr operator std::string_view() const noexcept { return view(); }  // NOLINT(google-explicit-constructor)
    [[nodiscard]] std::string str() const { return std::string{view()}; }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }

    friend constexpr bool operator==(const StepName& a, const StepName& b) noexcept { return a.view() == b.view(); }
    friend constexpr bool operator==(const StepName& a, std::string_view b) noexcept { return a.view() == b; }
    friend constexpr bool operator==(const StepName& a, const char* b) noexcept { return a.view() == b; }

private:
    std::array<char, kMaxSize> buf_{};
    std::uint8_t size_{0};
};

/// Display helpers. They allocate; use them only outside the Governor's decision path.
[[nodiscard]] inline std::string operator+(std::string_view lhs, const StepName& rhs) {
    std::string out;
    out.reserve(lhs.size() + rhs.size());
    out.append(lhs).append(rhs.view());
    return out;
}
[[nodiscard]] inline std::string operator+(const StepName& lhs, std::string_view rhs) {
    std::string out;
    out.reserve(lhs.size() + rhs.size());
    out.append(lhs.view()).append(rhs);
    return out;
}

/// What a Plan asks to run: a named, bounded activation and the effects it would commit.
struct StepSpec {
    StepId id;
    StepName name;
    EffectSet effects;
    Budget budget;
};

}  // namespace aios::core
