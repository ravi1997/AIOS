#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "aios/core/budget.hpp"
#include "aios/core/capability.hpp"
#include "aios/core/content.hpp"
#include "aios/core/id.hpp"
#include "aios/core/label.hpp"
#include "aios/core/reversibility.hpp"
#include "aios/core/service_contract.hpp"

namespace aios::core {

enum class Operation : std::uint8_t { Read, Create, Write, Delete, Send, Export };

/// Optional compare-and-swap guard for a local effect. `missing()` is distinct from no guard:
/// it requires the target not to exist. Undo proposals use this to refuse stale receipts rather
/// than overwrite work committed after the original transaction.
struct VersionPrecondition {
    bool required{false};
    std::optional<Digest> version;

    [[nodiscard]] static VersionPrecondition matching(const Digest& expected) { return {true, expected}; }
    [[nodiscard]] static VersionPrecondition missing() { return {true, std::nullopt}; }

    friend bool operator==(const VersionPrecondition&, const VersionPrecondition&) = default;
};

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
    constexpr Effect() = default;
    constexpr Effect(Operation operation, ObjectId object, ContentRef content, Reversibility declared, Label label,
                     ContractId service, VersionPrecondition precondition = {})
        : op(operation),
          target(object),
          payload(content),
          reversibility(declared),
          argument_label(label),
          contract(service),
          expected_version(precondition) {}

    Operation op{Operation::Write};
    ObjectId target;
    /// The effect's argument, by reference (M1.5c2b2): the bytes live in a ContentStore, so an
    /// Effect stays fixed-size however large a write is, and the executor refuses a reference
    /// nothing was stored under.
    ContentRef payload;
    /// As declared by the Proposal. The Governor raises it to the contract's floor.
    Reversibility reversibility{Reversibility::Reversible};
    Label argument_label;                  ///< Taint of the data flowing into this effect.
    ContractId contract;                   ///< The service operation invoked, e.g. "mail.send".
    VersionPrecondition expected_version;  ///< Optional local-state guard, checked atomically.

    friend bool operator==(const Effect&, const Effect&) = default;
};

/// The effects of one Step, stored inline (M1.5c2c), so a StepSpec is trivially copyable and the
/// Governor's private copy of an authorised Step needs no heap.
///
/// A Step that would need more than kCapacity effects is refused, never truncated: try_push_back
/// reports it and leaves the set unchanged, and push_back and a too-long braced list (effects
/// written in code) throw. Split larger work into more Steps of a Plan.
class EffectSet {
public:
    static constexpr std::size_t kCapacity = 16;

    constexpr EffectSet() = default;
    // Implicit, so `StepSpec{id, name, {effect, ...}, budget}` reads naturally.
    constexpr EffectSet(std::initializer_list<Effect> effects) {  // NOLINT(google-explicit-constructor)
        for (const Effect& e : effects) {
            push_back(e);
        }
    }

    /// Appends `e`, or returns false and changes nothing when the set is full.
    [[nodiscard]] constexpr bool try_push_back(const Effect& e) noexcept {
        if (full()) {
            return false;
        }
        items_[size_++] = e;
        return true;
    }
    /// Appends `e`; throws std::length_error when the set is full (use try_push_back for
    /// effects that come from outside the code).
    constexpr void push_back(const Effect& e) {
        if (!try_push_back(e)) {
            throw std::length_error("EffectSet holds at most EffectSet::kCapacity effects");
        }
    }
    constexpr void pop_back() noexcept {
        if (size_ > 0) {
            items_[--size_] = Effect{};
        }
    }

    [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] constexpr bool full() const noexcept { return size_ == kCapacity; }

    [[nodiscard]] constexpr Effect& operator[](std::size_t i) noexcept { return items_[i]; }
    [[nodiscard]] constexpr const Effect& operator[](std::size_t i) const noexcept { return items_[i]; }
    [[nodiscard]] constexpr Effect& front() noexcept { return items_[0]; }
    [[nodiscard]] constexpr const Effect& front() const noexcept { return items_[0]; }
    [[nodiscard]] constexpr Effect& back() noexcept { return items_[size_ - 1]; }
    [[nodiscard]] constexpr const Effect& back() const noexcept { return items_[size_ - 1]; }

    [[nodiscard]] constexpr Effect* data() noexcept { return items_.data(); }
    [[nodiscard]] constexpr const Effect* data() const noexcept { return items_.data(); }
    [[nodiscard]] constexpr Effect* begin() noexcept { return items_.data(); }
    [[nodiscard]] constexpr const Effect* begin() const noexcept { return items_.data(); }
    [[nodiscard]] constexpr Effect* end() noexcept { return items_.data() + size_; }
    [[nodiscard]] constexpr const Effect* end() const noexcept { return items_.data() + size_; }

    /// Equal when they hold the same effects in the same order; unused slots do not count.
    friend bool operator==(const EffectSet& a, const EffectSet& b) noexcept { return std::ranges::equal(a, b); }

private:
    std::array<Effect, kCapacity> items_{};
    std::size_t size_{0};
};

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
