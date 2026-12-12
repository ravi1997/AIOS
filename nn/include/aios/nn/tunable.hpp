#pragma once

#include <array>
#include <charconv>
#include <concepts>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "aios/core/claim.hpp"
#include "aios/core/id.hpp"
#include "aios/core/label.hpp"

/// Tunable surfaces (roadmap M5.8a). A Tunable<T> is a declared knob: type, bounds, default and the
/// metric that judges it. Its value changes only by applying a change Claim, and every applied Claim
/// stays in history; undoing a change is a new Claim, never an erase. Learning code can only produce
/// change Claims; the bounds are enforced here, on apply, whatever the Claim says.
/// GovernedTunable (governed_tunable.hpp) routes changes through the Governor so each one is audited.
namespace aios::nn {

enum class TunableError : std::uint8_t {
    OutOfBounds,      ///< the value lies outside [lo, hi]
    NotANumber,       ///< a floating-point NaN
    Malformed,        ///< the Claim's object is not exactly one value of the tunable's type
    WrongTunable,     ///< the Claim is about another tunable
    StaleChange,      ///< the Claim does not supersede the current value's Claim
    NothingToRevert,  ///< still at the default
    WrongEffect,      ///< the authorised Step is not exactly one tunable.set Write on this tunable (M5.8b)
    Revoked,          ///< revalidation failed: capability revoked, or audit log exhausted (M5.8b)
    Replayed,         ///< this authorisation was already committed (M5.8b)
    NameTooLong,      ///< "tunable.set:" + the name does not fit a core::StepName (M1.5c2a)
};

/// Who and what a change Claim records. The caller supplies ids and time so Claims are deterministic.
struct ChangeMeta {
    core::ClaimId id;
    core::ObjectId subject;
    core::StepId step;
    core::PrincipalId owner;
    core::Instant at{0};
    core::EpistemicStatus status{core::EpistemicStatus::Derived};
    std::optional<float> confidence;
    core::Label label;
};

template <class T>
    requires(std::integral<T> || std::floating_point<T>) && (!std::same_as<T, bool>)
class Tunable {
public:
    /// Throws std::invalid_argument unless lo <= def <= hi (which also rules out NaN).
    Tunable(std::string name, T lo, T hi, T def, std::string metric)
        : name_(std::move(name)), metric_(std::move(metric)), lo_(lo), hi_(hi), default_(def), value_(def) {
        if (!(lo <= def && def <= hi)) {
            throw std::invalid_argument("aios::nn::Tunable: need lo <= default <= hi");
        }
    }

    [[nodiscard]] T value() const noexcept { return value_; }
    [[nodiscard]] T default_value() const noexcept { return default_; }
    [[nodiscard]] T lo() const noexcept { return lo_; }
    [[nodiscard]] T hi() const noexcept { return hi_; }
    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    [[nodiscard]] const std::string& metric() const noexcept { return metric_; }
    /// Every applied change Claim, oldest first.
    [[nodiscard]] std::span<const core::Claim> history() const noexcept { return claims_; }

    /// A Claim proposing `v`, superseding the current value's Claim. Nothing changes until apply().
    [[nodiscard]] std::expected<core::Claim, TunableError> change(T v, const ChangeMeta& meta) const {
        if (auto ok = check(v); !ok) {
            return std::unexpected(ok.error());
        }
        return make_claim(v, meta);
    }

    /// A Claim restoring the value that the current Claim replaced (the default for the first change).
    [[nodiscard]] std::expected<core::Claim, TunableError> revert(const ChangeMeta& meta) const {
        if (claims_.empty()) {
            return std::unexpected(TunableError::NothingToRevert);
        }
        return make_claim(previous_.back(), meta);
    }

    /// Applies a change Claim from change() or revert(). It must name this tunable, hold one in-bounds
    /// value, and supersede the current Claim (none while at the default); otherwise nothing changes.
    std::expected<void, TunableError> apply(const core::Claim& c) {
        if (c.predicate != predicate()) {
            return std::unexpected(TunableError::WrongTunable);
        }
        const auto v = parse(c.object);
        if (!v) {
            return std::unexpected(TunableError::Malformed);
        }
        if (auto ok = check(*v); !ok) {
            return std::unexpected(ok.error());
        }
        if (c.supersedes != head()) {
            return std::unexpected(TunableError::StaleChange);
        }
        // Reserve first so that a failed allocation leaves value and history untouched.
        core::Claim copy = c;  // the copy may allocate: make it before anything changes
        grow(previous_);
        grow(claims_);
        previous_.push_back(value_);
        claims_.push_back(std::move(copy));  // room reserved and Claim moves without throwing
        value_ = *v;
        return {};
    }

    /// The value revert() would restore; nullopt while at the default.
    [[nodiscard]] std::optional<T> revert_value() const {
        return previous_.empty() ? std::nullopt : std::optional<T>(previous_.back());
    }

    /// Shortest text that parses back to the same bits, so replay of the Claim log is exact.
    [[nodiscard]] static std::string format(T v) {
        std::array<char, 64> buf{};
        const auto r = std::to_chars(buf.data(), buf.data() + buf.size(), v);
        return {buf.data(), r.ptr};
    }

    /// Exactly one value of type T, nothing before or after it.
    [[nodiscard]] static std::optional<T> parse(std::string_view s) {
        T v{};
        const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
        if (s.empty() || r.ec != std::errc{} || r.ptr != s.data() + s.size()) {
            return std::nullopt;
        }
        return v;
    }

    static_assert(std::is_nothrow_move_constructible_v<core::Claim>);

    /// Makes room for one more element with geometric growth, so the next push_back cannot throw.
    template <class V>
    static void grow(V& v) {
        if (v.size() == v.capacity()) {
            v.reserve(v.empty() ? 4 : v.size() * 2);
        }
    }

private:
    [[nodiscard]] std::string predicate() const { return "tunable:" + name_; }

    [[nodiscard]] std::optional<core::ClaimId> head() const {
        return claims_.empty() ? std::nullopt : std::optional<core::ClaimId>(claims_.back().id);
    }

    [[nodiscard]] std::expected<void, TunableError> check(T v) const {
        if constexpr (std::floating_point<T>) {
            if (v != v) {  // NOLINT(misc-redundant-expression): NaN test
                return std::unexpected(TunableError::NotANumber);
            }
        }
        if (v < lo_ || v > hi_) {
            return std::unexpected(TunableError::OutOfBounds);
        }
        return {};
    }

    [[nodiscard]] core::Claim make_claim(T v, const ChangeMeta& meta) const {
        return core::Claim{
            .id = meta.id,
            .subject = meta.subject,
            .predicate = predicate(),
            .object = format(v),
            .valid_from = meta.at,
            .valid_to = std::nullopt,
            .recorded_at = meta.at,
            .status = meta.status,
            .confidence = meta.confidence,
            .provenance = core::Provenance{.step = meta.step, .evidence_claims = {}, .evidence_objects = {}},
            .owner = meta.owner,
            .label = meta.label,
            .supersedes = head()};
    }

    std::string name_;
    std::string metric_;
    T lo_;
    T hi_;
    T default_;
    T value_;
    std::vector<core::Claim> claims_;  ///< applied change Claims, append-only
    std::vector<T> previous_;          ///< value before each applied Claim, for revert()
};

}  // namespace aios::nn
