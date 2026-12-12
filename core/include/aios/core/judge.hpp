#pragma once

#include <concepts>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "aios/core/budget.hpp"
#include "aios/core/claim.hpp"
#include "aios/core/id.hpp"
#include "aios/core/proposal.hpp"

namespace aios::services {
class ContextService;
}  // namespace aios::services

namespace aios::core {

struct ViewTag;
using ViewId = Id<ViewTag>;

/// Passkey that only the Context service can create: it stamps a ContextView as assembled by
/// `context.assemble`. Unforgeable by C++ access rules in one address space only.
/// TODO(roadmap M6): across protection domains the stamp becomes a kernel-checked view handle.
/// Not copyable and not trivially copyable, with a user-provided destructor, so it is not an
/// implicit-lifetime type either: it cannot be conjured with std::bit_cast or memcpy.
class AssemblyKey {
public:
    AssemblyKey(const AssemblyKey&) = delete;
    AssemblyKey(AssemblyKey&&) = delete;
    AssemblyKey& operator=(const AssemblyKey&) = delete;
    AssemblyKey& operator=(AssemblyKey&&) = delete;
    ~AssemblyKey() {}  // NOLINT(modernize-use-equals-default): must be user-provided

private:
    friend class ::aios::services::ContextService;
    AssemblyKey() = default;
};

/// A budgeted, capability-filtered selection of Claims materialised for one Judgment.
/// Context is pulled, not pushed: a Judgment can read only the Claims it was given.
class ContextView {
public:
    /// A view that did not come from `context.assemble`: fine for a Judge's unit tests, but
    /// sim::run_goal and every other path that acts on a Judgment refuses it.
    ContextView(std::vector<Claim> claims, Budget budget) : claims_(std::move(claims)), budget_(budget) {}
    /// Used only by the Context service (it alone holds an AssemblyKey).
    ContextView(std::vector<Claim> claims, Budget budget, AssemblyKey /*key*/, ViewId id)
        : claims_(std::move(claims)), budget_(budget), id_(id) {}

    /// True only for views built by `context.assemble` (and their copies).
    [[nodiscard]] bool assembled() const noexcept { return id_.has_value(); }
    [[nodiscard]] std::optional<ViewId> view_id() const noexcept { return id_; }

    [[nodiscard]] std::span<const Claim> claims() const noexcept { return claims_; }
    [[nodiscard]] const Budget& budget() const noexcept { return budget_; }

    /// Join of all labels in the view.
    [[nodiscard]] Label label() const noexcept {
        Label l = kTrusted;
        for (const auto& c : claims_) {
            l = l.join(c.label);
        }
        return l;
    }

private:
    std::vector<Claim> claims_;
    Budget budget_;
    std::optional<ViewId> id_;
};

enum class JudgeErrorCode : std::uint8_t { OverBudget, NoAnswer, Internal };

struct JudgeError {
    JudgeErrorCode code{JudgeErrorCode::Internal};
    std::string detail;
};

/// The smallest unit of intelligence: anything that turns a view and a budget into a typed
/// Proposal. L0 rule tables and neural models implement the same interface.
template <class J>
concept Judge = requires(J& j, const ContextView& view, Budget budget) {
    typename J::output_type;
    { j.judge(view, budget) } -> std::same_as<std::expected<Proposal<typename J::output_type>, JudgeError>>;
};

}  // namespace aios::core
