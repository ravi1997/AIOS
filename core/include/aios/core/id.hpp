#pragma once

#include <compare>
#include <cstdint>
#include <functional>

namespace aios::core {

/// Strongly typed identifier. Ids of different kinds never convert into each other.
template <class Tag>
struct Id {
    std::uint64_t v{0};

    constexpr auto operator<=>(const Id&) const = default;
};

struct ObjectTag;
struct ClaimTag;
struct StepTag;
struct PrincipalTag;
struct JudgeTag;
struct CapTag;
struct AuditTag;
struct GoalTag;

using ObjectId = Id<ObjectTag>;
using ClaimId = Id<ClaimTag>;
using StepId = Id<StepTag>;
using PrincipalId = Id<PrincipalTag>;
using JudgeId = Id<JudgeTag>;
using CapId = Id<CapTag>;
using AuditId = Id<AuditTag>;
using GoalId = Id<GoalTag>;

}  // namespace aios::core

template <class Tag>
struct std::hash<aios::core::Id<Tag>> {
    std::size_t operator()(const aios::core::Id<Tag>& id) const noexcept { return std::hash<std::uint64_t>{}(id.v); }
};
