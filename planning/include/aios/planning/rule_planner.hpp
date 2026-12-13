#pragma once

#include <cstdint>
#include <expected>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "aios/core/budget.hpp"
#include "aios/core/effect.hpp"
#include "aios/core/judge.hpp"
#include "aios/core/plan.hpp"

namespace aios::planning {

/// One Step a rule emits, applied to the intent's target object or to its destination.
struct StepTemplate {
    /// Which object the Step acts on (roadmap M5.32).
    enum class Target : std::uint8_t {
        Subject,      ///< the intent's target
        Destination,  ///< the user's destination for that intent (IntentLog::record_destination)
    };

    core::Operation op{core::Operation::Read};
    core::ContractId contract;
    core::ContentRef payload;  ///< put the content in the executor's ContentStore (M1.5c2b2)
    Target target{Target::Subject};
};

/// "To <verb> an object, run these Steps in order."
struct PlanRule {
    std::string verb;
    std::vector<StepTemplate> steps;
};

/// A fixed rule table, looked up by exact verb. Later rules for the same verb replace earlier ones.
class RuleTable {
public:
    void add(PlanRule rule) {
        auto verb = rule.verb;
        rules_.insert_or_assign(std::move(verb), std::move(rule));
    }
    [[nodiscard]] const PlanRule* find(const std::string& verb) const {
        const auto it = rules_.find(verb);
        return it == rules_.end() ? nullptr : &it->second;
    }

private:
    std::map<std::string, PlanRule> rules_;
};

/// L0 planner: turns user-asserted intent Claims (predicate "intent", object = verb, subject =
/// target) into a sequential Plan from a fixed rule table. No learning, no confidence, fully
/// deterministic, so the system works with no model at all (experiment E2).
///
/// Only UserAsserted intents count: an intent found in a document or inferred by a model is
/// ignored, so injected text cannot start a plan. If any user intent has no rule, the planner
/// has no answer and the caller asks the user instead (see plan_or_ask).
///
/// A rule with a Destination step matches only when the view holds exactly one destination for the
/// intent: an "intent.destination" Claim that is UserAsserted, has the intent's owner, and names the
/// intent's ClaimId. Otherwise the rule does not match (never falls back to the subject).
class RulePlanner {
public:
    using output_type = core::Plan;
    static constexpr core::Budget kCost{10, 0, 0};

    RulePlanner(core::JudgeId id, core::GoalId goal, RuleTable rules)
        : id_(id), goal_(goal), rules_(std::move(rules)) {}

    std::expected<core::Proposal<core::Plan>, core::JudgeError> judge(const core::ContextView& view,
                                                                      core::Budget budget) const;

private:
    core::JudgeId id_;
    core::GoalId goal_;
    RuleTable rules_;
};

}  // namespace aios::planning
