#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "aios/core/goal.hpp"
#include "aios/core/id.hpp"
#include "aios/core/intent.hpp"
#include "aios/planning/ask_user.hpp"

/// Intent resolution (roadmap M5.31b2, agreed with the core thread 2026-12-13). A model (the nn
/// IntentParser) proposes what the user's request means: a verb and the text of the object it is
/// about. This resolver maps that text to an object deterministically and turns the result into a
/// question for the user. Nothing here records an intent: only confirm(), called once the user says
/// yes, writes the UserAsserted intent Claim that RulePlanner trusts. Zero or several matching
/// objects become a clarifying Question, never a guess.
/// A destination slot is resolved the same way and recorded with IntentLog::record_destination
/// (M5.32b1). "cancel" with a goal id becomes a GoalCommand that apply() runs through the Goal's
/// own Cancel transition, only for the Goal's owner.
namespace aios::planning {

/// Every object with exactly this name. Injected, so planning does not depend on the object store:
/// the shell wires in sim::NameIndex (which gives zero or one).
using NameLookup = std::function<std::vector<core::ObjectId>(std::string_view name)>;

/// A model's reading of a request, already mapped to a planner verb by the caller.
struct IntentDraft {
    std::string verb;                           ///< RuleTable verb, e.g. "read"
    std::string object;                         ///< the object slot as the user wrote it
    std::vector<core::ClaimId> about;           ///< the raw request Claim(s) the draft came from
    std::optional<core::JudgeId> suggested_by;  ///< the judge that proposed the draft
    std::string destination{};                  ///< where the object goes, as written; empty if none
    std::optional<std::uint64_t> goal{};        ///< a goal id the request names, if any
};

/// Exactly one object matched: ask the user to confirm this reading.
struct Confirmation {
    core::ObjectId subject;
    std::string verb;
    Question question;
    std::optional<core::ObjectId> destination{};  ///< resolved destination, when the draft named one
};

/// A command on an existing Goal, to confirm with the user before apply().
struct GoalCommand {
    enum class Kind : std::uint8_t { Cancel };
    Kind kind{Kind::Cancel};
    core::GoalId goal;
    Question question;
};

enum class GoalCommandError : std::uint8_t {
    WrongGoal,   ///< the command names another Goal
    NotOwner,    ///< the confirming user does not own the Goal
    NotAllowed,  ///< the Goal's state machine refuses the transition (e.g. it already ended)
};

using Resolution = std::variant<Confirmation, GoalCommand, Question>;

/// A Confirmation or GoalCommand to show the user, or a clarifying Question when the draft cannot
/// be resolved.
[[nodiscard]] Resolution resolve(const IntentDraft& draft, const NameLookup& lookup);

/// Runs a confirmed GoalCommand: the Goal must be the one named and `user` must own it; Cancel uses
/// the Goal's own transition (core::Goal::apply), so no new path into Cancelled exists.
std::expected<void, GoalCommandError> apply(core::Goal& goal, core::PrincipalId user, const GoalCommand& cmd);

/// Records the confirmed intent as the user's own (core::IntentLog::record), and its destination
/// (record_destination) when it has one. Call only after the user accepted `c.question`.
std::expected<core::ClaimId, core::IntentError> confirm(core::IntentLog& log, core::PrincipalId user,
                                                        const Confirmation& c, core::Instant at);

}  // namespace aios::planning
