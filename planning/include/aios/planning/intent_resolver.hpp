#pragma once

#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "aios/core/id.hpp"
#include "aios/core/intent.hpp"
#include "aios/planning/ask_user.hpp"

/// Intent resolution (roadmap M5.31b2, agreed with the core thread 2026-12-13). A model (the nn
/// IntentParser) proposes what the user's request means: a verb and the text of the object it is
/// about. This resolver maps that text to an object deterministically and turns the result into a
/// question for the user. Nothing here records an intent: only confirm(), called once the user says
/// yes, writes the UserAsserted intent Claim that RulePlanner trusts. Zero or several matching
/// objects become a clarifying Question, never a guess.
/// TODO(roadmap M5.32): destination and goal-id slots; plans today act on one target object.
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
};

/// Exactly one object matched: ask the user to confirm this reading.
struct Confirmation {
    core::ObjectId subject;
    std::string verb;
    Question question;
};

/// A Confirmation to show the user, or a clarifying Question when the draft cannot be resolved.
[[nodiscard]] std::variant<Confirmation, Question> resolve(const IntentDraft& draft, const NameLookup& lookup);

/// Records the confirmed intent as the user's own (core::IntentLog::record). Call only after the
/// user accepted `c.question`.
std::expected<core::ClaimId, core::IntentError> confirm(core::IntentLog& log, core::PrincipalId user,
                                                        const Confirmation& c, core::Instant at);

}  // namespace aios::planning
