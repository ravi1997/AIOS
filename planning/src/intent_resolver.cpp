#include "aios/planning/intent_resolver.hpp"

#include <utility>

namespace aios::planning {
namespace {

/// The one object named `name`, or the clarifying question text when there is none or several.
std::variant<core::ObjectId, std::string> one_object(const std::string& name, const NameLookup& lookup) {
    const std::vector<core::ObjectId> matches = lookup(name);
    if (matches.empty()) {
        return "I found nothing named '" + name + "'. Which object do you mean?";
    }
    if (matches.size() > 1) {
        std::string list;
        for (const core::ObjectId id : matches) {
            list += (list.empty() ? "object#" : ", object#") + std::to_string(id.v);
        }
        return "Several objects are named '" + name + "' (" + list + "). Which one do you mean?";
    }
    return matches.front();
}

}  // namespace

Resolution resolve(const IntentDraft& draft, const NameLookup& lookup) {
    Question q{.text = {}, .about = draft.about, .suggested_by = draft.suggested_by};
    if (draft.verb == "cancel" && draft.goal) {
        q.text = "Do you want me to cancel goal #" + std::to_string(*draft.goal) + "?";
        return GoalCommand{.kind = GoalCommand::Kind::Cancel, .goal = core::GoalId{*draft.goal}, .question = q};
    }
    if (draft.verb.empty()) {
        q.text = "What would you like me to do with '" + draft.object + "'?";
        return q;
    }
    if (draft.object.empty()) {
        q.text = "What should I " + draft.verb + "?";
        return q;
    }
    const auto subject = one_object(draft.object, lookup);
    if (const auto* ask = std::get_if<std::string>(&subject)) {
        q.text = *ask;
        return q;
    }
    const core::ObjectId id = std::get<core::ObjectId>(subject);
    q.text = "Do you want me to " + draft.verb + " '" + draft.object + "' (object#" + std::to_string(id.v) + ")";
    std::optional<core::ObjectId> destination;
    if (!draft.destination.empty()) {
        const auto dest = one_object(draft.destination, lookup);
        if (const auto* ask = std::get_if<std::string>(&dest)) {
            q.text = *ask;
            return q;
        }
        destination = std::get<core::ObjectId>(dest);
        q.text += " into '" + draft.destination + "' (object#" + std::to_string(destination->v) + ")";
    }
    q.text += "?";
    return Confirmation{.subject = id, .verb = draft.verb, .question = std::move(q), .destination = destination};
}

std::expected<void, GoalCommandError> apply(core::Goal& goal, core::PrincipalId user, const GoalCommand& cmd) {
    if (goal.id() != cmd.goal) {
        return std::unexpected(GoalCommandError::WrongGoal);
    }
    if (goal.owner() != user) {
        return std::unexpected(GoalCommandError::NotOwner);
    }
    if (!goal.apply(core::GoalEvent::Cancel)) {
        return std::unexpected(GoalCommandError::NotAllowed);
    }
    return {};
}

std::expected<core::ClaimId, core::IntentError> confirm(core::IntentLog& log, core::PrincipalId user,
                                                        const Confirmation& c, core::Instant at) {
    const auto intent = log.record(user, c.subject, c.verb, at);
    if (!intent || !c.destination) {
        return intent;
    }
    if (auto d = log.record_destination(user, *intent, *c.destination, at); !d) {
        return std::unexpected(d.error());
    }
    return intent;
}

}  // namespace aios::planning
