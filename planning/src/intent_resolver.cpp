#include "aios/planning/intent_resolver.hpp"

#include <utility>

namespace aios::planning {

std::variant<Confirmation, Question> resolve(const IntentDraft& draft, const NameLookup& lookup) {
    Question q{.text = {}, .about = draft.about, .suggested_by = draft.suggested_by};
    if (draft.verb.empty()) {
        q.text = "What would you like me to do with '" + draft.object + "'?";
        return q;
    }
    if (draft.object.empty()) {
        q.text = "What should I " + draft.verb + "?";
        return q;
    }
    const std::vector<core::ObjectId> matches = lookup(draft.object);
    if (matches.empty()) {
        q.text = "I found nothing named '" + draft.object + "'. Which object do you mean?";
        return q;
    }
    if (matches.size() > 1) {
        std::string list;
        for (const core::ObjectId id : matches) {
            list += (list.empty() ? "object#" : ", object#") + std::to_string(id.v);
        }
        q.text = "Several objects are named '" + draft.object + "' (" + list + "). Which one do you mean?";
        return q;
    }
    q.text = "Do you want me to " + draft.verb + " '" + draft.object + "' (object#" +
             std::to_string(matches.front().v) + ")?";
    return Confirmation{.subject = matches.front(), .verb = draft.verb, .question = std::move(q)};
}

std::expected<core::ClaimId, core::IntentError> confirm(core::IntentLog& log, core::PrincipalId user,
                                                        const Confirmation& c, core::Instant at) {
    return log.record(user, c.subject, c.verb, at);
}

}  // namespace aios::planning
