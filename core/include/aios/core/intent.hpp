#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <string>
#include <string_view>

#include "aios/core/claim.hpp"
#include "aios/core/id.hpp"

namespace aios::core {

enum class IntentError : std::uint8_t {
    EmptyVerb,          ///< The verb is empty or contains whitespace.
    NoPrincipal,        ///< Principal 0 is not a user.
    TimeWentBackwards,  ///< Recording time is earlier than the previous intent's.
    UnknownIntent,      ///< A destination names no recorded intent (roadmap M5.32).
    NotOwner,           ///< A destination's user is not the intent's owner (roadmap M5.32).
};

/// The record of what users asked for (roadmap M4.1), and where they asked it to go (M5.32).
///
/// Each intent is stored once as an immutable `UserAsserted` Claim with predicate "intent",
/// owned by the user who stated it. Nothing here edits or removes a record: a later change of
/// mind is a new intent. Records never move, so a pointer from `find` stays valid for the life
/// of the log. Only text the user typed belongs here; an intent guessed by a model is a
/// `ModelInferred` Proposal and never goes through this log.
/// TODO(roadmap M3.6): persist through the schema-versioned encoding.
class IntentLog {
public:
    IntentLog() = default;
    IntentLog(const IntentLog&) = delete;
    IntentLog& operator=(const IntentLog&) = delete;
    IntentLog(IntentLog&&) = delete;
    IntentLog& operator=(IntentLog&&) = delete;
    ~IntentLog() = default;

    /// Records that `user` asked for `verb` on `subject` at time `at`.
    std::expected<ClaimId, IntentError> record(PrincipalId user, ObjectId subject, std::string_view verb, Instant at) {
        if (verb.empty() || verb.find_first_of(" \t\r\n\v\f") != std::string_view::npos) {
            return std::unexpected(IntentError::EmptyVerb);
        }
        if (user.v == 0) {
            return std::unexpected(IntentError::NoPrincipal);
        }
        if (!records_.empty() && at < records_.back().recorded_at) {
            return std::unexpected(IntentError::TimeWentBackwards);
        }
        Claim c{};
        c.id = ClaimId{records_.size() + 1};
        c.subject = subject;
        c.predicate = "intent";
        c.object = std::string(verb);
        c.valid_from = at;
        c.recorded_at = at;
        c.status = EpistemicStatus::UserAsserted;
        c.owner = user;
        records_.push_back(std::move(c));
        return records_.back().id;
    }

    /// Records that `user` wants intent `of_intent` to put its target at `destination` ("move X into
    /// Y", roadmap M5.32): a UserAsserted Claim with predicate "intent.destination", subject
    /// `destination` and object the intent's ClaimId in decimal. Only the intent's owner can add one.
    std::expected<ClaimId, IntentError> record_destination(PrincipalId user, ClaimId of_intent, ObjectId destination,
                                                           Instant at) {
        const Claim* intent = find(of_intent);
        if (intent == nullptr || intent->predicate != "intent") {
            return std::unexpected(IntentError::UnknownIntent);
        }
        if (user.v == 0 || intent->owner != user) {
            return std::unexpected(IntentError::NotOwner);
        }
        if (at < records_.back().recorded_at) {
            return std::unexpected(IntentError::TimeWentBackwards);
        }
        Claim c{};
        c.id = ClaimId{records_.size() + 1};
        c.subject = destination;
        c.predicate = "intent.destination";
        c.object = std::to_string(of_intent.v);
        c.valid_from = at;
        c.recorded_at = at;
        c.status = EpistemicStatus::UserAsserted;
        c.owner = user;
        records_.push_back(std::move(c));
        return records_.back().id;
    }

    /// The intent with this id, or nullptr.
    [[nodiscard]] const Claim* find(ClaimId id) const noexcept {
        if (id.v == 0 || id.v > records_.size()) {
            return nullptr;
        }
        return &records_[id.v - 1];
    }

    [[nodiscard]] std::size_t size() const noexcept { return records_.size(); }

private:
    std::deque<Claim> records_;  ///< deque: push_back never moves earlier records.
};

}  // namespace aios::core
