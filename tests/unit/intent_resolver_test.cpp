#include "aios/planning/intent_resolver.hpp"

#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <doctest/doctest.h>

using namespace aios;
using planning::Confirmation;
using planning::GoalCommand;
using planning::IntentDraft;
using planning::Question;

namespace {

constexpr core::PrincipalId kUser{1};
constexpr core::JudgeId kParser{99};

/// A stand-in for the shell's name lookup (sim::NameIndex there): all objects with that name.
struct Names {
    std::multimap<std::string, core::ObjectId, std::less<>> names;
    [[nodiscard]] planning::NameLookup lookup() const {
        return [this](std::string_view name) {
            std::vector<core::ObjectId> out;
            const auto [lo, hi] = names.equal_range(name);
            for (auto it = lo; it != hi; ++it) {
                out.push_back(it->second);
            }
            return out;
        };
    }
};

IntentDraft draft(std::string verb, std::string object) {
    return IntentDraft{
        .verb = std::move(verb), .object = std::move(object), .about = {core::ClaimId{5}}, .suggested_by = kParser};
}

}  // namespace

TEST_CASE("a slot naming exactly one object becomes a confirmation for the user") {
    const Names n{{{"~/work/plan.md", core::ObjectId{10}}}};
    const auto r = planning::resolve(draft("read", "~/work/plan.md"), n.lookup());
    REQUIRE(std::holds_alternative<Confirmation>(r));
    const auto& c = std::get<Confirmation>(r);
    CHECK(c.verb == "read");
    CHECK(c.subject == core::ObjectId{10});
    CHECK(c.question.text == "Do you want me to read '~/work/plan.md' (object#10)?");
    CHECK(c.question.about == std::vector<core::ClaimId>{core::ClaimId{5}});
    CHECK(c.question.suggested_by == kParser);  // explain can show what the model suggested
}

TEST_CASE("no match or several matches become a clarifying question, never a guess") {
    const Names n{{{"notes", core::ObjectId{1}}, {"notes", core::ObjectId{2}}}};
    auto r = planning::resolve(draft("read", "budget.xlsx"), n.lookup());
    REQUIRE(std::holds_alternative<Question>(r));
    CHECK(std::get<Question>(r).text == "I found nothing named 'budget.xlsx'. Which object do you mean?");
    CHECK(std::get<Question>(r).suggested_by == kParser);

    r = planning::resolve(draft("read", "notes"), n.lookup());
    REQUIRE(std::holds_alternative<Question>(r));
    CHECK(std::get<Question>(r).text ==
          "Several objects are named 'notes' (object#1, object#2). Which one do you mean?");
    CHECK(std::get<Question>(r).about == std::vector<core::ClaimId>{core::ClaimId{5}});
}

TEST_CASE("a draft with no object or no verb asks instead of planning") {
    const Names n;
    auto r = planning::resolve(draft("read", ""), n.lookup());
    REQUIRE(std::holds_alternative<Question>(r));
    CHECK(std::get<Question>(r).text == "What should I read?");
    r = planning::resolve(draft("", "x"), n.lookup());
    REQUIRE(std::holds_alternative<Question>(r));
    CHECK(std::get<Question>(r).text == "What would you like me to do with 'x'?");
}

TEST_CASE("only the user's confirmation records the intent the planner trusts") {
    const Names n{{{"plan.md", core::ObjectId{10}}}};
    const auto r = planning::resolve(draft("read", "plan.md"), n.lookup());
    REQUIRE(std::holds_alternative<Confirmation>(r));
    core::IntentLog log;
    CHECK(log.size() == 0);  // resolving records nothing
    const auto id = planning::confirm(log, kUser, std::get<Confirmation>(r), core::Instant{3});
    REQUIRE(id.has_value());
    const core::Claim* c = log.find(*id);  // NOLINT(bugprone-unchecked-optional-access)
    REQUIRE(c != nullptr);
    CHECK(c->status == core::EpistemicStatus::UserAsserted);
    CHECK(c->owner == kUser);
    CHECK(c->subject == core::ObjectId{10});
    CHECK(c->object == "read");
}

TEST_CASE("a confirmation with a bad verb or no user is refused by the log") {
    const Confirmation bad{.subject = core::ObjectId{1}, .verb = "re ad", .question = {}};
    core::IntentLog log;
    CHECK(planning::confirm(log, kUser, bad, core::Instant{1}).error() == core::IntentError::EmptyVerb);
    const Confirmation ok{.subject = core::ObjectId{1}, .verb = "read", .question = {}};
    CHECK(planning::confirm(log, core::PrincipalId{0}, ok, core::Instant{1}).error() == core::IntentError::NoPrincipal);
}

TEST_CASE("a destination slot resolves too, and the confirmation records it for the planner") {
    const Names n{{{"scan.pdf", core::ObjectId{10}}, {"~/archive", core::ObjectId{20}}}};
    IntentDraft d = draft("move", "scan.pdf");
    d.destination = "~/archive";
    const auto r = planning::resolve(d, n.lookup());
    REQUIRE(std::holds_alternative<Confirmation>(r));
    const auto& c = std::get<Confirmation>(r);
    CHECK(c.destination == core::ObjectId{20});
    CHECK(c.question.text == "Do you want me to move 'scan.pdf' (object#10) into '~/archive' (object#20)?");

    core::IntentLog log;
    const auto id = planning::confirm(log, kUser, c, core::Instant{4});
    REQUIRE(id.has_value());
    REQUIRE(log.size() == 2);
    const core::Claim* dest = log.find(core::ClaimId{2});
    REQUIRE(dest != nullptr);
    CHECK(dest->predicate == "intent.destination");
    CHECK(dest->subject == core::ObjectId{20});
    CHECK(dest->object == std::to_string(id->v));  // NOLINT(bugprone-unchecked-optional-access)
}

TEST_CASE("an unknown or ambiguous destination asks, never guesses") {
    const Names n{{{"a", core::ObjectId{1}}, {"d", core::ObjectId{2}}, {"d", core::ObjectId{3}}}};
    IntentDraft d = draft("move", "a");
    d.destination = "nowhere";
    auto r = planning::resolve(d, n.lookup());
    REQUIRE(std::holds_alternative<Question>(r));
    CHECK(std::get<Question>(r).text == "I found nothing named 'nowhere'. Which object do you mean?");
    d.destination = "d";
    r = planning::resolve(d, n.lookup());
    REQUIRE(std::holds_alternative<Question>(r));
    CHECK(std::get<Question>(r).text == "Several objects are named 'd' (object#2, object#3). Which one do you mean?");
}

TEST_CASE("cancel with a goal id becomes a goal command, applied only to the owner's goal") {
    const Names n;
    IntentDraft d = draft("cancel", "");
    d.goal = 7;
    const auto r = planning::resolve(d, n.lookup());
    REQUIRE(std::holds_alternative<GoalCommand>(r));
    const auto& cmd = std::get<GoalCommand>(r);
    CHECK(cmd.kind == GoalCommand::Kind::Cancel);
    CHECK(cmd.goal == core::GoalId{7});
    CHECK(cmd.question.text == "Do you want me to cancel goal #7?");
    CHECK(cmd.question.suggested_by == kParser);

    core::Goal mine{core::GoalId{7}, kUser};
    core::Goal theirs{core::GoalId{7}, core::PrincipalId{2}};
    core::Goal other{core::GoalId{8}, kUser};
    CHECK(planning::apply(theirs, kUser, cmd).error() == planning::GoalCommandError::NotOwner);
    CHECK(theirs.state() == core::GoalState::Received);
    CHECK(planning::apply(other, kUser, cmd).error() == planning::GoalCommandError::WrongGoal);
    REQUIRE(planning::apply(mine, kUser, cmd).has_value());
    CHECK(mine.state() == core::GoalState::Cancelled);
    CHECK(planning::apply(mine, kUser, cmd).error() == planning::GoalCommandError::NotAllowed);  // already ended
}

TEST_CASE("a goal id with any verb but cancel is not a goal command") {
    const Names n{{{"x", core::ObjectId{1}}}};
    IntentDraft d = draft("read", "x");
    d.goal = 7;
    CHECK(std::holds_alternative<Confirmation>(planning::resolve(d, n.lookup())));
}
