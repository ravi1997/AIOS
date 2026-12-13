#include "aios/planning/intent_resolver.hpp"

#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <doctest/doctest.h>

using namespace aios;
using planning::Confirmation;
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
