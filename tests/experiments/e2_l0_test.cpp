// E2: with every judge replaced by an L0 stub, each scenario either completes or asks the user.
// No scenario gets stuck, fails silently, or acts without the Governor.

#include <array>
#include <cstdint>
#include <random>

#include <doctest/doctest.h>

#include "../support/assembled.hpp"
#include "aios/planning/ask_user.hpp"
#include "aios/planning/rule_planner.hpp"
#include "aios/sim/goal_runner.hpp"

using namespace aios;

namespace {

constexpr core::PrincipalId kUser{1};

planning::RuleTable rules(core::ContentStore& content) {
    planning::RuleTable t;
    t.add({"archive",
           {{core::Operation::Read, "object.read", {}},
            {core::Operation::Write, "object.write", content.put("[archived]")}}});
    t.add({"delete", {{core::Operation::Delete, "object.delete", {}}}});
    t.add({"mail", {{core::Operation::Send, "mail.send", content.put("report")}}});
    return t;
}

core::Claim intent(std::uint64_t id, std::uint64_t target, const char* verb) {
    core::Claim c{};
    c.id = core::ClaimId{id};
    c.subject = core::ObjectId{target};
    c.predicate = "intent";
    c.object = verb;
    c.status = core::EpistemicStatus::UserAsserted;
    c.owner = kUser;
    return c;
}

}  // namespace

TEST_CASE("E2: every scenario completes or asks the user, with L0 judges only") {
    constexpr std::uint64_t kSeed = 0xA105'0002;
    constexpr int kScenarios = 500;
    std::mt19937_64 rng{kSeed};
    constexpr std::array kVerbs{"archive", "delete", "mail", "summarise"};
    constexpr std::array kRights{core::Rights::Read | core::Rights::Write, core::Rights::Delete, core::Rights::Read,
                                 core::Rights::Send, core::Rights::Read | core::Rights::Write | core::Rights::Delete};

    int completed = 0;
    int asked = 0;
    for (int s = 0; s < kScenarios; ++s) {
        sim::ObjectStore store;
        const core::ObjectId target{1 + rng() % 4};
        if (rng() % 5 != 0) {  // sometimes the object does not exist
            store.put(target, "content");
        }
        const auto before = store.digest();
        sim::Outbox outbox;
        core::AuditLog log;
        const auto contracts = core::ContractRegistry::builtin();
        core::CapTable table;
        core::Governor gov{core::Policy{}, contracts, table, log};
        sim::Executor executor{store, outbox, gov};

        const char* verb = kVerbs.at(rng() % kVerbs.size());
        const core::Rights rights = kRights.at(rng() % kRights.size());
        core::CapSet caps;
        caps.add(*table.mint_root(kUser, target, rights));

        planning::RulePlanner planner{core::JudgeId{1}, core::GoalId{1}, rules(store.content())};
        planning::AskUserJudge ask{core::JudgeId{2}};
        core::Goal goal{core::GoalId{1}, kUser};
        const core::ContextView view = test::assembled({intent(1, target.v, verb)});
        const auto result = sim::run_goal(goal, planner, ask, view, gov, executor, caps, core::Budget{1'000'000, 0, 0});

        CAPTURE(s);
        CAPTURE(verb);
        switch (result.outcome) {
            case sim::Outcome::Completed:
                ++completed;
                CHECK(goal.state() == core::GoalState::Completed);
                CHECK_FALSE(result.question.has_value());
                break;
            case sim::Outcome::AskedUser:
                ++asked;
                CHECK(result.question.has_value());
                CHECK_FALSE(result.question->text.empty());
                CHECK_FALSE(core::is_terminal(goal.state()));  // the user can still decide
                break;
        }
        // Nothing goes out without the user: mail.send always needs approval under the default policy.
        CHECK(outbox.sent().empty());
        // A Step that did not complete left the store as it was, or the run completed.
        if (result.outcome == sim::Outcome::AskedUser && result.steps_committed == 0) {
            CHECK(store.digest() == before);
        }
        // Every Governor decision was audited, and the chain verifies.
        CHECK(log.verify());
    }
    // Both outcomes occur, so the experiment exercises both paths.
    CHECK(completed > 0);
    CHECK(asked > 0);
    MESSAGE("E2: " << completed << " completed, " << asked << " asked the user");
}

TEST_CASE("E2 liveness: an intent with a rule and enough authority always completes") {
    sim::ObjectStore store;
    store.put(core::ObjectId{1}, "content");
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, gov};
    core::CapSet caps;
    caps.add(*table.mint_root(kUser, core::ObjectId{1}, core::Rights::Read | core::Rights::Write));
    planning::RulePlanner planner{core::JudgeId{1}, core::GoalId{1}, rules(store.content())};
    planning::AskUserJudge ask{core::JudgeId{2}};
    core::Goal goal{core::GoalId{1}, kUser};
    const auto result = sim::run_goal(goal, planner, ask, test::assembled({intent(1, 1, "archive")}), gov, executor,
                                      caps, core::Budget{1'000'000, 0, 0});
    CHECK(result.outcome == sim::Outcome::Completed);
    CHECK(result.steps_committed == 2);
    CHECK(store.get(core::ObjectId{1}) == "[archived]");
}

TEST_CASE("E2: an approval request resumes and completes once the user approves") {
    sim::ObjectStore store;
    store.put(core::ObjectId{1}, "report");
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, gov};
    core::CapSet caps;
    caps.add(*table.mint_root(kUser, core::ObjectId{1}, core::Rights::Send));
    planning::RulePlanner planner{core::JudgeId{1}, core::GoalId{1}, rules(store.content())};
    planning::AskUserJudge ask{core::JudgeId{2}};
    core::Goal goal{core::GoalId{1}, kUser};
    const core::ContextView view = test::assembled({intent(1, 1, "mail")});
    const core::Budget budget{1'000'000, 0, 0};

    auto first = sim::run_goal(goal, planner, ask, view, gov, executor, caps, budget);
    REQUIRE(first.outcome == sim::Outcome::AskedUser);
    REQUIRE(goal.state() == core::GoalState::AwaitingApproval);
    CHECK(outbox.sent().empty());

    auto second = sim::run_goal(goal, planner, ask, view, gov, executor, caps, budget, kUser);
    CHECK(second.outcome == sim::Outcome::Completed);
    CHECK(outbox.sent().size() == 1);
    CHECK(log.entries().back().verdict == core::Verdict::Approved);
}

TEST_CASE("E2: a goal denied for missing authority recovers once the user grants it") {
    sim::ObjectStore store;
    store.put(core::ObjectId{1}, "content");
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, gov};
    core::CapSet caps;
    caps.add(*table.mint_root(kUser, core::ObjectId{1}, core::Rights::Read));
    planning::RulePlanner planner{core::JudgeId{1}, core::GoalId{1}, rules(store.content())};
    planning::AskUserJudge ask{core::JudgeId{2}};
    core::Goal goal{core::GoalId{1}, kUser};
    const core::ContextView view = test::assembled({intent(1, 1, "archive")});
    const core::Budget budget{1'000'000, 0, 0};

    REQUIRE(sim::run_goal(goal, planner, ask, view, gov, executor, caps, budget).outcome == sim::Outcome::AskedUser);
    REQUIRE(goal.state() == core::GoalState::Planned);
    caps.add(*table.mint_root(kUser, core::ObjectId{1}, core::Rights::Read | core::Rights::Write));
    CHECK(sim::run_goal(goal, planner, ask, view, gov, executor, caps, budget).outcome == sim::Outcome::Completed);
}

TEST_CASE("E2: a committed send is recorded, so a failed later Step cannot resend it") {
    sim::ObjectStore store;  // object 1 exists, object 2 does not: the second Step fails
    store.put(core::ObjectId{1}, "report");
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, gov};
    core::CapSet caps;
    caps.add(*table.mint_root(kUser, core::ObjectId{1}, core::Rights::Send));
    caps.add(*table.mint_root(kUser, core::ObjectId{2}, core::Rights::Delete));
    planning::RulePlanner planner{core::JudgeId{1}, core::GoalId{1}, rules(store.content())};
    planning::AskUserJudge ask{core::JudgeId{2}};
    core::Goal goal{core::GoalId{1}, kUser};
    const core::ContextView view = test::assembled({intent(1, 1, "mail"), intent(2, 2, "delete")});
    const core::Budget budget{1'000'000, 0, 0};

    const auto r = sim::run_goal(goal, planner, ask, view, gov, executor, caps, budget, kUser);
    REQUIRE(r.outcome == sim::Outcome::AskedUser);
    CHECK(outbox.sent().size() == 1);
    CHECK(goal.unacknowledged().size() == 1);
    // A retry cannot authorise the goal again until the send is resolved.
    REQUIRE(goal.apply(core::GoalEvent::Plan));
    CHECK(sim::run_goal(goal, planner, ask, view, gov, executor, caps, budget, kUser).outcome ==
          sim::Outcome::AskedUser);
    CHECK(outbox.sent().size() == 1);
}
