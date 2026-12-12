// M4.2: the Goal lifecycle from the design doc's interface specs (v0.2), checked exhaustively.

#include "aios/core/goal.hpp"

#include <array>
#include <optional>
#include <type_traits>
#include <utility>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"

using namespace aios::core;

namespace {

using S = GoalState;
using E = GoalEvent;

constexpr std::array kStates{S::Received,  S::Planned,   S::AwaitingApproval, S::Authorized, S::Executing,
                             S::Verifying, S::Completed, S::Replanning,       S::Paused,     S::Cancelled,
                             S::Failed};
constexpr std::array kEvents{E::Plan,   E::RequestApproval, E::Authorize, E::Start,  E::Finish, E::Verify,
                             E::Replan, E::Pause,           E::Resume,    E::Cancel, E::Fail};

constexpr bool terminal(S s) {
    return s == S::Completed || s == S::Cancelled || s == S::Failed;
}

/// The diagram, written out independently of the implementation.
std::optional<S> expected(S from, E e) {
    if (terminal(from)) {
        return std::nullopt;
    }
    switch (e) {
        case E::Cancel: return S::Cancelled;
        case E::Fail: return S::Failed;
        case E::Pause: return from == S::Paused ? std::nullopt : std::optional{S::Paused};
        case E::Resume: return std::nullopt;  // needs the paused-from state; see Goal
        default: break;
    }
    const std::array<std::pair<std::pair<S, E>, S>, 10> edges{{
        {{S::Received, E::Plan}, S::Planned},
        {{S::Replanning, E::Plan}, S::Planned},
        {{S::Planned, E::RequestApproval}, S::AwaitingApproval},
        {{S::Planned, E::Authorize}, S::Authorized},
        {{S::AwaitingApproval, E::Authorize}, S::Authorized},
        {{S::Authorized, E::Start}, S::Executing},
        {{S::Executing, E::Finish}, S::Verifying},
        {{S::Verifying, E::Verify}, S::Completed},
        {{S::Executing, E::Replan}, S::Replanning},
        {{S::Verifying, E::Replan}, S::Replanning},
    }};
    for (const auto& [key, to] : edges) {
        if (key.first == from && key.second == e) {
            return to;
        }
    }
    return std::nullopt;
}

struct Harness {
    AuditLog log;
    ContractRegistry contracts = ContractRegistry::builtin();
    CapTable table;
    Governor gov{Policy{}, contracts, table, log};

    Authorized<Plan> authorized(GoalId goal = GoalId{1}) {
        const auto cap = *table.mint_root(PrincipalId{1}, ObjectId{1}, Rights::Read);
        CapSet held;
        held.add(cap);
        const Effect read{Operation::Read, ObjectId{1}, "", Reversibility::Pure, kTrusted, "object.read"};
        const Proposal<Plan> p{
            Plan{goal, {StepSpec{StepId{1}, "r", {read}, Budget{}}}, {}}, {}, {}, kTrusted, {}, JudgeId{1}};
        return *gov.authorize(p, held, Budget{1'000'000, 0, 0});
    }
};

}  // namespace

TEST_CASE("every (state, event) pair matches the lifecycle diagram") {
    int checked = 0;
    for (const S from : kStates) {
        for (const E e : kEvents) {
            CAPTURE(static_cast<int>(from));
            CAPTURE(static_cast<int>(e));
            CHECK(next(from, e) == expected(from, e));
            ++checked;
        }
    }
    CHECK(checked == 121);
}

TEST_CASE("the only way into Executing is through Authorized") {
    for (const S from : kStates) {
        for (const E e : kEvents) {
            if (next(from, e) == S::Executing) {
                CHECK(from == S::Authorized);
            }
        }
    }
}

TEST_CASE("a Goal reaches Authorized only with the Governor's Authorized token") {
    Harness h;
    Goal g{GoalId{1}, PrincipalId{1}};
    CHECK(g.state() == S::Received);
    CHECK(g.apply(E::Plan));
    // The Authorize event cannot be applied directly; it carries no authority.
    CHECK_FALSE(g.apply(E::Authorize));
    CHECK(g.state() == S::Planned);

    const auto a = h.authorized();
    CHECK(g.authorize(a));
    CHECK(g.state() == S::Authorized);
    CHECK(g.authorization() == a.audit());
    CHECK(g.apply(E::Start));
    CHECK(g.apply(E::Finish));
    CHECK(g.apply(E::Verify));
    CHECK(g.state() == S::Completed);
    CHECK_FALSE(g.apply(E::Cancel));  // terminal
}

TEST_CASE("replanning drops the old authorisation") {
    Harness h;
    Goal g{GoalId{1}, PrincipalId{1}};
    REQUIRE(g.apply(E::Plan));
    REQUIRE(g.authorize(h.authorized()));
    REQUIRE(g.apply(E::Start));
    REQUIRE(g.apply(E::Replan));
    CHECK_FALSE(g.authorization().has_value());
    REQUIRE(g.apply(E::Plan));
    CHECK_FALSE(g.apply(E::Start));  // must be authorised again from scratch
}

TEST_CASE("a Step token or another Goal's plan cannot authorise a Goal") {
    Harness h;
    Goal g{GoalId{1}, PrincipalId{1}};
    REQUIRE(g.apply(E::Plan));
    static_assert(!std::is_invocable_v<decltype(&Goal::authorize), Goal&, const Authorized<StepSpec>&>);
    CHECK_FALSE(g.authorize(h.authorized(GoalId{2})));
    CHECK(g.state() == S::Planned);
}

TEST_CASE("a token from before a replan cannot authorise the new plan") {
    Harness h;
    Goal g{GoalId{1}, PrincipalId{1}};
    REQUIRE(g.apply(E::Plan));
    const auto old = h.authorized();
    REQUIRE(g.authorize(old));
    REQUIRE(g.apply(E::Start));
    REQUIRE(g.apply(E::Replan));
    REQUIRE(g.apply(E::Plan));
    CHECK_FALSE(g.authorize(old));  // spent
    CHECK(g.state() == S::Planned);
    CHECK(g.authorize(h.authorized()));  // a fresh Governor decision works
}

TEST_CASE("an unaudited token cannot authorise a Goal") {
    struct FailingSink final : AuditSink {
        bool write(std::span<const AuditRecord> /*records*/) noexcept override { return false; }
    } sink;
    AuditLog log{sink};
    const auto contracts = ContractRegistry::builtin();
    CapTable table;
    Governor gov{Policy{}, contracts, table, log};
    CapSet held;
    held.add(*table.mint_root(PrincipalId{1}, ObjectId{1}, Rights::Read));
    const Effect read{Operation::Read, ObjectId{1}, "", Reversibility::Pure, kTrusted, "object.read"};
    const Proposal<Plan> p{
        Plan{GoalId{1}, {StepSpec{StepId{1}, "r", {read}, Budget{}}}, {}}, {}, {}, kTrusted, {}, JudgeId{1}};
    const auto unaudited = gov.authorize(p, held, Budget{1'000'000, 0, 0});  // reads pass, unaudited
    REQUIRE(unaudited.has_value());
    REQUIRE(unaudited->audit().v == 0);

    Goal g{GoalId{1}, PrincipalId{1}};
    REQUIRE(g.apply(E::Plan));
    CHECK_FALSE(g.authorize(*unaudited));
}
TEST_CASE("pause resumes where it left off, except Executing resumes in Authorized") {
    Harness h;
    Goal g{GoalId{1}, PrincipalId{1}};
    REQUIRE(g.apply(E::Plan));
    REQUIRE(g.apply(E::RequestApproval));
    REQUIRE(g.apply(E::Pause));
    CHECK_FALSE(g.apply(E::Pause));
    REQUIRE(g.apply(E::Resume));
    CHECK(g.state() == S::AwaitingApproval);

    REQUIRE(g.authorize(h.authorized()));
    REQUIRE(g.apply(E::Start));
    REQUIRE(g.apply(E::Pause));
    REQUIRE(g.apply(E::Resume));
    CHECK(g.state() == S::Authorized);  // the Governor rechecks before executing again

    CHECK_FALSE(Goal{GoalId{2}, PrincipalId{1}}.apply(E::Resume));  // nothing to resume
}

TEST_CASE("a paused Goal can still be cancelled") {
    Goal g{GoalId{1}, PrincipalId{1}};
    REQUIRE(g.apply(E::Pause));
    CHECK(g.apply(E::Cancel));
    CHECK(g.state() == S::Cancelled);
    CHECK_FALSE(g.apply(E::Resume));
}
