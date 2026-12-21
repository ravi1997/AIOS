#include "aios/sim/plan_runner.hpp"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"

using namespace aios::core;
using namespace aios::services;
using aios::sim::PlanRunner;
using RunError = PlanRunner::RunError;

// An apply callback could otherwise replace the runner it is running inside.
static_assert(!std::is_copy_assignable_v<PlanRunner> && !std::is_move_assignable_v<PlanRunner>);
static_assert(!std::is_copy_constructible_v<PlanRunner> && !std::is_move_constructible_v<PlanRunner>);

namespace {

constexpr ObjectId kScope{7};
constexpr PrincipalId kUser{1};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};
constexpr GoalId kGoal{5};

struct Host {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(KnowledgeService::register_contracts(r));
        return r;
    }();
    CapTable table;
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    CapSet caps = [this] {
        CapSet set;
        set.add(*table.mint_root(kUser, kScope, Rights::Read | Rights::Write | Rights::Create));
        return set;
    }();

    /// A Step asserting Claim `id` into kScope: Reversible, so the default policy allows it.
    static StepSpec assert_step(std::uint64_t step, std::uint64_t id) {
        return StepSpec{StepId{step},
                        StepName{"assert"},
                        {Effect{Operation::Create, kScope, ContentRef::of(KnowledgeService::payload_for(ClaimId{id})),
                                Reversibility::Reversible, kTrusted, "knowledge.assert"}},
                        Budget{1, 0, 0}};
    }

    /// A Step restoring a retracted Claim: Compensable, so the default policy asks the user.
    static StepSpec restore_step(std::uint64_t step, std::uint64_t target, std::uint64_t new_id) {
        return StepSpec{StepId{step},
                        StepName{"restore"},
                        {Effect{Operation::Write, kScope,
                                ContentRef::of(KnowledgeService::restore_payload(ClaimId{target}, ClaimId{new_id})),
                                Reversibility::Compensable, kTrusted, "knowledge.restore"}},
                        Budget{1, 0, 0}};
    }

    PlanRunner runner() { return PlanRunner{gov, contracts, caps, kPlenty}; }
};

Proposal<Plan> proposed(Plan plan, Label label = kTrusted) {
    return Proposal<Plan>{std::move(plan), {}, {}, label, {}, JudgeId{1}};
}

}  // namespace

TEST_CASE("the runner applies a Plan's Steps in topological order, each audited on its own") {
    Host h;
    // Step 0 must wait for Step 2, and Step 1 for Step 0.
    Plan plan{kGoal, {Host::assert_step(10, 1), Host::assert_step(11, 2), Host::assert_step(12, 3)}, {{2, 0}, {0, 1}}};
    PlanRunner run = h.runner();
    CHECK(run.run_next(std::nullopt, [](const auto&, std::size_t) { return true; }).error() == RunError::NothingToRun);
    REQUIRE(run.start(proposed(plan)).has_value());
    CHECK(run.pending() == std::vector<std::size_t>{2, 0, 1});
    CHECK(run.next_step() == StepId{12});

    std::vector<std::size_t> applied;
    const std::size_t audited = h.audit.entries().size();
    while (run.next_index().has_value()) {
        REQUIRE(run.run_next(std::nullopt,
                             [&](const Authorized<StepSpec>& step, std::size_t index) {
                                 CHECK(step.value().id == plan.steps[index].id);
                                 applied.push_back(index);
                                 return true;
                             })
                    .has_value());
    }
    CHECK(applied == std::vector<std::size_t>{2, 0, 1});
    CHECK(h.audit.entries().size() == audited + 3);
    CHECK(run.done());
    CHECK(run.pending().empty());
    CHECK_FALSE(run.next_step().has_value());
}

TEST_CASE("a Step that needs approval waits for exactly its own; a denial changes nothing") {
    Host h;
    PlanRunner run = h.runner();
    REQUIRE(run.start(proposed(Plan{kGoal, {Host::restore_step(20, 1, 2)}, {}})).has_value());
    int calls = 0;
    const auto count = [&](const auto&, std::size_t) {
        ++calls;
        return true;
    };
    CHECK(run.run_next(std::nullopt, count).error() == RunError::Denied);
    REQUIRE(run.denial().has_value());
    CHECK(run.denial()->reason == DenialReason::NeedsApproval);
    const std::size_t audited = h.audit.entries().size();
    CHECK(run.run_next(UserApproval{StepId{21}, kUser}, count).error() == RunError::WrongApproval);
    CHECK(run.run_next(UserApproval{StepId{20}, kUser, kGoal}, count).error() == RunError::WrongApproval);
    CHECK(h.audit.entries().size() == audited);  // refused before the Governor
    CHECK(calls == 0);
    CHECK(run.next_step() == StepId{20});

    REQUIRE(run.run_next(UserApproval{StepId{20}, kUser}, count).has_value());
    CHECK(calls == 1);
    CHECK_FALSE(run.denial().has_value());
    CHECK(h.audit.entries().back().approved_by == std::optional<PrincipalId>{kUser});
    CHECK(run.done());
}

TEST_CASE("the Plan's label reaches the Governor with every Step") {
    Host h;
    PlanRunner run = h.runner();
    // Asserting needs no approval when trusted; a tainted Plan makes the Governor ask.
    REQUIRE(run.start(proposed(Plan{kGoal, {Host::assert_step(30, 1)}, {}}, kUntrusted)).has_value());
    CHECK(run.run_next(std::nullopt, [](const auto&, std::size_t) { return true; }).error() == RunError::Denied);
    CHECK(run.denial()->reason == DenialReason::NeedsApproval);
    REQUIRE(run.run_next(UserApproval{StepId{30}, kUser}, [](const auto&, std::size_t) { return true; }).has_value());
}

TEST_CASE("the run stops at the first Step apply refuses and reports what was not applied") {
    Host h;
    PlanRunner run = h.runner();
    REQUIRE(run.start(proposed(Plan{kGoal, {Host::assert_step(40, 1), Host::assert_step(41, 2)}, {}})).has_value());
    CHECK(run.run_next(std::nullopt, [](const auto&, std::size_t) { return false; }).error() == RunError::Refused);
    CHECK(run.stopped());
    CHECK_FALSE(run.done());
    CHECK(run.pending() == std::vector<std::size_t>{0, 1});
    CHECK_FALSE(run.next_step().has_value());
    CHECK(run.run_next(std::nullopt, [](const auto&, std::size_t) { return true; }).error() == RunError::NothingToRun);

    // A new Plan starts afresh.
    REQUIRE(run.start(proposed(Plan{kGoal, {Host::assert_step(42, 3)}, {}})).has_value());
    CHECK_FALSE(run.stopped());
    REQUIRE(run.run_next(std::nullopt, [](const auto&, std::size_t) { return true; }).has_value());
    CHECK(run.done());
}

TEST_CASE("a Plan with no order is refused at start") {
    Host h;
    PlanRunner run = h.runner();
    CHECK(run.start(proposed(Plan{kGoal, {Host::assert_step(50, 1), Host::assert_step(51, 2)}, {{0, 1}, {1, 0}}}))
              .error() == PlanRunner::StartError::Malformed);
    CHECK(run.start(proposed(Plan{kGoal, {Host::assert_step(52, 1), Host::assert_step(52, 2)}, {}})).error() ==
          PlanRunner::StartError::Malformed);
    CHECK_FALSE(run.next_step().has_value());
    // An empty Plan is trivially done.
    REQUIRE(run.start(proposed(Plan{kGoal, {}, {}})).has_value());
    CHECK(run.done());
}

TEST_CASE("a Plan the Governor's whole-Plan check would deny is refused at start") {
    Host h;
    Plan big{kGoal, {}, {}};
    for (std::uint64_t i = 0; i <= kMaxPlanSteps; ++i) {
        big.steps.push_back(Host::assert_step(100 + i, 100 + i));
    }
    PlanRunner run = h.runner();
    CHECK(run.start(proposed(big)).error() == PlanRunner::StartError::Malformed);
    big.steps.pop_back();
    CHECK(run.start(proposed(big)).has_value());  // exactly kMaxPlanSteps is fine

    // The budget is for the whole Plan, counted as the Governor counts it: each assert Step
    // declares 1 and its contract costs 1, so three Steps need 6.
    const auto ok = [](const auto&, std::size_t) { return true; };
    Plan three{kGoal, {Host::assert_step(60, 1), Host::assert_step(61, 2), Host::assert_step(62, 3)}, {}};
    PlanRunner short_by_one{h.gov, h.contracts, h.caps, Budget{5, 0, 0}};
    int applied = 0;
    CHECK(short_by_one.start(proposed(three)).error() == PlanRunner::StartError::OverBudget);
    CHECK(short_by_one.run_next(std::nullopt, [&](const auto&, std::size_t) { return ++applied > 0; }).error() ==
          RunError::NothingToRun);
    CHECK(applied == 0);
    PlanRunner exact{h.gov, h.contracts, h.caps, Budget{6, 0, 0}};
    REQUIRE(exact.start(proposed(three)).has_value());
    for (int i = 0; i < 3; ++i) {
        REQUIRE(exact.run_next(std::nullopt, ok).has_value());  // 6, then 4, then 2 left
    }
    CHECK(exact.done());

    // An overflowing cost and an unknown contract are refused before anything runs.
    StepSpec huge = Host::assert_step(70, 1);
    huge.budget = Budget{UINT64_MAX, 0, 0};
    PlanRunner wide{h.gov, h.contracts, h.caps, Budget{UINT64_MAX, 0, 0}};
    CHECK(wide.start(proposed(Plan{kGoal, {huge}, {}})).error() == PlanRunner::StartError::OverBudget);
    StepSpec unknown = Host::assert_step(71, 2);
    unknown.effects[0].contract = ContractId{"no.such.contract"};
    CHECK(h.runner().start(proposed(Plan{kGoal, {Host::assert_step(72, 3), unknown}, {}})).error() ==
          PlanRunner::StartError::Malformed);
}

TEST_CASE("apply cannot re-enter the runner, and a throwing apply stops the run") {
    Host h;
    PlanRunner run = h.runner();
    REQUIRE(run.start(proposed(Plan{kGoal, {Host::assert_step(80, 1), Host::assert_step(81, 2)}, {}})).has_value());
    REQUIRE(run.run_next(std::nullopt,
                         [&](const auto&, std::size_t) {
                             CHECK(run.start(proposed(Plan{kGoal, {}, {}})).error() == PlanRunner::StartError::Busy);
                             CHECK(run.run_next(std::nullopt, [](const auto&, std::size_t) { return true; }).error() ==
                                   RunError::Busy);
                             return true;
                         })
                .has_value());
    CHECK(run.pending() == std::vector<std::size_t>{1});
    CHECK_THROWS_AS(run.run_next(std::nullopt, [](const auto&, std::size_t) -> bool { throw std::runtime_error{"x"}; }),
                    std::runtime_error);
    CHECK(run.stopped());
    CHECK(run.pending() == std::vector<std::size_t>{1});
    CHECK(run.run_next(std::nullopt, [](const auto&, std::size_t) { return true; }).error() == RunError::NothingToRun);
}

TEST_CASE("start prechecks the whole Plan with the Governor before any Step runs") {
    Host h;
    PlanRunner run = h.runner();
    // The second Step writes a scope the runner holds no capability on: refused at start.
    StepSpec elsewhere = Host::assert_step(91, 2);
    elsewhere.effects[0].target = ObjectId{8};
    int applied = 0;
    CHECK(run.start(proposed(Plan{kGoal, {Host::assert_step(90, 1), elsewhere}, {}})).error() ==
          PlanRunner::StartError::Denied);
    REQUIRE(run.denial().has_value());
    CHECK(run.denial()->reason == DenialReason::MissingCapability);
    CHECK(run.run_next(std::nullopt, [&](const auto&, std::size_t) { return ++applied > 0; }).error() ==
          RunError::NothingToRun);
    CHECK(applied == 0);

    // A pass is audited as Prechecked, one record per effect, before the Steps' own decisions.
    const std::size_t audited = h.audit.entries().size();
    REQUIRE(run.start(proposed(Plan{kGoal, {Host::assert_step(92, 3), Host::assert_step(93, 4)}, {}})).has_value());
    REQUIRE(h.audit.entries().size() == audited + 2);
    CHECK(h.audit.entries()[audited].verdict == Verdict::Prechecked);
    CHECK(h.audit.entries()[audited + 1].verdict == Verdict::Prechecked);
    CHECK_FALSE(run.denial().has_value());
}
