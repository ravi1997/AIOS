#include <doctest/doctest.h>

#include "aios/sim/judges.hpp"

using namespace aios;

TEST_CASE("L0 stale archiver proposes one write per stale claim and justifies it") {
    core::Claim stale{};
    stale.id = core::ClaimId{5};
    stale.subject = core::ObjectId{9};
    stale.predicate = "status";
    stale.object = "stale";
    core::Claim fresh = stale;
    fresh.id = core::ClaimId{6};
    fresh.object = "fresh";

    core::ContentStore content;
    sim::StaleArchiverJudge judge{core::JudgeId{1}, core::StepId{1}, content};
    auto p = judge.judge(core::ContextView({stale, fresh}, {}), core::Budget{100, 0, 0});
    REQUIRE(p.has_value());
    REQUIRE(p->value.effects.size() == 1);
    CHECK(p->value.effects[0].target == core::ObjectId{9});
    CHECK(p->justification == std::vector<core::ClaimId>{core::ClaimId{5}});
}

TEST_CASE("judges respect their budget") {
    core::ContentStore content;
    sim::StaleArchiverJudge judge{core::JudgeId{1}, core::StepId{1}, content};
    auto p = judge.judge(core::ContextView({}, {}), core::Budget{1, 0, 0});
    REQUIRE_FALSE(p.has_value());
    CHECK(p.error().code == core::JudgeErrorCode::OverBudget);
}
