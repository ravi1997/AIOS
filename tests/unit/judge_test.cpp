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

TEST_CASE("L0 stale archiver fills one Step and justifies only the writes it proposes") {
    std::vector<core::Claim> claims;
    for (std::uint64_t i = 1; i <= core::EffectSet::kCapacity + 3; ++i) {
        core::Claim c{};
        c.id = core::ClaimId{i};
        c.subject = core::ObjectId{i};
        c.predicate = "status";
        c.object = "stale";
        claims.push_back(c);
    }
    core::ContentStore content;
    sim::StaleArchiverJudge judge{core::JudgeId{1}, core::StepId{1}, content};
    auto p = judge.judge(core::ContextView(claims, {}), core::Budget{100, 0, 0});
    REQUIRE(p.has_value());
    CHECK(p->value.effects.size() == core::EffectSet::kCapacity);
    REQUIRE(p->justification.size() == core::EffectSet::kCapacity);
    CHECK(p->justification.back() == core::ClaimId{core::EffectSet::kCapacity});
}

TEST_CASE("judges respect their budget") {
    core::ContentStore content;
    sim::StaleArchiverJudge judge{core::JudgeId{1}, core::StepId{1}, content};
    auto p = judge.judge(core::ContextView({}, {}), core::Budget{1, 0, 0});
    REQUIRE_FALSE(p.has_value());
    CHECK(p.error().code == core::JudgeErrorCode::OverBudget);
}

TEST_CASE("M1.5c2b3b1: the stale archiver holds its replacement content only while it lives") {
    core::ContentStore content;
    {
        const sim::StaleArchiverJudge judge{core::JudgeId{1}, core::StepId{1}, content};
        CHECK(content.holds(core::ContentRef::of("[archived]")) == 1);
    }
    CHECK(content.size() == 0);
}
