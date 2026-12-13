#include "aios/nn/shadow.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <span>

#include <doctest/doctest.h>

using namespace aios;
using nn::ShadowError;

namespace {

constexpr core::ObjectId kKnob{7};

// Score is 1 when the value is within 0.1 of the sample's target, else 0.
double near(float v, const float& target) {
    return std::fabs(v - target) <= 0.1F ? 1.0 : 0.0;
}

core::ContentStore& content() {
    static core::ContentStore store;
    return store;
}

nn::GovernedTunable<float> knob() {
    return {nn::Tunable<float>{"k", 0.0F, 1.0F, 0.5F, "near"}, kKnob, content()};
}

}  // namespace

TEST_CASE("a candidate outside the bounds cannot be shadowed") {
    const auto t = knob();
    CHECK(nn::Shadow<float, float>::start(t, 1.5F, near).error() == ShadowError::CandidateOutOfBounds);
    CHECK(nn::Shadow<float, float>::start(t, std::numeric_limits<float>::quiet_NaN(), near).error() ==
          ShadowError::CandidateOutOfBounds);
}

TEST_CASE("shadowing scores both values and changes nothing") {
    const auto t = knob();
    auto s = nn::Shadow<float, float>::start(t, 0.2F, near);
    REQUIRE(s.has_value());
    for (const float target : {0.2F, 0.2F, 0.5F}) {
        REQUIRE(s->observe(target).has_value());
    }
    CHECK(s->samples() == 3);
    CHECK(s->active_mean() == doctest::Approx(1.0 / 3.0));
    CHECK(s->candidate_mean() == doctest::Approx(2.0 / 3.0));
    CHECK(t.tunable().value() == 0.5F);
}

TEST_CASE("a proposal needs enough samples and a real improvement") {
    const auto t = knob();
    auto s = nn::Shadow<float, float>::start(t, 0.2F, near);
    REQUIRE(s.has_value());
    REQUIRE(s->observe(0.2F).has_value());
    CHECK(s->propose(2, 0.0, core::StepId{1}, core::JudgeId{1}, {}).error() == ShadowError::NotEnoughSamples);
    REQUIRE(s->observe(0.5F).has_value());
    CHECK(s->propose(2, 0.0, core::StepId{1}, core::JudgeId{1}, {}).error() == ShadowError::NoImprovement);
    REQUIRE(s->observe(0.2F).has_value());
    CHECK(s->propose(2, 0.5, core::StepId{1}, core::JudgeId{1}, {}).error() == ShadowError::NoImprovement);
    auto p = s->propose(2, 0.1, core::StepId{1}, core::JudgeId{1}, {});
    REQUIRE(p.has_value());
    CHECK(content().get(p->value.effects.front().payload) == "0.2");
}

TEST_CASE("a non-finite score is refused and not counted") {
    const auto t = knob();
    auto s = nn::Shadow<float, float>::start(t, 0.2F, [](float, const float& x) { return x > 0 ? 1.0 : std::nan(""); });
    REQUIRE(s.has_value());
    CHECK(s->observe(-1.0F).error() == ShadowError::NonFiniteScore);
    CHECK(s->samples() == 0);
}

TEST_CASE("grid search stays in bounds and keeps the default unless something is strictly better") {
    const auto t = knob();
    const std::array<float, 3> targets{0.0F, 0.0F, 0.05F};
    auto best = nn::grid_search<float, float>(t.tunable(), std::span<const float>(targets), near, 10);
    REQUIRE(best.has_value());
    CHECK(*best >= 0.0F);
    CHECK(*best <= 0.1F);

    // A metric that always prefers bigger values ends at hi, never past it.
    auto bigger = nn::grid_search<float, float>(
        t.tunable(), std::span<const float>(targets), [](float v, const float&) { return static_cast<double>(v) * 10; },
        7);
    REQUIRE(bigger.has_value());
    CHECK(*bigger == 1.0F);

    // A flat metric keeps the default.
    auto flat = nn::grid_search<float, float>(
        t.tunable(), std::span<const float>(targets), [](float, const float&) { return 1.0; }, 10);
    REQUIRE(flat.has_value());
    CHECK(*flat == 0.5F);
    CHECK(nn::grid_search<float, float>(t.tunable(), std::span<const float>{}, near, 10).error() ==
          ShadowError::NotEnoughSamples);
}

TEST_CASE("a shadow goes stale when the tunable changes underneath it") {
    const core::ContractRegistry contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::AuditLog log;
    core::Governor gov{core::Policy{}, contracts, table, log};
    auto t = knob();
    auto s = nn::Shadow<float, float>::start(t, 0.2F, near);
    REQUIRE(s.has_value());
    REQUIRE(s->observe(0.2F).has_value());

    auto p = t.propose(0.9F, core::StepId{1}, core::JudgeId{1}, {});
    REQUIRE(p.has_value());
    core::CapSet caps;
    const auto cap = table.mint_root(core::PrincipalId{1}, kKnob, core::Rights::Write);
    REQUIRE(cap.has_value());
    caps.add(*cap);  // NOLINT(bugprone-unchecked-optional-access): checked by REQUIRE above
    auto auth = gov.authorize(*p, caps, core::Budget{1'000'000, 1'000'000, 1'000'000});
    REQUIRE(auth.has_value());
    REQUIRE(t.commit(gov, *auth, nn::ChangeMeta{}).has_value());
    CHECK(s->propose(1, 0.0, core::StepId{2}, core::JudgeId{1}, {}).error() == ShadowError::Stale);
}
