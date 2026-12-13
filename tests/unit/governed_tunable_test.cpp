#include "aios/nn/governed_tunable.hpp"

#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <type_traits>

#include <doctest/doctest.h>

using namespace aios;
using nn::GovernedTunable;
using nn::TunableError;

namespace {

constexpr core::ObjectId kKnob{42};
constexpr core::ObjectId kOther{43};
constexpr core::PrincipalId kUser{1};
constexpr core::Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

struct Rig {
    core::ContractRegistry contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::AuditLog log;
    core::Governor gov{core::Policy{}, contracts, table, log};
    core::ContentStore content;
    GovernedTunable<float> knob{nn::Tunable<float>{"temperature", 0.0F, 2.0F, 1.0F, "accuracy"}, kKnob, content};

    core::CapSet caps(core::ObjectId target = kKnob, core::Rights r = core::Rights::Write) {
        core::CapSet set;
        const auto cap = table.mint_root(kUser, target, r);
        REQUIRE(cap.has_value());
        set.add(*cap);  // NOLINT(bugprone-unchecked-optional-access): checked by REQUIRE above
        return set;
    }
};

nn::ChangeMeta meta(std::uint64_t id) {
    return nn::ChangeMeta{.id = core::ClaimId{id},
                          .subject = kKnob,
                          .step = core::StepId{},
                          .owner = kUser,
                          .at = core::Instant{id},
                          .status = core::EpistemicStatus::Derived,
                          .confidence = std::nullopt,
                          .label = core::kTrusted};
}

}  // namespace

TEST_CASE("a change is a one-effect tunable.set Step on the tunable's object") {
    const Rig rig;
    auto p = rig.knob.propose(0.5F, core::StepId{7}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE(p.has_value());
    REQUIRE(p->value.effects.size() == 1);
    const auto& e = p->value.effects.front();
    CHECK(e.op == core::Operation::Write);
    CHECK(e.target == kKnob);
    CHECK(e.contract == core::ContractId{"tunable.set"});
    CHECK(rig.content.get(e.payload) == "0.5");
    CHECK(p->value.id == core::StepId{7});
    CHECK(p->judge == core::JudgeId{3});
    CHECK(rig.knob.tunable().value() == 1.0F);  // proposing changes nothing
}

TEST_CASE("a tunable whose name cannot name a Step is refused before it reaches the Governor") {
    // "tunable.set:" + name must fit a core::StepName; it is refused, never truncated.
    const std::string name(core::StepName::kMaxSize, 'n');
    core::ContentStore content;
    const GovernedTunable<float> knob{nn::Tunable<float>{name, 0.0F, 2.0F, 1.0F, "accuracy"}, kKnob, content};
    const auto p = knob.propose(0.5F, core::StepId{7}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE_FALSE(p.has_value());
    CHECK(p.error() == TunableError::NameTooLong);
    CHECK(knob.tunable().value() == 1.0F);
}

TEST_CASE("out-of-bounds and NaN values are refused before they reach the Governor") {
    const Rig rig;
    CHECK(rig.knob.propose(3.0F, core::StepId{1}, core::JudgeId{1}, {}).error() == TunableError::OutOfBounds);
    CHECK(rig.knob.propose(std::numeric_limits<float>::quiet_NaN(), core::StepId{1}, core::JudgeId{1}, {}).error() ==
          TunableError::NotANumber);
    CHECK(rig.log.entries().empty());
}

TEST_CASE("an authorised change commits, is audited, and records a change Claim") {
    Rig rig;
    auto p = rig.knob.propose(0.25F, core::StepId{7}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE(p.has_value());
    auto auth = rig.gov.authorize(*p, rig.caps(), kPlenty);
    REQUIRE(auth.has_value());
    const auto audited = rig.log.entries().size();
    CHECK(audited == 1);

    auto claim = rig.knob.commit(rig.gov, *auth, meta(1));
    REQUIRE(claim.has_value());
    CHECK(rig.knob.tunable().value() == 0.25F);
    CHECK(claim->predicate == "tunable:temperature");
    CHECK(claim->object == "0.25");
    CHECK(claim->provenance.step == core::StepId{7});  // the authorised Step, whatever meta says
    REQUIRE(rig.knob.tunable().history().size() == 1);
    CHECK(rig.knob.tunable().history().front().id == core::ClaimId{1});
}

TEST_CASE("without a Write capability on the tunable the Governor denies and nothing changes") {
    Rig rig;
    auto p = rig.knob.propose(0.25F, core::StepId{7}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE(p.has_value());
    CHECK_FALSE(rig.gov.authorize(*p, rig.caps(kOther), kPlenty).has_value());
    CHECK_FALSE(rig.gov.authorize(*p, rig.caps(kKnob, core::Rights::Read), kPlenty).has_value());
    CHECK(rig.log.entries().size() == 2);  // denials are audited
    CHECK(rig.knob.tunable().value() == 1.0F);
}

TEST_CASE("revoking the capability after authorisation stops the commit") {
    Rig rig;
    auto p = rig.knob.propose(0.25F, core::StepId{7}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE(p.has_value());
    auto caps = rig.caps();
    auto auth = rig.gov.authorize(*p, caps, kPlenty);
    REQUIRE(auth.has_value());
    rig.table.revoke(caps.caps().front().id);
    CHECK(rig.knob.commit(rig.gov, *auth, meta(1)).error() == TunableError::Revoked);
    CHECK(rig.knob.tunable().value() == 1.0F);
    CHECK(rig.knob.tunable().history().empty());
    CHECK(rig.log.entries().size() == 2);  // the abort is audited
}

TEST_CASE("an authorised Step for another object or contract cannot set the tunable") {
    Rig rig;
    core::StepSpec spec{core::StepId{9},
                        "write",
                        {core::Effect{core::Operation::Write, kOther, core::ContentRef::of("0.5"),
                                      core::Reversibility::Reversible, core::kTrusted, "tunable.set"}},
                        core::Budget{10, 0, 0}};
    auto auth = rig.gov.authorize(core::Proposal<core::StepSpec>{spec, {}, {}, core::kTrusted, {}, core::JudgeId{1}},
                                  rig.caps(kOther), kPlenty);
    REQUIRE(auth.has_value());
    CHECK(rig.knob.commit(rig.gov, *auth, meta(1)).error() == TunableError::WrongEffect);

    spec.effects.front().target = kKnob;
    spec.effects.front().contract = "object.write";
    auto auth2 = rig.gov.authorize(core::Proposal<core::StepSpec>{spec, {}, {}, core::kTrusted, {}, core::JudgeId{1}},
                                   rig.caps(), kPlenty);
    REQUIRE(auth2.has_value());
    CHECK(rig.knob.commit(rig.gov, *auth2, meta(1)).error() == TunableError::WrongEffect);
    CHECK(rig.knob.tunable().value() == 1.0F);
}

TEST_CASE("an authorised change commits once") {
    Rig rig;
    auto p = rig.knob.propose(0.25F, core::StepId{7}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE(p.has_value());
    auto auth = rig.gov.authorize(*p, rig.caps(), kPlenty);
    REQUIRE(auth.has_value());
    REQUIRE(rig.knob.commit(rig.gov, *auth, meta(1)).has_value());
    CHECK(rig.knob.commit(rig.gov, *auth, meta(2)).error() == TunableError::Replayed);
    CHECK(rig.knob.tunable().history().size() == 1);
}

TEST_CASE("reverting is also a governed change back to the previous value") {
    Rig rig;
    CHECK(rig.knob.propose_revert(core::StepId{1}, core::JudgeId{1}, {}).error() == TunableError::NothingToRevert);
    auto p = rig.knob.propose(0.25F, core::StepId{7}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE(p.has_value());
    auto auth = rig.gov.authorize(*p, rig.caps(), kPlenty);
    REQUIRE(auth.has_value());
    REQUIRE(rig.knob.commit(rig.gov, *auth, meta(1)).has_value());

    auto r = rig.knob.propose_revert(core::StepId{8}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE(r.has_value());
    CHECK(rig.content.get(r->value.effects.front().payload) == "1");
    auto rauth = rig.gov.authorize(*r, rig.caps(), kPlenty);
    REQUIRE(rauth.has_value());
    auto claim = rig.knob.commit(rig.gov, *rauth, meta(2));
    REQUIRE(claim.has_value());
    CHECK(rig.knob.tunable().value() == 1.0F);
    CHECK(claim->supersedes == core::ClaimId{1});
    CHECK(rig.knob.tunable().history().size() == 2);
}

TEST_CASE("the change Claim is about the tunable's object, whatever the caller's meta says") {
    Rig rig;
    auto p = rig.knob.propose(0.25F, core::StepId{7}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE(p.has_value());
    auto auth = rig.gov.authorize(*p, rig.caps(), kPlenty);
    REQUIRE(auth.has_value());
    auto m = meta(1);
    m.subject = kOther;
    auto claim = rig.knob.commit(rig.gov, *auth, m);
    REQUIRE(claim.has_value());
    CHECK(claim->subject == kKnob);
    CHECK(rig.knob.tunable().history().front().subject == kKnob);
}

// A copy or an assignment could bring back an empty replay record and let a consumed
// authorisation commit twice, so the governed state can be neither copied nor replaced.
static_assert(!std::is_copy_constructible_v<GovernedTunable<float>>);
static_assert(!std::is_copy_assignable_v<GovernedTunable<float>>);
static_assert(!std::is_move_assignable_v<GovernedTunable<float>>);
static_assert(!std::is_move_constructible_v<GovernedTunable<float>>);

namespace {
class SwitchableSink final : public core::AuditSink {
public:
    bool fail = false;
    [[nodiscard]] bool write(std::span<const core::AuditRecord> /*records*/) noexcept override { return !fail; }
};
}  // namespace

TEST_CASE("an exhausted audit log stops a pending commit even though the capability is live") {
    SwitchableSink sink;
    const core::ContractRegistry contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::AuditLog log{sink};
    core::Governor gov{core::Policy{}, contracts, table, log};
    core::ContentStore content;
    GovernedTunable<float> knob{nn::Tunable<float>{"temperature", 0.0F, 2.0F, 1.0F, "accuracy"}, kKnob, content};
    core::CapSet caps;
    const auto cap = table.mint_root(kUser, kKnob, core::Rights::Write);
    REQUIRE(cap.has_value());
    caps.add(*cap);  // NOLINT(bugprone-unchecked-optional-access): checked by REQUIRE above

    auto p = knob.propose(0.25F, core::StepId{7}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE(p.has_value());
    auto auth = gov.authorize(*p, caps, kPlenty);
    REQUIRE(auth.has_value());

    sink.fail = true;  // the next audit write fails and exhausts the log
    CHECK_FALSE(gov.authorize(*p, caps, kPlenty).has_value());
    REQUIRE(log.exhausted());

    CHECK(knob.commit(gov, *auth, meta(1)).error() == TunableError::Revoked);
    CHECK(knob.tunable().value() == 1.0F);
    CHECK(knob.tunable().history().empty());
}

TEST_CASE("a second wrapper bound to the same object cannot replay a committed authorisation") {
    Rig rig;
    GovernedTunable<float> twin{nn::Tunable<float>{"temperature", 0.0F, 2.0F, 1.0F, "accuracy"}, kKnob, rig.content};
    auto p = rig.knob.propose(0.25F, core::StepId{7}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE(p.has_value());
    auto auth = rig.gov.authorize(*p, rig.caps(), kPlenty);
    REQUIRE(auth.has_value());
    REQUIRE(rig.knob.commit(rig.gov, *auth, meta(1)).has_value());
    CHECK(twin.commit(rig.gov, *auth, meta(2)).error() == TunableError::Replayed);
    CHECK(twin.tunable().value() == 1.0F);
}

TEST_CASE("a second Governor on the same log cannot replay a committed authorisation") {
    Rig rig;
    core::Governor other{core::Policy{}, rig.contracts, rig.table, rig.log};
    GovernedTunable<float> twin{nn::Tunable<float>{"temperature", 0.0F, 2.0F, 1.0F, "accuracy"}, kKnob, rig.content};
    auto p = rig.knob.propose(0.25F, core::StepId{7}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE(p.has_value());
    auto auth = rig.gov.authorize(*p, rig.caps(), kPlenty);
    REQUIRE(auth.has_value());
    REQUIRE(rig.knob.commit(rig.gov, *auth, meta(1)).has_value());
    CHECK(twin.commit(other, *auth, meta(2)).error() == TunableError::Replayed);
    CHECK(twin.tunable().value() == 1.0F);
}
