#include "aios/nn/governed_registry.hpp"

#include <cstdint>
#include <optional>
#include <string>

#include <doctest/doctest.h>

using namespace aios;
using nn::ActivationError;
using nn::GovernedModelRegistry;

namespace {

constexpr core::ObjectId kModels{77};
constexpr core::ObjectId kOther{78};
constexpr core::PrincipalId kUser{1};
constexpr core::Budget kPlenty{1'000'000, 1'000'000, 1'000'000};
constexpr core::JudgeId kV1{0x1111};  // stands in for the model file hash (M5.28a)
constexpr core::JudgeId kV2{0x2222};

nn::ModelRegistry<int>::Fn returns(int v) {
    return [v](const core::ContextView&, core::Budget) -> nn::ModelRegistry<int>::Result {
        return core::Proposal<int>{v, std::nullopt, {}, core::kTrusted, {}, core::JudgeId{}};
    };
}

struct Rig {
    core::ContractRegistry contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::AuditLog log;
    core::Governor gov{core::Policy{}, contracts, table, log};
    core::ContentStore content;
    GovernedModelRegistry<int> models{kModels, content};

    Rig() {
        REQUIRE(models.add("completer", 1, kV1, returns(1)).has_value());
        REQUIRE(models.add("completer", 2, kV2, returns(2)).has_value());
    }

    core::CapSet caps(core::ObjectId target = kModels, core::Rights r = core::Rights::Write) {
        core::CapSet set;
        const auto cap = table.mint_root(kUser, target, r);
        REQUIRE(cap.has_value());
        set.add(*cap);  // NOLINT(bugprone-unchecked-optional-access): checked by REQUIRE above
        return set;
    }

    core::Authorized<core::StepSpec> authorize(std::uint32_t version, std::uint64_t step) {
        auto p =
            models.propose_activate("completer", version, core::StepId{step}, core::JudgeId{9}, core::Budget{10, 0, 0});
        REQUIRE(p.has_value());
        auto auth = gov.authorize(*p, caps(), kPlenty);  // NOLINT(bugprone-unchecked-optional-access)
        REQUIRE(auth.has_value());
        return *auth;  // NOLINT(bugprone-unchecked-optional-access)
    }
};

/// The active completer model; a default (version 0) one if none is active.
nn::ModelInfo active(const Rig& rig) {
    return rig.models.registry().active("completer").value_or(nn::ModelInfo{});
}

nn::ChangeMeta meta(std::uint64_t id) {
    return nn::ChangeMeta{.id = core::ClaimId{id},
                          .subject = kOther,  // ignored: the Claim is about the registry object
                          .step = core::StepId{},
                          .owner = kUser,
                          .at = core::Instant{id},
                          .status = core::EpistemicStatus::Derived,
                          .confidence = std::nullopt,
                          .label = core::kTrusted};
}

}  // namespace

TEST_CASE("model.activate is a reversible local write that undoes itself") {
    const auto reg = core::ContractRegistry::builtin();
    const auto* c = reg.find("model.activate");
    REQUIRE(c != nullptr);
    CHECK(c->effect == core::EffectClass::WriteLocal);
    CHECK(c->floor == core::Reversibility::Reversible);
    CHECK(c->required == core::Rights::Write);
    REQUIRE(c->inverse.has_value());
    CHECK(c->inverse == std::optional<core::ContractId>{core::ContractId{"model.activate"}});
}

TEST_CASE("an activation is a one-effect model.activate Step naming the model hash") {
    const Rig rig;
    auto p = rig.models.propose_activate("completer", 2, core::StepId{7}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE(p.has_value());
    REQUIRE(p->value.effects.size() == 1);
    const auto& e = p->value.effects.front();
    CHECK(e.op == core::Operation::Write);
    CHECK(e.target == kModels);
    CHECK(e.contract == core::ContractId{"model.activate"});
    CHECK(rig.content.get(e.payload) == "completer\n2\n0000000000002222");
    CHECK(p->judge == core::JudgeId{3});
    CHECK(active(rig).version == 1);  // proposing changes nothing
}

TEST_CASE("unknown models and over-long names are refused before they reach the Governor") {
    Rig rig;
    CHECK(rig.models.propose_activate("completer", 3, core::StepId{1}, core::JudgeId{1}, {}).error() ==
          ActivationError::UnknownModel);
    CHECK(rig.models.propose_activate("nope", 1, core::StepId{1}, core::JudgeId{1}, {}).error() ==
          ActivationError::UnknownModel);
    const std::string name(core::StepName::kMaxSize, 'n');
    REQUIRE(rig.models.add(name, 1, core::JudgeId{0x3333}, returns(3)).has_value());
    CHECK(rig.models.propose_activate(name, 1, core::StepId{1}, core::JudgeId{1}, {}).error() ==
          ActivationError::NameTooLong);
    CHECK(rig.log.entries().empty());
}

TEST_CASE("an authorised activation swaps the model, is audited, and records a Claim") {
    Rig rig;
    const auto auth = rig.authorize(2, 7);
    CHECK(rig.log.entries().size() == 1);
    auto claim = rig.models.commit(rig.gov, auth, meta(1));
    REQUIRE(claim.has_value());
    CHECK(active(rig).id == kV2);
    CHECK(rig.models.registry().swaps().size() == 1);
    CHECK(claim->subject == kModels);
    CHECK(claim->predicate == "model.active:completer");
    CHECK(claim->object == "2 0000000000002222");
    CHECK(claim->provenance.step == core::StepId{7});
    CHECK_FALSE(claim->supersedes.has_value());
    REQUIRE(rig.models.history().size() == 1);

    // Undo is the same contract activating the old version; its Claim supersedes the first.
    auto back = rig.models.commit(rig.gov, rig.authorize(1, 8), meta(2));
    REQUIRE(back.has_value());
    CHECK(active(rig).id == kV1);
    CHECK(back->supersedes == core::ClaimId{1});
}

TEST_CASE("an activation cannot be committed twice") {
    Rig rig;
    const auto auth = rig.authorize(2, 7);
    REQUIRE(rig.models.commit(rig.gov, auth, meta(1)).has_value());
    CHECK(rig.models.commit(rig.gov, auth, meta(2)).error() == ActivationError::Replayed);
    CHECK(rig.models.history().size() == 1);
}

TEST_CASE("without a Write capability the Governor denies and nothing changes") {
    Rig rig;
    auto p = rig.models.propose_activate("completer", 2, core::StepId{7}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE(p.has_value());
    CHECK_FALSE(rig.gov.authorize(*p, rig.caps(kOther), kPlenty).has_value());
    CHECK_FALSE(rig.gov.authorize(*p, rig.caps(kModels, core::Rights::Read), kPlenty).has_value());
    CHECK(rig.log.entries().size() == 2);  // denials are audited
    CHECK(active(rig).version == 1);
}

TEST_CASE("revoking the capability after authorisation stops the activation") {
    Rig rig;
    auto p = rig.models.propose_activate("completer", 2, core::StepId{7}, core::JudgeId{3}, core::Budget{10, 0, 0});
    REQUIRE(p.has_value());
    auto caps = rig.caps();
    auto auth = rig.gov.authorize(*p, caps, kPlenty);
    REQUIRE(auth.has_value());
    rig.table.revoke(caps.caps().front().id);
    CHECK(rig.models.commit(rig.gov, *auth, meta(1)).error() == ActivationError::Revoked);
    CHECK(active(rig).version == 1);
    CHECK(rig.models.history().empty());
}

TEST_CASE("an authorised Step for another object, contract or model cannot activate") {
    Rig rig;
    const auto step = [&](core::ObjectId target, const char* contract, const std::string& payload) {
        const core::StepSpec spec{core::StepId{9},
                                  "x",
                                  {core::Effect{core::Operation::Write, target, rig.content.put(payload),
                                                core::Reversibility::Reversible, core::kTrusted, contract}},
                                  core::Budget{10, 0, 0}};
        auto auth =
            rig.gov.authorize(core::Proposal<core::StepSpec>{spec, {}, {}, core::kTrusted, {}, core::JudgeId{1}},
                              rig.caps(target), kPlenty);
        REQUIRE(auth.has_value());
        return rig.models.commit(rig.gov, *auth, meta(1));  // NOLINT(bugprone-unchecked-optional-access)
    };
    CHECK(step(kOther, "model.activate", "completer\n2\n0000000000002222").error() == ActivationError::WrongEffect);
    CHECK(step(kModels, "object.write", "completer\n2\n0000000000002222").error() == ActivationError::WrongEffect);
    // A payload whose hash does not match the registered version names a different model file.
    CHECK(step(kModels, "model.activate", "completer\n2\n0000000000001111").error() == ActivationError::Malformed);
    CHECK(step(kModels, "model.activate", "garbage").error() == ActivationError::Malformed);
    CHECK(active(rig).version == 1);
}

TEST_CASE("an activation can carry evidence, which the Claim records (M5.47b)") {
    Rig rig;
    auto p = rig.models.propose_activate("completer", 2, core::StepId{7}, core::JudgeId{9}, core::Budget{10, 0, 0},
                                         "eval 21/21 floor 20 set 00000000000000ab");
    REQUIRE(p.has_value());
    auto auth = rig.gov.authorize(*p, rig.caps(), kPlenty);  // NOLINT(bugprone-unchecked-optional-access)
    REQUIRE(auth.has_value());
    auto claim = rig.models.commit(rig.gov, *auth, meta(1));  // NOLINT(bugprone-unchecked-optional-access)
    REQUIRE(claim.has_value());
    CHECK(claim->object == "2 0000000000002222 eval 21/21 floor 20 set 00000000000000ab");
    CHECK(active(rig).id == kV2);
}

TEST_CASE("evidence cannot hide a line break") {
    Rig rig;
    CHECK(rig.models.propose_activate("completer", 2, core::StepId{1}, core::JudgeId{1}, {}, "a\nb").error() ==
          nn::ActivationError::Malformed);
}

TEST_CASE("judge_version runs one registered version, active or not, stamped with its id") {
    Rig rig;
    const core::ContextView view({}, {});
    const auto two = rig.models.registry().judge_version("completer", 2, view, {});
    REQUIRE(two.has_value());
    CHECK(two->value == 2);
    CHECK(two->judge == kV2);
    CHECK(active(rig).id == kV1);  // running a version does not activate it
    CHECK_FALSE(rig.models.registry().judge_version("completer", 9, view, {}).has_value());
}
