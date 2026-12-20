#include "aios/sim/forget_propagation.hpp"

#include <string>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/event_queue.hpp"

using namespace aios::core;
using namespace aios::services;
using aios::sim::EventQueue;
using aios::sim::ForgetPropagation;
using RetractionError = ForgetPropagation::RetractionError;

namespace {

constexpr PrincipalId kAlice{1};
constexpr ObjectId kSpace{100};
constexpr ObjectId kScope{7};
constexpr ObjectId kOther{8};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

struct Harness {
    CapTable table;
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(MemoryService::register_contracts(r));
        REQUIRE(KnowledgeService::register_contracts(r));
        return r;
    }();
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    KnowledgeService knowledge{gov, table};
    MemoryService memory{audit, gov, table, aios::test::kMemorySecret};
    EventQueue queue;
    CapSet space_caps = mint(kSpace, Rights::Read | Rights::Create | Rights::Delete);
    CapSet scope_caps = mint(kScope, Rights::Read | Rights::Create | Rights::Write);
    CapSet other_caps = mint(kOther, Rights::Read | Rights::Create | Rights::Write);
    std::uint64_t next_step{1000};

    Harness() { REQUIRE(memory.open_space(kSpace, kAlice)); }

    CapSet mint(ObjectId target, Rights r) {
        CapSet s;
        s.add(*table.mint_root(kAlice, target, r));
        return s;
    }

    Authorized<StepSpec> auth(const ContractId& contract, Operation op, ObjectId target, const std::string& payload,
                              const CapSet& caps, Reversibility rev = Reversibility::Reversible) {
        const StepId step{next_step++};
        const Effect e{op, target, ContentRef::of(payload), rev, kTrusted, contract};
        auto a = gov.authorize(
            Proposal<StepSpec>{StepSpec{step, "step", {e}, Budget{1, 0, 0}}, {}, {}, kTrusted, {}, JudgeId{1}}, caps,
            kPlenty, UserApproval{step, kAlice});
        REQUIRE(a.has_value());
        return *a;
    }

    static Claim fact(std::uint64_t id, std::vector<ClaimId> evidence = {}) {
        Claim c{};
        c.id = ClaimId{id};
        c.subject = ObjectId{1};
        c.predicate = "likes";
        c.object = "tea " + std::to_string(id);
        c.status = EpistemicStatus::UserAsserted;
        c.label = kTrusted;
        c.provenance.evidence_claims = std::move(evidence);
        return c;
    }

    /// Records `id` in Memory and promotes it into Knowledge as `promoted`.
    void remember_and_promote(std::uint64_t id, std::uint64_t promoted) {
        const Claim c = fact(id);
        REQUIRE(
            memory
                .record(auth("memory.record", Operation::Create, kSpace, MemoryService::payload_for(c.id), space_caps),
                        c, "episode")
                .has_value());
        REQUIRE(knowledge
                    .promote(auth("knowledge.promote", Operation::Create, kScope,
                                  KnowledgeService::promote_payload(c.id, ClaimId{promoted}), scope_caps),
                             c, ClaimId{promoted}, queue.now())
                    .has_value());
    }

    /// Asserts `id` in kScope, citing `evidence`.
    void derive(std::uint64_t id, std::vector<ClaimId> evidence) {
        REQUIRE(knowledge
                    .assert_claim(auth("knowledge.assert", Operation::Create, kScope,
                                       KnowledgeService::payload_for(ClaimId{id}), scope_caps),
                                  fact(id, std::move(evidence)))
                    .has_value());
    }

    void forget(std::uint64_t id) {
        REQUIRE(memory
                    .forget(auth("memory.forget", Operation::Delete, kSpace, MemoryService::payload_for(ClaimId{id}),
                                 space_caps, Reversibility::Irreversible),
                            ClaimId{id})
                    .has_value());
    }

    ForgetPropagation::Config config() { return ForgetPropagation::Config{scope_caps, ClaimId{900}, 10}; }
};

}  // namespace

TEST_CASE("forgetting a Memory record proposes retracting what was promoted from it, and nothing else") {
    Harness h;
    h.remember_and_promote(1, 20);
    h.remember_and_promote(2, 21);
    ForgetPropagation sweep{h.queue, h.memory, h.knowledge, h.gov, h.config()};
    sweep.arm();
    h.queue.run(10);
    CHECK(sweep.pending().empty());  // nothing forgotten yet

    h.forget(1);
    h.queue.run(20);
    REQUIRE(sweep.pending().size() == 1);
    CHECK(sweep.pending()[0].source == ClaimId{1});
    CHECK(sweep.pending()[0].target == ClaimId{20});
    CHECK(sweep.pending()[0].scope == kScope);
    h.queue.run(30);
    CHECK(sweep.pending().size() == 1);                                      // proposed once, however many sweeps run
    CHECK(h.knowledge.promoted_from(h.scope_caps, ClaimId{1}).size() == 1);  // nothing retracted yet
}

TEST_CASE("a proposed retraction runs only with the user's approval for its own Step, and is audited as approved") {
    Harness h;
    h.remember_and_promote(1, 20);
    ForgetPropagation sweep{h.queue, h.memory, h.knowledge, h.gov, h.config()};
    sweep.arm();
    h.forget(1);
    h.queue.run(10);
    REQUIRE(sweep.pending().size() == 1);
    const StepId step = sweep.pending()[0].step;

    CHECK(sweep.approve(ClaimId{20}, UserApproval{StepId{step.v + 1}, kAlice}).error() == RetractionError::Denied);
    CHECK(sweep.pending().size() == 1);
    CHECK(sweep.approve(ClaimId{99}, UserApproval{step, kAlice}).error() == RetractionError::NotPending);

    REQUIRE(sweep.approve(ClaimId{20}, UserApproval{step, kAlice}).has_value());
    CHECK(sweep.pending().empty());
    CHECK(sweep.retracted() == 1);
    CHECK(h.knowledge.promoted_from(h.scope_caps, ClaimId{1}).empty());
    const AuditRecord& r = h.audit.entries().back();
    CHECK(r.contract.view() == "knowledge.retract");
    CHECK(r.verdict == Verdict::Approved);
    CHECK(r.approved_by == std::optional<PrincipalId>{kAlice});
    // knowledge.why says the Claim went because its source was forgotten (M2.65).
    const auto why = h.knowledge.why(h.scope_caps, ClaimId{20});
    REQUIRE(why.has_value());
    REQUIRE(why->front().retracted.has_value());
    CHECK(why->front().retracted->reason == RetractionReason::forgotten(ClaimId{1}));

    h.queue.run(30);
    CHECK(sweep.pending().empty());
}

TEST_CASE("a declined retraction is not proposed again") {
    Harness h;
    h.remember_and_promote(1, 20);
    ForgetPropagation sweep{h.queue, h.memory, h.knowledge, h.gov, h.config()};
    sweep.arm();
    h.forget(1);
    h.queue.run(10);
    REQUIRE(sweep.decline(ClaimId{20}));
    CHECK_FALSE(sweep.decline(ClaimId{20}));
    h.queue.run(30);
    CHECK(sweep.pending().empty());
    CHECK(h.knowledge.promoted_from(h.scope_caps, ClaimId{1}).size() == 1);
}

TEST_CASE("Claims derived from a forgotten promotion are proposed first, leaves before what they cite") {
    Harness h;
    h.remember_and_promote(1, 20);
    // 30 cites 20; 31 cites 30; 32 cites both 20 and 30.
    h.derive(30, {ClaimId{20}});
    h.derive(31, {ClaimId{30}});
    h.derive(32, {ClaimId{20}, ClaimId{30}});
    ForgetPropagation sweep{h.queue, h.memory, h.knowledge, h.gov, h.config()};
    sweep.arm();
    h.forget(1);
    h.queue.run(10);
    REQUIRE(sweep.pending().size() == 4);
    CHECK(sweep.pending()[0].target == ClaimId{31});
    CHECK(sweep.pending()[1].target == ClaimId{32});
    CHECK(sweep.pending()[2].target == ClaimId{30});
    CHECK(sweep.pending()[3].target == ClaimId{20});
    for (const auto& p : sweep.pending()) {
        CHECK(p.source == ClaimId{1});
        CHECK(p.scope == kScope);
    }
    h.queue.run(30);
    CHECK(sweep.pending().size() == 4);  // proposed once

    // Out of order, Knowledge refuses: 20 is still cited.
    CHECK(sweep.approve(ClaimId{20}, UserApproval{sweep.pending()[3].step, kAlice}).error() ==
          RetractionError::Refused);
    while (!sweep.pending().empty()) {
        const auto first = sweep.pending()[0];
        REQUIRE(sweep.approve(first.target, UserApproval{first.step, kAlice}).has_value());
    }
    CHECK(sweep.retracted() == 4);
    CHECK(h.knowledge.promoted_from(h.scope_caps, ClaimId{1}).empty());
}

TEST_CASE("a proposed retraction is dropped once its Claim is no longer believed") {
    Harness h;
    h.remember_and_promote(1, 20);
    h.derive(30, {ClaimId{20}});
    ForgetPropagation sweep{h.queue, h.memory, h.knowledge, h.gov, h.config()};
    sweep.arm();
    h.forget(1);
    h.queue.run(10);
    REQUIRE(sweep.pending().size() == 2);
    // Someone else retracts the derived Claim directly.
    REQUIRE(h.knowledge
                .retract(h.auth("knowledge.retract", Operation::Write, kScope,
                                KnowledgeService::payload_for(ClaimId{30}), h.scope_caps),
                         ClaimId{30}, ClaimId{800}, h.queue.now())
                .has_value());
    h.queue.run(20);
    REQUIRE(sweep.pending().size() == 1);
    CHECK(sweep.pending()[0].target == ClaimId{20});
}

TEST_CASE("a retraction Knowledge refuses stays pending; scopes the sweep cannot read are not watched") {
    Harness h;
    h.remember_and_promote(1, 20);
    // A Claim in a scope the sweep cannot read keeps the promotion alive: it is never proposed.
    REQUIRE(h.knowledge
                .assert_claim(h.auth("knowledge.assert", Operation::Create, kOther,
                                     KnowledgeService::payload_for(ClaimId{30}), h.other_caps),
                              Harness::fact(30, {ClaimId{20}}))
                .has_value());
    ForgetPropagation sweep{h.queue, h.memory, h.knowledge, h.gov, h.config()};
    sweep.arm();
    h.forget(1);
    h.queue.run(10);
    REQUIRE(sweep.pending().size() == 1);
    CHECK(sweep.approve(ClaimId{20}, UserApproval{sweep.pending()[0].step, kAlice}).error() ==
          RetractionError::Refused);
    CHECK(sweep.pending().size() == 1);

    Harness blind;
    blind.remember_and_promote(1, 20);
    ForgetPropagation unseen{blind.queue, blind.memory, blind.knowledge, blind.gov,
                             ForgetPropagation::Config{blind.space_caps, ClaimId{900}, 10}};
    unseen.arm();
    blind.forget(1);
    blind.queue.run(10);
    CHECK(unseen.pending().empty());
}

TEST_CASE("one approval retracts a whole cascade of one forgotten record, leaves first, in one audited Step") {
    Harness h;
    h.remember_and_promote(1, 20);
    h.remember_and_promote(2, 21);
    h.derive(30, {ClaimId{20}});
    h.derive(31, {ClaimId{30}});
    ForgetPropagation sweep{h.queue, h.memory, h.knowledge, h.gov, h.config()};
    sweep.arm();
    CHECK_FALSE(sweep.cascade_step(ClaimId{1}).has_value());
    h.forget(1);
    h.forget(2);
    h.queue.run(10);
    REQUIRE(sweep.pending().size() == 4);
    const auto step = sweep.cascade_step(ClaimId{1});
    REQUIRE(step.has_value());
    CHECK(sweep.cascade_step(ClaimId{2}) != step);

    CHECK(sweep.approve_all(ClaimId{1}, UserApproval{StepId{step->v + 1000}, kAlice}).error() ==
          RetractionError::Denied);
    CHECK(sweep.retracted() == 0);
    CHECK(sweep.approve_all(ClaimId{9}, UserApproval{*step, kAlice}).error() == RetractionError::NotPending);

    const std::size_t audited = h.audit.entries().size();
    REQUIRE(sweep.approve_all(ClaimId{1}, UserApproval{*step, kAlice}).has_value());
    CHECK(sweep.retracted() == 3);
    REQUIRE(sweep.pending().size() == 1);  // record 2's promotion is its own cascade
    CHECK(sweep.pending()[0].target == ClaimId{21});
    CHECK_FALSE(sweep.cascade_step(ClaimId{1}).has_value());
    CHECK(h.knowledge.promoted_from(h.scope_caps, ClaimId{1}).empty());
    for (const std::uint64_t id : {20U, 30U, 31U}) {
        const auto why = h.knowledge.why(h.scope_caps, ClaimId{id});
        REQUIRE(why.has_value());
        REQUIRE(why->front().retracted.has_value());
        CHECK(why->front().retracted->reason == RetractionReason::forgotten(ClaimId{1}));
    }
    // One decision for the whole cascade: the Governor audits it once per effect, all for one Step.
    REQUIRE(h.audit.entries().size() == audited + 3);
    for (std::size_t i = audited; i < h.audit.entries().size(); ++i) {
        const AuditRecord& r = h.audit.entries()[i];
        CHECK(r.step == *step);
        CHECK(r.contract.view() == "knowledge.retract");
        CHECK(r.verdict == Verdict::Approved);
        CHECK(r.approved_by == std::optional<PrincipalId>{kAlice});
    }
}

TEST_CASE("a cascade Knowledge refuses part-way keeps what it retracted and leaves the rest pending") {
    Harness h;
    h.remember_and_promote(1, 20);
    h.derive(30, {ClaimId{20}});
    // A Claim the sweep cannot see also cites 20, so 20 cannot be retracted.
    REQUIRE(h.knowledge
                .assert_claim(h.auth("knowledge.assert", Operation::Create, kOther,
                                     KnowledgeService::payload_for(ClaimId{40}), h.other_caps),
                              Harness::fact(40, {ClaimId{20}}))
                .has_value());
    ForgetPropagation sweep{h.queue, h.memory, h.knowledge, h.gov, h.config()};
    sweep.arm();
    h.forget(1);
    h.queue.run(10);
    REQUIRE(sweep.pending().size() == 2);
    const auto step = sweep.cascade_step(ClaimId{1});
    REQUIRE(step.has_value());
    CHECK(sweep.approve_all(ClaimId{1}, UserApproval{*step, kAlice}).error() == RetractionError::Refused);
    CHECK(sweep.retracted() == 1);
    REQUIRE(sweep.pending().size() == 1);
    CHECK(sweep.pending()[0].target == ClaimId{20});
    const auto again = sweep.cascade_step(ClaimId{1});
    REQUIRE(again.has_value());
    CHECK(again != step);  // a used approval never covers a new Step
}

TEST_CASE("a cascade larger than one Step is approved in Steps of at most EffectSet::kCapacity") {
    Harness h;
    h.remember_and_promote(1, 20);
    for (std::uint64_t id = 30; id < 30 + EffectSet::kCapacity; ++id) {
        h.derive(id, {ClaimId{20}});
    }
    ForgetPropagation sweep{h.queue, h.memory, h.knowledge, h.gov, h.config()};
    sweep.arm();
    h.forget(1);
    h.queue.run(10);
    REQUIRE(sweep.pending().size() == EffectSet::kCapacity + 1);
    REQUIRE(sweep.approve_all(ClaimId{1}, UserApproval{*sweep.cascade_step(ClaimId{1}), kAlice}).has_value());
    CHECK(sweep.retracted() == EffectSet::kCapacity);
    REQUIRE(sweep.pending().size() == 1);
    REQUIRE(sweep.approve_all(ClaimId{1}, UserApproval{*sweep.cascade_step(ClaimId{1}), kAlice}).has_value());
    CHECK(sweep.pending().empty());
    CHECK(h.knowledge.promoted_from(h.scope_caps, ClaimId{1}).empty());
}

TEST_CASE("history records every proposal's outcome and when, so the user can review what forgetting removed") {
    using Outcome = ForgetPropagation::Outcome;
    Harness h;
    h.remember_and_promote(1, 20);
    h.remember_and_promote(2, 21);
    h.remember_and_promote(3, 22);
    h.derive(30, {ClaimId{20}});
    h.derive(31, {ClaimId{22}});
    ForgetPropagation sweep{h.queue, h.memory, h.knowledge, h.gov, h.config()};
    sweep.arm();
    h.forget(1);
    h.forget(2);
    h.forget(3);
    h.queue.run(10);
    REQUIRE(sweep.pending().size() == 5);  // 30, 20, 21, 31, 22
    CHECK(sweep.history().empty());

    const auto step_of = [&](std::uint64_t target) {
        for (const auto& p : sweep.pending()) {
            if (p.target == ClaimId{target}) {
                return p.step;
            }
        }
        FAIL("not pending");
        return StepId{0};
    };
    // Refused out of order, then approved in order.
    CHECK(sweep.approve(ClaimId{20}, UserApproval{step_of(20), kAlice}).error() == RetractionError::Refused);
    REQUIRE(sweep.approve_all(ClaimId{1}, UserApproval{*sweep.cascade_step(ClaimId{1}), kAlice}).has_value());
    // Declined.
    REQUIRE(sweep.decline(ClaimId{21}));
    // Withdrawn: someone else retracts 31, the sweep drops it at the next run.
    REQUIRE(h.knowledge
                .retract(h.auth("knowledge.retract", Operation::Write, kScope,
                                KnowledgeService::payload_for(ClaimId{31}), h.scope_caps),
                         ClaimId{31}, ClaimId{800}, h.queue.now())
                .has_value());
    h.queue.run(20);

    const auto& log = sweep.history();
    REQUIRE(log.size() == 5);
    CHECK(log[0].target == ClaimId{20});
    CHECK(log[0].outcome == Outcome::Refused);
    CHECK(log[1].target == ClaimId{30});
    CHECK(log[1].outcome == Outcome::Approved);
    CHECK(log[2].target == ClaimId{20});
    CHECK(log[2].outcome == Outcome::Approved);
    CHECK(log[3].target == ClaimId{21});
    CHECK(log[3].outcome == Outcome::Declined);
    CHECK(log[3].source == ClaimId{2});
    CHECK(log[4].target == ClaimId{31});
    CHECK(log[4].outcome == Outcome::Withdrawn);
    CHECK(log[4].source == ClaimId{3});
    CHECK(log[0].at == 10);
    CHECK(log[4].at == 20);
    REQUIRE(sweep.pending().size() == 1);
    CHECK(sweep.pending()[0].target == ClaimId{22});
}

TEST_CASE("a declined retraction can be reconsidered: the next sweep proposes it again") {
    using Outcome = ForgetPropagation::Outcome;
    Harness h;
    h.remember_and_promote(1, 20);
    h.remember_and_promote(2, 21);
    ForgetPropagation sweep{h.queue, h.memory, h.knowledge, h.gov, h.config()};
    sweep.arm();
    h.forget(1);
    h.forget(2);
    h.queue.run(10);
    REQUIRE(sweep.decline(ClaimId{21}));
    REQUIRE(sweep.decline(ClaimId{20}));
    CHECK(sweep.declined() == std::vector<ClaimId>{ClaimId{20}, ClaimId{21}});
    h.queue.run(20);
    CHECK(sweep.pending().empty());

    CHECK_FALSE(sweep.reconsider(ClaimId{99}));
    REQUIRE(sweep.reconsider(ClaimId{20}));
    CHECK_FALSE(sweep.reconsider(ClaimId{20}));
    CHECK(sweep.declined() == std::vector<ClaimId>{ClaimId{21}});
    CHECK(sweep.pending().empty());  // proposed again at the next sweep, not before
    h.queue.run(30);
    REQUIRE(sweep.pending().size() == 1);
    CHECK(sweep.pending()[0].target == ClaimId{20});
    CHECK(sweep.pending()[0].source == ClaimId{1});

    const auto& log = sweep.history();
    REQUIRE(log.size() == 3);
    CHECK(log[2].target == ClaimId{20});
    CHECK(log[2].source == ClaimId{1});
    CHECK(log[2].outcome == Outcome::Reconsidered);
    CHECK(log[2].at == 20);
}

TEST_CASE("forgetting a Memory source reaches a restored promotion, including repeated restoration") {
    Harness h;
    const ClaimId source{1};
    h.remember_and_promote(source.v, 20);
    auto restore = [&](ClaimId from, ClaimId to, ClaimId retraction, Instant at) {
        REQUIRE(h.knowledge
                    .retract(h.auth("knowledge.retract", Operation::Write, kScope, KnowledgeService::payload_for(from),
                                    h.scope_caps),
                             from, retraction, at, RetractionReason::user())
                    .has_value());
        REQUIRE(
            h.knowledge
                .restore(h.auth("knowledge.restore", Operation::Write, kScope,
                                KnowledgeService::restore_payload(from, to), h.scope_caps, Reversibility::Compensable),
                         from, to, at + 1)
                .has_value());
    };
    restore(ClaimId{20}, ClaimId{21}, ClaimId{800}, 1);
    ClaimId live{21};
    SUBCASE("first restoration") {}
    SUBCASE("repeated restoration") {
        restore(live, ClaimId{22}, ClaimId{801}, 3);
        live = ClaimId{22};
    }
    const auto promoted = h.knowledge.promoted_from(h.scope_caps, source);
    CHECK(promoted.size() == 1);
    if (!promoted.empty()) {
        CHECK(promoted.front().claim.id == live);
    }
    h.forget(source.v);
    ForgetPropagation sweep{h.queue, h.memory, h.knowledge, h.gov, h.config()};
    sweep.arm();
    h.queue.run(10);
    REQUIRE(sweep.pending().size() == 1);
    CHECK(sweep.pending()[0].source == source);
    CHECK(sweep.pending()[0].target == live);
    const auto step = sweep.pending()[0].step;
    REQUIRE(sweep.approve(live, UserApproval{step, kAlice}).has_value());
    CHECK(h.knowledge.promoted_from(h.scope_caps, source).empty());
}

TEST_CASE("a promotion restored after its Memory source was forgotten is proposed by the next sweep") {
    // Knowledge does not ask Memory whether a source is live: restore keeps the lineage, and the
    // next sweep proposes retracting the restored Claim, which the user may approve or decline.
    Harness h;
    const ClaimId source{1};
    h.remember_and_promote(source.v, 20);
    REQUIRE(h.knowledge
                .retract(h.auth("knowledge.retract", Operation::Write, kScope,
                                KnowledgeService::payload_for(ClaimId{20}), h.scope_caps),
                         ClaimId{20}, ClaimId{800}, 1, RetractionReason::user())
                .has_value());
    h.forget(source.v);
    REQUIRE(h.knowledge
                .restore(h.auth("knowledge.restore", Operation::Write, kScope,
                                KnowledgeService::restore_payload(ClaimId{20}, ClaimId{21}), h.scope_caps,
                                Reversibility::Compensable),
                         ClaimId{20}, ClaimId{21}, 2)
                .has_value());
    ForgetPropagation sweep{h.queue, h.memory, h.knowledge, h.gov, h.config()};
    sweep.arm();
    h.queue.run(10);
    REQUIRE(sweep.pending().size() == 1);
    CHECK(sweep.pending()[0].source == source);
    CHECK(sweep.pending()[0].target == ClaimId{21});
    SUBCASE("approved: the restored Claim is retracted") {
        REQUIRE(sweep.approve(ClaimId{21}, UserApproval{sweep.pending()[0].step, kAlice}).has_value());
        CHECK(h.knowledge.promoted_from(h.scope_caps, source).empty());
    }
    SUBCASE("declined: it stays believed") {
        REQUIRE(sweep.decline(ClaimId{21}));
        CHECK(h.knowledge.promoted_from(h.scope_caps, source).size() == 1);
    }
}
