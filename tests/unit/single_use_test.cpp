#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/services/memory.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr ObjectId kScope{7};
constexpr ObjectId kSpace{100};
constexpr PrincipalId kAlice{1};
constexpr PrincipalId kBob{2};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

struct Harness {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(KnowledgeService::register_contracts(r));
        REQUIRE(MemoryService::register_contracts(r));
        return r;
    }();
    CapTable table;
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    KnowledgeService knowledge{gov, table};
    MemoryService memory{audit, gov, table, aios::test::kMemorySecret};

    Harness() { REQUIRE(memory.open_space(kSpace, kAlice)); }

    Authorized<StepSpec> auth(std::vector<Effect> effects, ObjectId target, Rights r) {
        CapSet caps;
        caps.add(*table.mint_root(kAlice, target, r));
        auto a = gov.authorize(
            Proposal<StepSpec>{
                StepSpec{StepId{1}, "step", std::move(effects), Budget{1, 0, 0}}, {}, {}, kTrusted, {}, JudgeId{1}},
            caps, kPlenty, UserApproval{StepId{1}, kAlice});
        REQUIRE(a.has_value());
        return *a;
    }
};

Effect effect(const char* contract, Operation op, ObjectId target, std::string payload) {
    return Effect{op, target, ContentRef::of(std::move(payload)), Reversibility::Reversible, kTrusted, contract};
}

Claim claim(std::uint64_t id) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{1};
    c.predicate = "colour";
    c.object = "red";
    c.recorded_at = 10;
    c.status = EpistemicStatus::UserAsserted;
    return c;
}

}  // namespace

TEST_CASE("a copied knowledge.retract authorisation cannot retract twice") {
    Harness h;
    const Authorized<StepSpec> a =
        h.auth({effect("knowledge.assert", Operation::Create, kScope, KnowledgeService::payload_for(ClaimId{1}))},
               kScope, Rights::Create);
    REQUIRE(h.knowledge.assert_claim(a, claim(1)).has_value());

    const Authorized<StepSpec> r =
        h.auth({effect("knowledge.retract", Operation::Write, kScope, KnowledgeService::payload_for(ClaimId{1}))},
               kScope, Rights::Write);
    const Authorized<StepSpec> copy = r;
    REQUIRE(h.knowledge.retract(r, ClaimId{1}, ClaimId{2}, 20).has_value());
    CHECK(h.knowledge.retract(copy, ClaimId{1}, ClaimId{3}, 30).error().code == KnowledgeError::Code::AlreadyApplied);
}

TEST_CASE("a copied memory.share authorisation cannot share again after unshare") {
    Harness h;
    REQUIRE(
        h.memory
            .record(h.auth({effect("memory.record", Operation::Create, kSpace, MemoryService::payload_for(ClaimId{1}))},
                           kSpace, Rights::Create),
                    claim(1), "episode")
            .has_value());
    const Authorized<StepSpec> share =
        h.auth({effect("memory.share", Operation::Write, kSpace, MemoryService::share_payload(ClaimId{1}, kBob))},
               kSpace, Rights::Write | Rights::Delegate);
    const Authorized<StepSpec> copy = share;
    REQUIRE(h.memory.share(share, ClaimId{1}, kBob).has_value());
    REQUIRE(h.memory
                .unshare(h.auth({effect("memory.unshare", Operation::Write, kSpace,
                                        MemoryService::share_payload(ClaimId{1}, kBob))},
                                kSpace, Rights::Write | Rights::Delegate),
                         ClaimId{1}, kBob)
                .has_value());
    CHECK(h.memory.share(copy, ClaimId{1}, kBob).error().code == MemoryError::Code::AlreadyApplied);
}

TEST_CASE("each effect of a multi-effect Step applies once") {
    Harness h;
    const Authorized<StepSpec> a =
        h.auth({effect("memory.record", Operation::Create, kSpace, MemoryService::payload_for(ClaimId{1})),
                effect("memory.record", Operation::Create, kSpace, MemoryService::payload_for(ClaimId{2}))},
               kSpace, Rights::Create);
    REQUIRE(h.memory.record(a, claim(1), "episode").has_value());
    REQUIRE(h.memory.record(a, claim(2), "episode").has_value());
    CHECK(h.memory.record(a, claim(1), "episode").error().code == MemoryError::Code::AlreadyApplied);
}
