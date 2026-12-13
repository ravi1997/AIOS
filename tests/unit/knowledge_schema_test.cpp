#include <string>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr ObjectId kHome{7};
constexpr ObjectId kWork{8};
constexpr PrincipalId kUser{1};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};
using Code = KnowledgeError::Code;

struct Harness {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(KnowledgeService::register_contracts(r));
        return r;
    }();
    CapTable table;
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    KnowledgeService knowledge{gov, table};

    std::expected<Authorized<StepSpec>, Denial> authorize(const char* contract, Operation op, ObjectId scope,
                                                          const std::string& payload, Rights r) {
        CapSet caps;
        caps.add(*table.mint_root(kUser, scope, r));
        const Effect e{op, scope, ContentRef::of(payload), Reversibility::Reversible, kTrusted, contract};
        return gov.authorize(
            Proposal<StepSpec>{StepSpec{StepId{1}, contract, {e}, Budget{1, 0, 0}}, {}, {}, kTrusted, {}, JudgeId{1}},
            caps, kPlenty);
    }

    std::expected<void, KnowledgeError> declare(ObjectId scope, const std::string& predicate) {
        auto a = authorize("knowledge.declare_single_valued", Operation::Write, scope,
                           KnowledgeService::schema_payload(predicate), Rights::Write);
        REQUIRE(a.has_value());
        return knowledge.declare_single_valued(*a, predicate);
    }

    std::expected<void, KnowledgeError> assert_in(ObjectId scope, std::uint64_t id, std::string value) {
        Claim c{};
        c.id = ClaimId{id};
        c.subject = ObjectId{1};
        c.predicate = "colour";
        c.object = std::move(value);
        c.recorded_at = id;
        c.status = EpistemicStatus::UserAsserted;
        auto a = authorize("knowledge.assert", Operation::Create, scope, KnowledgeService::payload_for(c.id),
                           Rights::Create);
        REQUIRE(a.has_value());
        return knowledge.assert_claim(*a, c);
    }
};

}  // namespace

TEST_CASE("a single-valued predicate declared in one scope binds only that scope") {
    Harness h;
    REQUIRE(h.declare(kHome, "colour").has_value());
    CHECK(h.knowledge.single_valued(kHome, "colour"));
    CHECK_FALSE(h.knowledge.single_valued(kWork, "colour"));

    REQUIRE(h.assert_in(kHome, 1, "red").has_value());
    CHECK(h.assert_in(kHome, 2, "blue").error().code == Code::Contradiction);

    REQUIRE(h.assert_in(kWork, 3, "red").has_value());
    CHECK(h.assert_in(kWork, 4, "blue").has_value());  // multi-valued there
}

TEST_CASE("declaring a scope's schema needs Write on that scope") {
    Harness h;
    CHECK_FALSE(h.authorize("knowledge.declare_single_valued", Operation::Write, kHome,
                            KnowledgeService::schema_payload("colour"), Rights::Read)
                    .has_value());
    auto a = h.authorize("knowledge.declare_single_valued", Operation::Write, kHome,
                         KnowledgeService::schema_payload("size"), Rights::Write);
    REQUIRE(a.has_value());
    CHECK(h.knowledge.declare_single_valued(*a, "colour").error().code == Code::NotAuthorized);  // names another
    CHECK_FALSE(h.knowledge.single_valued(kHome, "colour"));
}
