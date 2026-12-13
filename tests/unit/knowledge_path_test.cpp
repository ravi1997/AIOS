#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr ObjectId kScope{7};
constexpr PrincipalId kUser{1};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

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
    std::uint64_t next{1};

    CapSet held(Rights r) {
        CapSet s;
        s.add(*table.mint_root(kUser, kScope, r));
        return s;
    }

    ClaimId fact(ObjectId subject, std::string predicate, std::string object, Instant at = 10) {
        Claim c{};
        c.id = ClaimId{next++};
        c.subject = subject;
        c.predicate = std::move(predicate);
        c.object = std::move(object);
        c.valid_from = at;
        c.recorded_at = at;
        c.status = EpistemicStatus::UserAsserted;
        const Effect e{Operation::Create,         kScope,   ContentRef::of(KnowledgeService::payload_for(c.id)),
                       Reversibility::Reversible, kTrusted, "knowledge.assert"};
        auto auth = gov.authorize(
            Proposal<StepSpec>{StepSpec{StepId{1}, "assert", {e}, Budget{1, 0, 0}}, {}, {}, kTrusted, {}, JudgeId{1}},
            held(Rights::Create), kPlenty);
        REQUIRE(auth.has_value());
        REQUIRE(knowledge.assert_claim(*auth, c).has_value());
        return c.id;
    }
};

}  // namespace

TEST_CASE("object references round-trip and reject anything else") {
    CHECK(object_ref(ObjectId{42}) == "@42");
    CHECK(parse_object_ref("@42") == ObjectId{42});
    CHECK_FALSE(parse_object_ref("42").has_value());
    CHECK_FALSE(parse_object_ref("@").has_value());
    CHECK_FALSE(parse_object_ref("@4x").has_value());
    CHECK_FALSE(parse_object_ref("@99999999999999999999999").has_value());
}

TEST_CASE("a path query follows a chain of predicates through object references") {
    Harness h;
    // alice -member_of-> team1, team2; team1 -located_in-> berlin; team2 -located_in-> paris
    h.fact(ObjectId{1}, "member_of", object_ref(ObjectId{10}));
    h.fact(ObjectId{1}, "member_of", object_ref(ObjectId{11}));
    h.fact(ObjectId{1}, "member_of", "not a reference");  // ignored
    h.fact(ObjectId{10}, "located_in", object_ref(ObjectId{100}));
    h.fact(ObjectId{11}, "located_in", object_ref(ObjectId{101}));
    h.fact(ObjectId{2}, "member_of", object_ref(ObjectId{12}));
    h.fact(ObjectId{12}, "located_in", object_ref(ObjectId{102}));
    const AsOf now{.valid_at = 10, .known_at = 10};
    const std::vector<std::string> path{"member_of", "located_in"};

    auto got = h.knowledge.follow(h.held(Rights::Read), kScope, ObjectId{1}, path, now);
    REQUIRE(got.has_value());
    CHECK(*got == std::vector<ObjectId>{ObjectId{100}, ObjectId{101}});

    CHECK(*h.knowledge.follow(h.held(Rights::Read), kScope, ObjectId{1}, {}, now) ==
          std::vector<ObjectId>{ObjectId{1}});
    const std::vector<std::string> dead_end{"located_in"};
    CHECK(h.knowledge.follow(h.held(Rights::Read), kScope, ObjectId{1}, dead_end, now)->empty());
    CHECK(h.knowledge.follow(h.held(Rights::Write), kScope, ObjectId{1}, path, now).error().code ==
          KnowledgeError::Code::MissingCapability);
}

TEST_CASE("a path query is as of a time") {
    Harness h;
    h.fact(ObjectId{1}, "member_of", object_ref(ObjectId{10}), 20);
    const std::vector<std::string> path{"member_of"};
    CHECK(h.knowledge.follow(h.held(Rights::Read), kScope, ObjectId{1}, path, AsOf{.valid_at = 10, .known_at = 10})
              ->empty());
    CHECK(h.knowledge.follow(h.held(Rights::Read), kScope, ObjectId{1}, path, AsOf{.valid_at = 20, .known_at = 20})
              ->size() == 1);
}

TEST_CASE("path_claims returns the reference Claims walked, in hop order") {
    Harness h;
    const ClaimId a = h.fact(ObjectId{1}, "member_of", object_ref(ObjectId{10}));
    h.fact(ObjectId{1}, "member_of", "not a reference");  // not an edge
    const ClaimId b = h.fact(ObjectId{10}, "located_in", object_ref(ObjectId{100}));
    h.fact(ObjectId{2}, "member_of", object_ref(ObjectId{12}));       // another start
    h.fact(ObjectId{100}, "located_in", object_ref(ObjectId{1000}));  // past the path's end
    const AsOf now{.valid_at = 10, .known_at = 10};
    const std::vector<std::string> path{"member_of", "located_in"};

    auto got = h.knowledge.path_claims(h.held(Rights::Read), kScope, ObjectId{1}, path, now);
    REQUIRE(got.has_value());
    std::vector<ClaimId> walked;
    for (const Claim& c : *got) {
        walked.push_back(c.id);
    }
    CHECK(walked == std::vector<ClaimId>{a, b});
    CHECK(h.knowledge.path_claims(h.held(Rights::Read), kScope, ObjectId{1}, {}, now)->empty());
    CHECK(h.knowledge.path_claims(h.held(Rights::Write), kScope, ObjectId{1}, path, now).error().code ==
          KnowledgeError::Code::MissingCapability);
}
