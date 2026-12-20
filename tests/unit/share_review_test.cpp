#include "aios/sim/share_review.hpp"

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/memory.hpp"

using namespace aios::core;
using namespace aios::services;
using aios::sim::ShareReview;

namespace {

constexpr PrincipalId kAlice{1};
constexpr PrincipalId kBob{2};
constexpr PrincipalId kCarol{3};
constexpr ObjectId kSpace{100};
constexpr ObjectId kBobSpace{200};
constexpr ObjectId kCarolSpace{300};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

struct Host {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(MemoryService::register_contracts(r));
        return r;
    }();
    CapTable table;
    AuditLog audit;
    Governor gov{Policy{}, contracts, table, audit};
    MemoryService memory{audit, gov, table, aios::test::kMemorySecret};

    Instant now = 0;  ///< The audit clock: when each grant is made.

    Host() {
        audit.set_clock([this] { return now; });
        REQUIRE(memory.open_space(kSpace, kAlice));
        REQUIRE(memory.open_space(kBobSpace, kBob));
        REQUIRE(memory.open_space(kCarolSpace, kCarol));
    }

    CapSet caps(ObjectId space, PrincipalId who, Rights r) {
        CapSet s;
        s.add(*table.mint_root(who, space, r));
        return s;
    }

    void apply(const char* contract, Operation op, std::string payload, Rights rights,
               const std::function<void(const Authorized<StepSpec>&)>& run) {
        StepSpec spec{StepId{1}, StepName{contract}, {}, Budget{1, 0, 0}};
        spec.effects.push_back(
            Effect{op, kSpace, ContentRef::of(std::move(payload)), Reversibility::Reversible, kTrusted, contract});
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}},
                                  caps(kSpace, kAlice, rights), kPlenty);
        REQUIRE(auth.has_value());
        run(*auth);
    }

    void record(std::uint64_t id) {
        Claim c{};
        c.id = ClaimId{id};
        c.subject = ObjectId{1};
        c.predicate = "said";
        c.object = "tea";
        c.valid_from = 0;
        c.recorded_at = 0;
        c.status = EpistemicStatus::UserAsserted;
        apply("memory.record", Operation::Create, MemoryService::payload_for(c.id), Rights::Create,
              [&](const Authorized<StepSpec>& a) { REQUIRE(memory.record(a, c, "episode").has_value()); });
    }

    void share(std::uint64_t id, PrincipalId with) {
        apply("memory.share", Operation::Write, MemoryService::share_payload(ClaimId{id}, with),
              Rights::Write | Rights::Delegate,
              [&](const Authorized<StepSpec>& a) { REQUIRE(memory.share(a, ClaimId{id}, with).has_value()); });
    }
};

}  // namespace

TEST_CASE("ShareReview names the grantees who have not recalled anything shared with them for the idle time") {
    Host h;
    h.record(1);
    h.record(2);
    h.now = 10;
    h.share(1, kBob);
    h.share(2, kCarol);
    ShareReview review{h.memory, h.caps(kSpace, kAlice, Rights::Read), 100};

    // Granted at 10: nobody has been idle for 100 yet.
    auto idle = review.review(kSpace, 100);
    REQUIRE(idle.has_value());
    CHECK(idle->empty());

    // Carol recalls at 60; Bob never does. The first review comes late, and still counts from
    // the grant (M2.87), not from when it first looked.
    REQUIRE(h.memory.recall(h.caps(kCarolSpace, kCarol, Rights::Read), kCarolSpace, {}, 60).has_value());
    ShareReview late{h.memory, h.caps(kSpace, kAlice, Rights::Read), 100};
    idle = late.review(kSpace, 110);
    REQUIRE(idle.has_value());
    CHECK(*idle == std::vector{kBob});
    idle = review.review(kSpace, 160);
    REQUIRE(idle.has_value());
    CHECK(*idle == std::vector{kBob, kCarol});  // by principal

    // The grant to Bob ends and comes back at 180: the review counts from the new grant.
    h.apply("memory.unshare", Operation::Write, MemoryService::share_payload(ClaimId{1}, kBob),
            Rights::Write | Rights::Delegate,
            [&](const Authorized<StepSpec>& a) { REQUIRE(h.memory.unshare(a, ClaimId{1}, kBob).has_value()); });
    idle = review.review(kSpace, 170);
    REQUIRE(idle.has_value());
    CHECK(*idle == std::vector{kCarol});
    h.now = 180;
    h.share(1, kBob);
    idle = review.review(kSpace, 270);
    REQUIRE(idle.has_value());
    CHECK(*idle == std::vector{kCarol});
    idle = review.review(kSpace, 280);
    REQUIRE(idle.has_value());
    CHECK(*idle == std::vector{kBob, kCarol});

    CHECK(review.review(kBobSpace, 300).error().code == MemoryError::Code::MissingCapability);
}
