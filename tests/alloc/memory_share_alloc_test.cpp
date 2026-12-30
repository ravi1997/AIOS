// An allocation failure inside share/unshare (M2.75) must never leave a grant changed without
// its share_history event: the history is reserved before the live grant changes.

#include <algorithm>
#include <cstddef>
#include <new>
#include <optional>
#include <string>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/memory.hpp"
#include "alloc_counter.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr PrincipalId kAlice{1};
constexpr PrincipalId kBob{2};
constexpr ObjectId kAliceSpace{100};
constexpr ObjectId kBobSpace{200};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

CapTable& table() {
    static CapTable t;
    return t;
}

CapSet caps(ObjectId space, Rights r, PrincipalId by) {
    CapSet set;
    set.add(*table().mint_root(by, space, r));
    return set;
}

struct Harness {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(MemoryService::register_contracts(r));
        return r;
    }();
    AuditLog audit;
    Governor gov{Policy{}, contracts, table(), audit};
    MemoryService memory{audit, gov, table(), aios::test::kMemorySecret};

    Harness() {
        REQUIRE(memory.open_space(kAliceSpace, kAlice));
        REQUIRE(memory.open_space(kBobSpace, kBob));
        Claim c{};
        c.id = ClaimId{1};
        c.subject = ObjectId{1};
        c.predicate = "said";
        c.object = "tea";
        c.valid_from = 10;
        c.recorded_at = 10;
        c.status = EpistemicStatus::UserAsserted;
        auto auth = authorize("memory.record", Operation::Create, MemoryService::payload_for(c.id), Rights::Create);
        REQUIRE(memory.record(auth, c, "episode").has_value());
    }

    Authorized<StepSpec> authorize(const ContractId& contract, Operation op, std::string payload, Rights r) {
        StepSpec spec{StepId{1}, StepName{contract.view()}, {}, Budget{1, 0, 0}};
        spec.effects.push_back(
            Effect{op, kAliceSpace, ContentRef::of(std::move(payload)), Reversibility::Reversible, kTrusted, contract});
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}},
                                  caps(kAliceSpace, r, kAlice), kPlenty, std::nullopt);
        REQUIRE(auth.has_value());
        return *std::move(auth);
    }

    bool bob_has_grant() {
        auto seen = memory.recall(caps(kBobSpace, Rights::Read, kBob), kBobSpace, {}, 20);
        REQUIRE(seen.has_value());
        return !seen->empty();
    }

    /// Every grant Bob sees names the decision that gave it (M2.83): none is half-recorded.
    bool attribution_whole() {
        auto shared = memory.shared_into(caps(kBobSpace, Rights::Read, kBob), kBobSpace, 20);
        REQUIRE(shared.has_value());
        return std::ranges::all_of(*shared, [](const SharedEntry& e) { return e.granted.has_value(); });
    }

    std::size_t events() {
        auto history = memory.share_history(caps(kAliceSpace, Rights::Read, kAlice), kAliceSpace);
        REQUIRE(history.has_value());
        return history->size();
    }
};

// Fails the n-th allocation of `call` for n = 0, 1, ... until it succeeds, with a fresh
// authorization each time (made before the failure is armed); after each failure the grant and
// the history must still agree. Returns how many allocations were failed.
template <typename Authorize, typename Call>
std::size_t fail_each_allocation(Harness& h, Authorize authorize, Call call) {
    for (std::size_t n = 0;; ++n) {
        const bool had_grant = h.bob_has_grant();
        const std::size_t before = h.events();
        bool threw = false;
        const Authorized<StepSpec> auth = authorize();
        {
            FailAllocation fail{n};
            try {
                call(auth);
            } catch (const std::bad_alloc&) {
                threw = true;
            }
        }
        if (!threw) {
            return n;
        }
        CAPTURE(n);
        CHECK(h.bob_has_grant() == had_grant);  // nothing changed...
        CHECK(h.events() == before);            // ...and nothing was listed
        CHECK(h.attribution_whole());
    }
}

}  // namespace

TEST_CASE("a failed allocation in share or unshare never leaves a grant without its history event") {
    Harness h;
    const std::size_t share_points = fail_each_allocation(
        h,
        [&h] {
            return h.authorize("memory.share", Operation::Write, MemoryService::share_payload(ClaimId{1}, kBob),
                               Rights::Write | Rights::Delegate);
        },
        [&h](const Authorized<StepSpec>& auth) { (void)h.memory.share(auth, ClaimId{1}, kBob, std::nullopt); });
    CHECK(share_points > 0);
    CHECK(h.bob_has_grant());
    CHECK(h.events() == 1);

    const std::size_t unshare_points = fail_each_allocation(
        h,
        [&h] {
            return h.authorize("memory.unshare", Operation::Write, MemoryService::share_payload(ClaimId{1}, kBob),
                               Rights::Write | Rights::Delegate);
        },
        [&h](const Authorized<StepSpec>& auth) { (void)h.memory.unshare(auth, ClaimId{1}, kBob); });
    CHECK(unshare_points > 0);
    CHECK_FALSE(h.bob_has_grant());
    CHECK(h.events() == 2);
}

TEST_CASE("a failed allocation in recall notes no recall of any shared record (review of #655)") {
    Harness h;
    Claim c{};
    c.id = ClaimId{2};
    c.subject = ObjectId{1};
    c.predicate = "said";
    c.object = "coffee";
    c.valid_from = 10;
    c.recorded_at = 10;
    c.status = EpistemicStatus::UserAsserted;
    REQUIRE(
        h.memory
            .record(h.authorize("memory.record", Operation::Create, MemoryService::payload_for(c.id), Rights::Create),
                    c, "episode")
            .has_value());
    for (const std::uint64_t id : {1U, 2U}) {
        REQUIRE(h.memory.share(
            h.authorize("memory.share", Operation::Write, MemoryService::share_payload(ClaimId{id}, kBob),
                        Rights::Write | Rights::Delegate),
            ClaimId{id}, kBob, std::nullopt));
    }
    const CapSet bob = caps(kBobSpace, Rights::Read, kBob);
    const CapSet alice = caps(kAliceSpace, Rights::Read, kAlice);
    const auto recalled = [&] {
        auto grants = h.memory.shared_with(alice, kAliceSpace, kBob);
        REQUIRE(grants.has_value());
        return std::ranges::count_if(*grants, [](const GrantEntry& g) { return g.last_recall.has_value(); });
    };
    for (std::size_t n = 0;; ++n) {
        bool threw = false;
        {
            FailAllocation fail{n};
            try {
                (void)h.memory.recall(bob, kBobSpace, {}, 15);
            } catch (const std::bad_alloc&) {
                threw = true;
            }
        }
        if (!threw) {
            break;
        }
        CAPTURE(n);
        CHECK(recalled() == 0);  // all or nothing: a failed recall noted no record
    }
    CHECK(recalled() == 2);
}
