#include "aios/sim/review_inbox.hpp"

#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/event_queue.hpp"

using namespace aios::core;
using namespace aios::services;
using aios::sim::EventQueue;
using aios::sim::RetentionReview;
using aios::sim::ReviewInbox;
using aios::sim::ScopeReview;
using aios::sim::ShareReviewSweep;
using Kind = ReviewInbox::Item::Kind;

namespace {

constexpr ObjectId kSpace{100};
constexpr ObjectId kScope{70};
constexpr PrincipalId kBob{2};

struct Host {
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
    EventQueue queue;
    ShareReviewSweep shares{queue, memory, CapSet{}, 100, 50};
    ScopeReview scopes{queue, knowledge, CapSet{}, 100, 50};
    RetentionReview retention{queue, memory, CapSet{}, 100, 50};
};

}  // namespace

TEST_CASE("ReviewInbox lists every review's suggestions, unused longest first, and routes decisions back (M2.96)") {
    Host h;
    // Seed the reviews as if their sweeps had found these (restore trusts nothing until a sweep).
    h.shares.restore({{{kSpace, kBob, 30}}, {}});
    h.scopes.restore({{{kScope, 10}}, {}});
    h.retention.restore({{{kSpace, ClaimId{5}, 20}, {kSpace, ClaimId{6}, 30}}, {}});
    ReviewInbox inbox{&h.shares, &h.scopes, &h.retention};

    const auto items = inbox.items();
    REQUIRE(items.size() == 4);
    CHECK(items[0] == ReviewInbox::Item{Kind::Scope, kScope, std::nullopt, std::nullopt, 10});
    CHECK(items[1] == ReviewInbox::Item{Kind::Retention, kSpace, std::nullopt, ClaimId{5}, 20});
    CHECK(items[2] == ReviewInbox::Item{Kind::Share, kSpace, kBob, std::nullopt, 30});  // Share before Retention
    CHECK(items[3].record == ClaimId{6});

    // Decisions go to the review that made the item.
    CHECK(inbox.dismiss(items[0]));
    CHECK(inbox.dismiss(items[2]));
    CHECK(inbox.dismiss(items[3]));
    CHECK_FALSE(inbox.dismiss(items[3]));  // no longer pending
    CHECK(h.scopes.dismissed().size() == 1);
    CHECK(h.shares.dismissed().size() == 1);
    CHECK(h.retention.pending().size() == 1);
    CHECK(inbox.items() == std::vector{items[1]});
    CHECK(inbox.dismissed() == std::vector{items[0], items[2], items[3]});

    CHECK(inbox.reconsider(items[2]));
    CHECK_FALSE(inbox.reconsider(items[2]));
    CHECK(inbox.dismissed() == std::vector{items[0], items[3]});

    // An absent review has no items and accepts no decisions.
    ReviewInbox scopes_only{nullptr, &h.scopes, nullptr};
    CHECK(scopes_only.items().empty());
    CHECK(scopes_only.dismissed() == std::vector{items[0]});
    CHECK_FALSE(scopes_only.dismiss(items[1]));
    CHECK_FALSE(scopes_only.reconsider(items[3]));
}
