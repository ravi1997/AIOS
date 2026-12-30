#include "aios/sim/review_inbox.hpp"

#include <algorithm>
#include <string>
#include <utility>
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

constexpr PrincipalId kAlice{1};
constexpr PrincipalId kBob{2};
constexpr ObjectId kSpace{100};
constexpr ObjectId kBobSpace{200};
constexpr ObjectId kParent{7};
constexpr ObjectId kScope{70};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

/// Real services holding what the reviews find, so every item comes from a sweep.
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
    Instant now = 0;  ///< The audit clock: when each grant is made.
    CapSet roots;     ///< Every scope created.

    Host() {
        audit.set_clock([this] { return now; });
        REQUIRE(memory.open_space(kSpace, kAlice));
        REQUIRE(memory.open_space(kBobSpace, kBob));
    }

    CapSet caps(ObjectId target, PrincipalId who, Rights r) {
        CapSet set;
        set.add(*table.mint_root(who, target, r));
        return set;
    }

    Authorized<StepSpec> authorize(const char* contract, Operation op, ObjectId target, std::string payload,
                                   const CapSet& held) {
        const Effect e{op, target, ContentRef::of(std::move(payload)), Reversibility::Reversible, kTrusted, contract};
        const StepSpec spec{StepId{1}, StepName{contract}, {e}, Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held, kPlenty);
        REQUIRE(auth.has_value());
        return *auth;
    }

    void record(std::uint64_t id, Instant at, std::vector<ClaimId> cites = {}) {
        Claim c{};
        c.id = ClaimId{id};
        c.subject = ObjectId{1};
        c.predicate = "said";
        c.object = "tea";
        c.valid_from = at;
        c.recorded_at = at;
        c.status = cites.empty() ? EpistemicStatus::UserAsserted : EpistemicStatus::ModelInferred;
        c.provenance.evidence_claims = std::move(cites);
        REQUIRE(memory
                    .record(authorize("memory.record", Operation::Create, kSpace, MemoryService::payload_for(c.id),
                                      caps(kSpace, kAlice, Rights::Create)),
                            c, "episode")
                    .has_value());
    }

    void share(std::uint64_t id, PrincipalId with) {
        REQUIRE(memory
                    .share(authorize("memory.share", Operation::Write, kSpace,
                                     MemoryService::share_payload(ClaimId{id}, with),
                                     caps(kSpace, kAlice, Rights::Write | Rights::Delegate)),
                           ClaimId{id}, with)
                    .has_value());
    }

    void create(ObjectId scope) {
        auto root = knowledge.create_scope(
            authorize("knowledge.create_scope", Operation::Create, kParent, KnowledgeService::scope_payload(scope),
                      caps(kParent, kAlice, Rights::Create)),
            table, scope);
        REQUIRE(root.has_value());
        roots.add(*root);
    }

    void know(std::uint64_t id, ObjectId scope, Instant at) {
        Claim c{};
        c.id = ClaimId{id};
        c.subject = ObjectId{100 + id};
        c.predicate = "works_at";
        c.object = "acme";
        c.recorded_at = at;
        c.status = EpistemicStatus::UserAsserted;
        REQUIRE(knowledge
                    .assert_claim(authorize("knowledge.assert", Operation::Create, scope,
                                            KnowledgeService::payload_for(c.id), roots),
                                  c)
                    .has_value());
    }
};

/// The three reviews over a Host where, at 200: the scope is unused since 10, record 5 since
/// 20, Bob's grant since 30 and record 6 since 30.
struct Reviews {
    ShareReviewSweep shares;
    ScopeReview scopes;
    RetentionReview retention;

    explicit Reviews(Host& h)
        : shares{h.queue, h.memory, h.caps(kSpace, kAlice, Rights::Read), 100, 50},
          scopes{h.queue, h.knowledge, h.roots, 100, 50},
          retention{h.queue, h.memory, h.caps(kSpace, kAlice, Rights::Read), 100, 50} {}

    static Host& seed(Host& h) {
        h.create(kScope);
        h.know(1, kScope, 10);
        h.record(5, 20);
        h.record(6, 30);
        h.now = 30;
        h.share(5, kBob);
        return h;
    }

    void sweep(Instant now) {
        shares.sweep(now);
        scopes.sweep(now);
        retention.sweep(now);
    }
};

}  // namespace

TEST_CASE("ReviewInbox lists every review's suggestions, unused longest first, and routes decisions back (M2.96)") {
    Host h;
    Reviews r{Reviews::seed(h)};
    r.sweep(200);
    ReviewInbox inbox{&r.shares, &r.scopes, &r.retention};

    const auto items = inbox.items();
    REQUIRE(items.size() == 4);
    CHECK(items[0] == ReviewInbox::Item{Kind::Scope, kScope, std::nullopt, std::nullopt, 10});
    CHECK(items[1] == ReviewInbox::Item{Kind::Retention, kSpace, std::nullopt, ClaimId{5}, 20});
    REQUIRE(items[2].grants.size() == 1);  // the one grant decision Bob is idle under (M2.88a)
    CHECK(items[2] == ReviewInbox::Item{Kind::Share, kSpace, kBob, std::nullopt, 30, items[2].grants});  // Share first
    CHECK(items[3].record == ClaimId{6});

    // Decisions go to the review that made the item.
    CHECK(inbox.dismiss(items[0]));
    CHECK(inbox.dismiss(items[2]));
    CHECK(inbox.dismiss(items[3]));
    CHECK_FALSE(inbox.dismiss(items[3]));  // no longer pending
    CHECK(r.scopes.dismissed().size() == 1);
    CHECK(r.shares.dismissed().size() == 1);
    CHECK(r.retention.pending().size() == 1);
    CHECK(inbox.items() == std::vector{items[1]});
    CHECK(inbox.dismissed() == std::vector{items[0], items[2], items[3]});

    CHECK(inbox.reconsider(items[2]));
    CHECK_FALSE(inbox.reconsider(items[2]));
    CHECK(inbox.dismissed() == std::vector{items[0], items[3]});

    // An absent review has no items and accepts no decisions.
    ReviewInbox scopes_only{nullptr, &r.scopes, nullptr};
    CHECK(scopes_only.items().empty());
    CHECK(scopes_only.dismissed() == std::vector{items[0]});
    CHECK_FALSE(scopes_only.dismiss(items[1]));
    CHECK_FALSE(scopes_only.reconsider(items[3]));
}

TEST_CASE("ReviewInbox refuses a decision on an item that has since been replaced (review of #666)") {
    Host h;
    Reviews r{Reviews::seed(h)};
    r.sweep(200);
    ReviewInbox inbox{&r.shares, &r.scopes, &r.retention};
    const auto before = inbox.items();
    REQUIRE(before.size() == 4);
    const ReviewInbox::Item stale = before[2];  // Bob, unused since 30
    REQUIRE(stale.kind == Kind::Share);

    // Bob uses the grant at 210, goes idle again, and a later sweep suggests him anew.
    REQUIRE(h.memory.recall(h.caps(kBobSpace, kBob, Rights::Read), kBobSpace, {}, 210).has_value());
    r.sweep(400);
    const ReviewInbox::Item fresh{Kind::Share, kSpace, kBob, std::nullopt, 210, stale.grants};
    REQUIRE(std::ranges::contains(inbox.items(), fresh));

    // The user acted on what they saw before: that is not the suggestion standing now.
    CHECK_FALSE(inbox.dismiss(stale));
    CHECK(std::ranges::contains(inbox.items(), fresh));
    CHECK(inbox.dismiss(fresh));
    CHECK_FALSE(inbox.reconsider(stale));
    CHECK(inbox.reconsider(fresh));
}

TEST_CASE("ReviewInbox proposes the Plan that acts on a pending item, and nothing for a stale one (M2.103)") {
    Host h;
    Reviews r{Reviews::seed(h)};
    r.sweep(200);
    ReviewInbox inbox{&r.shares, &r.scopes, &r.retention};
    const auto items = inbox.items();
    REQUIRE(items.size() == 4);

    // Scope: close the tree, retracting its believed Claim.
    const auto scope = inbox.propose(items[0], GoalId{9}, StepId{40}, 200);
    REQUIRE(scope.has_value());
    CHECK(scope->goal == GoalId{9});
    REQUIRE(scope->steps.size() == 1);
    CHECK(scope->steps[0].id == StepId{40});
    CHECK(scope->steps[0].effects.size() == 2);  // close_scope + one retract

    // Share: drop every grant to Bob.
    const auto share = inbox.propose(items[2], GoalId{9}, StepId{50}, 200);
    REQUIRE(share.has_value());
    REQUIRE(share->steps.size() == 1);
    REQUIRE(share->steps[0].effects.size() == 1);
    CHECK(share->steps[0].effects[0].contract == "memory.unshare");
    CHECK(share->steps[0].effects[0].payload == ContentRef::of(MemoryService::share_payload(ClaimId{5}, kBob)));

    // Retention: one memory.forget Step, which only the user's approval lets through.
    const auto forget = inbox.propose(items[1], GoalId{9}, StepId{60}, 200);
    REQUIRE(forget.has_value());
    REQUIRE(forget->steps.size() == 1);
    const StepSpec& step = forget->steps[0];
    CHECK(step.id == StepId{60});
    REQUIRE(step.effects.size() == 1);
    CHECK(step.effects[0].contract == "memory.forget");
    CHECK(step.effects[0].target == kSpace);
    CHECK(step.effects[0].reversibility == Reversibility::Irreversible);
    const CapSet del = h.caps(kSpace, kAlice, Rights::Delete);
    const Proposal<StepSpec> proposal{step, {}, {}, kTrusted, {}, JudgeId{1}};
    CHECK_FALSE(h.gov.authorize(proposal, del, kPlenty).has_value());
    const auto auth = h.gov.authorize(proposal, del, kPlenty, UserApproval{StepId{60}, kAlice});
    REQUIRE(auth.has_value());
    REQUIRE(h.memory.forget(*auth, ClaimId{5}).has_value());

    // Nothing for an item that is not pending now: dismissed, or gone at the next sweep.
    CHECK(inbox.dismiss(items[3]));
    const auto dismissed = inbox.propose(items[3], GoalId{9}, StepId{70}, 200);
    REQUIRE_FALSE(dismissed.has_value());
    CHECK(dismissed.error().code == ReviewInbox::ProposeError::Code::NotPending);
    CHECK_FALSE(inbox.propose(items[1], GoalId{9}, StepId{70}, 250).has_value());  // record 5 forgotten
    ReviewInbox none{nullptr, nullptr, nullptr};
    CHECK_FALSE(none.propose(items[0], GoalId{9}, StepId{70}, 250).has_value());
}

TEST_CASE(
    "ReviewInbox proposes nothing that would forget a record the user kept, nor on stale activity (review of #673)") {
    Host h;
    h.record(5, 20);
    h.record(6, 20, {ClaimId{5}});  // inferred from 5: forgetting 5 forgets 6
    Reviews r{h};
    r.sweep(200);
    ReviewInbox inbox{&r.shares, &r.scopes, &r.retention};
    const ReviewInbox::Item root{Kind::Retention, kSpace, std::nullopt, ClaimId{5}, 20};
    const ReviewInbox::Item dependent{Kind::Retention, kSpace, std::nullopt, ClaimId{6}, 20};
    REQUIRE(inbox.items() == std::vector{root, dependent});

    // Keeping 6 withdraws 5 at once: its forgetting would take 6 along.
    REQUIRE(inbox.dismiss(dependent));
    CHECK(inbox.items().empty());
    const auto kept = inbox.propose(root, GoalId{9}, StepId{60}, 200);
    REQUIRE_FALSE(kept.has_value());
    CHECK(kept.error().code == ReviewInbox::ProposeError::Code::NotPending);

    // Activity since the last sweep counts: propose sweeps first.
    REQUIRE(inbox.reconsider(dependent));
    r.sweep(300);
    REQUIRE(std::ranges::contains(inbox.items(), root));
    REQUIRE(h.memory.recall(h.caps(kSpace, kAlice, Rights::Read), kSpace, {}, 310).has_value());
    CHECK_FALSE(inbox.propose(root, GoalId{9}, StepId{60}, 320).has_value());
}

TEST_CASE("ReviewInbox::snooze dismisses an item until a time (M2.110)") {
    Host h;
    Reviews r{Reviews::seed(h)};
    r.sweep(200);
    ReviewInbox inbox{&r.shares, &r.scopes, &r.retention};
    const auto items = inbox.items();
    REQUIRE(items.size() == 4);
    for (const auto& item : items) {
        CHECK(inbox.snooze(item, 400));
        CHECK(inbox.snoozed_until(item) == 400);
    }
    CHECK_FALSE(inbox.snooze(items[0], 500));  // no longer pending
    r.sweep(399);
    CHECK(inbox.items().empty());
    r.sweep(400);
    CHECK(inbox.items().size() == 4);  // all still unused: suggested again
    CHECK(inbox.dismissed().empty());
}

TEST_CASE("ReviewInbox::propose with a precheck refuses a Plan the Governor would deny (M2.114)") {
    Host h;
    Reviews r{Reviews::seed(h)};
    r.sweep(200);
    ReviewInbox inbox{&r.shares, &r.scopes, &r.retention};
    const auto items = inbox.items();
    REQUIRE(items.size() == 4);
    REQUIRE(items[1].kind == Kind::Retention);
    const ReviewInbox::Precheck read_only{&h.gov, h.caps(kSpace, kAlice, Rights::Read), kPlenty};

    // Reading is not enough to forget: refused up front, with the Governor's reason, and audited.
    const auto before = h.audit.entries().size();
    const auto denied = inbox.propose(items[1], GoalId{9}, StepId{60}, 200, read_only);
    REQUIRE_FALSE(denied.has_value());
    CHECK(denied.error().code == ReviewInbox::ProposeError::Code::Denied);
    REQUIRE(denied.error().denial.has_value());
    CHECK(denied.error().denial->reason == DenialReason::MissingCapability);
    CHECK(h.audit.entries().size() > before);

    // With Delete the same Plan passes the precheck (Prechecked, nothing runs); the forget still
    // needs its own approval when it is authorised.
    const ReviewInbox::Precheck can_delete{&h.gov, h.caps(kSpace, kAlice, Rights::Delete), kPlenty};
    const auto plan = inbox.propose(items[1], GoalId{9}, StepId{60}, 200, can_delete);
    REQUIRE(plan.has_value());
    CHECK(h.audit.entries().back().verdict == Verdict::Prechecked);

    // Over budget: refused as the Governor's OverBudget.
    const ReviewInbox::Precheck poor{&h.gov, h.caps(kSpace, kAlice, Rights::Delete), Budget{0, 0, 0}};
    const auto broke = inbox.propose(items[1], GoalId{9}, StepId{60}, 200, poor);
    REQUIRE_FALSE(broke.has_value());
    REQUIRE(broke.error().denial.has_value());
    CHECK(broke.error().denial->reason == DenialReason::OverBudget);
}
