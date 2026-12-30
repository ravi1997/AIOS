#include <array>
#include <optional>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr PrincipalId kUser{1};
constexpr ObjectId kScope{7};
constexpr ObjectId kOther{8};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

Claim fact(std::uint64_t id, Instant at = 10) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{100 + id};
    c.predicate = "works_at";
    c.object = "acme";
    c.recorded_at = at;
    c.status = EpistemicStatus::UserAsserted;
    return c;
}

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

    CapSet caps(ObjectId scope, Rights r) {
        CapSet set;
        set.add(*table.mint_root(kUser, scope, r));
        return set;
    }

    Authorized<StepSpec> authorize(const char* contract, Operation op, ObjectId scope, ClaimId id, Rights rights) {
        const Effect e{op,       scope,   ContentRef::of(KnowledgeService::payload_for(id)), Reversibility::Reversible,
                       kTrusted, contract};
        const StepSpec spec{StepId{1}, StepName{contract}, {e}, Budget{1, 0, 0}};
        auto auth =
            gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, caps(scope, rights), kPlenty);
        REQUIRE(auth.has_value());
        return *auth;
    }

    void know(std::uint64_t id, ObjectId scope = kScope, Instant at = 10) {
        REQUIRE(knowledge
                    .assert_claim(authorize("knowledge.assert", Operation::Create, scope, ClaimId{id}, Rights::Create),
                                  fact(id, at))
                    .has_value());
    }

    void retract(std::uint64_t id, Instant at, RetractionReason why = RetractionReason::user(),
                 ObjectId scope = kScope) {
        REQUIRE(knowledge
                    .retract(authorize("knowledge.retract", Operation::Write, scope, ClaimId{id}, Rights::Write),
                             ClaimId{id}, ClaimId{900 + id}, at, why)
                    .has_value());
    }
};

}  // namespace

TEST_CASE("retractions lists what was removed from a scope since a time, oldest first, with reasons") {
    Harness h;
    for (const std::uint64_t id : {1U, 2U, 3U, 4U}) {
        h.know(id);
    }
    h.know(5, kOther);
    // The log is append-only in record time; two retractions at 20 are listed by Claim id.
    h.retract(4, 20);
    h.retract(2, 20);
    h.retract(3, 30, RetractionReason::forgotten(ClaimId{77}));
    h.retract(5, 35, RetractionReason::user(), kOther);
    h.retract(1, 40);

    const auto all = h.knowledge.retractions(h.caps(kScope, Rights::Read), kScope, 0);
    REQUIRE(all.has_value());
    REQUIRE(all->size() == 4);
    CHECK((*all)[0].claim.id == ClaimId{2});
    CHECK((*all)[0].at == 20);
    CHECK((*all)[1].claim.id == ClaimId{4});
    CHECK((*all)[2].claim.id == ClaimId{3});
    CHECK((*all)[2].note.reason == RetractionReason::forgotten(ClaimId{77}));
    CHECK((*all)[3].claim.id == ClaimId{1});
    CHECK((*all)[3].note.retraction == ClaimId{901});
    CHECK((*all)[3].claim.object == "acme");  // the Claim as it was believed

    const auto recent = h.knowledge.retractions(h.caps(kScope, Rights::Read), kScope, 30);
    REQUIRE(recent.has_value());
    REQUIRE(recent->size() == 2);
    CHECK((*recent)[0].claim.id == ClaimId{3});
}

TEST_CASE("retractions needs Read on the scope") {
    Harness h;
    h.know(1);
    h.retract(1, 20);
    CHECK(h.knowledge.retractions(h.caps(kOther, Rights::Read), kScope, 0).error().code ==
          KnowledgeError::Code::MissingCapability);
    CHECK(h.knowledge.retractions(h.caps(kScope, Rights::Write), kScope, 0).error().code ==
          KnowledgeError::Code::MissingCapability);
}

TEST_CASE("retractions_page walks the same list in pages after a (time, id) cursor") {
    Harness h;
    for (const std::uint64_t id : {1U, 2U, 3U, 4U, 5U}) {
        h.know(id);
    }
    h.retract(4, 20);
    h.retract(2, 20);
    h.retract(3, 30);
    h.retract(1, 40);

    const CapSet read = h.caps(kScope, Rights::Read);
    const auto first = h.knowledge.retractions_page(read, kScope, 0, 2, std::nullopt);
    REQUIRE(first.has_value());
    REQUIRE(first->entries.size() == 2);
    CHECK(first->entries[0].claim.id == ClaimId{2});
    CHECK(first->entries[1].claim.id == ClaimId{4});
    REQUIRE(first->next.has_value());
    CHECK(*first->next == RetractionCursor{20, ClaimId{4}});

    // A retraction recorded later lands after the cursor; the cursor names a position, so it
    // stays valid.
    h.retract(5, 50);
    const auto second = h.knowledge.retractions_page(read, kScope, 0, 2, first->next);
    REQUIRE(second.has_value());
    REQUIRE(second->entries.size() == 2);
    CHECK(second->entries[0].claim.id == ClaimId{3});
    CHECK(second->entries[1].claim.id == ClaimId{1});
    REQUIRE(second->next.has_value());

    const auto last = h.knowledge.retractions_page(read, kScope, 0, 2, second->next);
    REQUIRE(last.has_value());
    REQUIRE(last->entries.size() == 1);
    CHECK(last->entries[0].claim.id == ClaimId{5});
    CHECK_FALSE(last->next.has_value());

    // `since` filters before paging, as in retractions.
    const auto recent = h.knowledge.retractions_page(read, kScope, 30, 10, std::nullopt);
    REQUIRE(recent.has_value());
    REQUIRE(recent->entries.size() == 3);
    CHECK(recent->entries[0].claim.id == ClaimId{3});
    CHECK_FALSE(recent->next.has_value());
}

TEST_CASE("retractions_page with limit 0 returns no entries and a cursor that does not move") {
    Harness h;
    h.know(1);
    h.retract(1, 20);
    const CapSet read = h.caps(kScope, Rights::Read);
    const auto none = h.knowledge.retractions_page(read, kScope, 0, 0, std::nullopt);
    REQUIRE(none.has_value());
    CHECK(none->entries.empty());
    CHECK(none->more);                    // entries remain...
    CHECK_FALSE(none->next.has_value());  // ...from the very start: the cursor did not move
    const auto page = h.knowledge.retractions_page(read, kScope, 0, 5, none->next);
    REQUIRE(page.has_value());
    REQUIRE(page->entries.size() == 1);
    CHECK(page->entries[0].claim.id == ClaimId{1});

    CHECK_FALSE(page->more);

    const auto empty = h.knowledge.retractions_page(read, kScope, 100, 0, std::nullopt);
    REQUIRE(empty.has_value());
    CHECK_FALSE(empty->next.has_value());
    CHECK_FALSE(empty->more);
}

TEST_CASE("a zero-limit first page does not skip a retraction keyed (0, ClaimId 0)") {
    Harness h;
    REQUIRE(h.knowledge
                .assert_claim(h.authorize("knowledge.assert", Operation::Create, kScope, ClaimId{0}, Rights::Create),
                              fact(0, 0))
                .has_value());
    REQUIRE(h.knowledge
                .retract(h.authorize("knowledge.retract", Operation::Write, kScope, ClaimId{0}, Rights::Write),
                         ClaimId{0}, ClaimId{900}, 0)
                .has_value());
    const CapSet read = h.caps(kScope, Rights::Read);
    const auto none = h.knowledge.retractions_page(read, kScope, 0, 0, std::nullopt);
    REQUIRE(none.has_value());
    CHECK(none->more);
    const auto page = h.knowledge.retractions_page(read, kScope, 0, 1, none->next);
    REQUIRE(page.has_value());
    REQUIRE(page->entries.size() == 1);
    CHECK(page->entries[0].claim.id == ClaimId{0});
    CHECK(page->entries[0].at == 0);
}

TEST_CASE("retractions_page needs Read on the scope") {
    Harness h;
    CHECK(h.knowledge.retractions_page(h.caps(kOther, Rights::Read), kScope, 0, 5, std::nullopt).error().code ==
          KnowledgeError::Code::MissingCapability);
}

TEST_CASE("retractions filters by reason kind before paging; no kinds lists every reason") {
    Harness h;
    for (const std::uint64_t id : {1U, 2U, 3U, 4U}) {
        h.know(id);
    }
    h.retract(1, 20);
    h.retract(2, 21, RetractionReason::forgotten(ClaimId{77}));
    h.retract(3, 22);
    h.retract(4, 23, RetractionReason::forgotten(ClaimId{78}));
    const CapSet read = h.caps(kScope, Rights::Read);

    constexpr std::array kSystem{RetractionReason::Kind::SourceForgotten, RetractionReason::Kind::ScopeClosed};
    const auto system = h.knowledge.retractions(read, kScope, 0, kSystem);
    REQUIRE(system.has_value());
    REQUIRE(system->size() == 2);
    CHECK((*system)[0].claim.id == ClaimId{2});
    CHECK((*system)[1].claim.id == ClaimId{4});
    CHECK(h.knowledge.retractions(read, kScope, 0)->size() == 4);

    const auto page = h.knowledge.retractions_page(read, kScope, 0, 1, std::nullopt, kSystem);
    REQUIRE(page.has_value());
    REQUIRE(page->entries.size() == 1);
    CHECK(page->entries[0].claim.id == ClaimId{2});
    const auto rest = h.knowledge.retractions_page(read, kScope, 0, 5, page->next, kSystem);
    REQUIRE(rest.has_value());
    REQUIRE(rest->entries.size() == 1);
    CHECK(rest->entries[0].claim.id == ClaimId{4});
    CHECK_FALSE(rest->next.has_value());
}

namespace {

// kScope created as a scope, kChild under it, and kGrandchild and kHidden under kChild; the
// reader never holds kHidden's root.
struct TreeHarness : Harness {
    static constexpr ObjectId kChild{20};
    static constexpr ObjectId kGrandchild{21};
    static constexpr ObjectId kHidden{22};

    TreeHarness() {
        const CapSet top = caps(kScope, Rights::Create);
        REQUIRE(create(ObjectId{1}, kScope, top).has_value());
        REQUIRE(create(kScope, kChild, top).has_value());
        REQUIRE(create(kChild, kGrandchild, top).has_value());
        REQUIRE(create(kChild, kHidden, top).has_value());
    }

    std::expected<Cap, KnowledgeError> create(ObjectId under, ObjectId scope, const CapSet& held) {
        const StepSpec spec{StepId{1},
                            StepName{"create"},
                            {Effect{Operation::Create, under, ContentRef::of(KnowledgeService::scope_payload(scope)),
                                    Reversibility::Reversible, kTrusted, "knowledge.create_scope"}},
                            Budget{1, 0, 0}};
        CapSet with = held;
        with.add(*table.mint_root(kUser, under, Rights::Create));
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, with, kPlenty);
        REQUIRE(auth.has_value());
        return knowledge.create_scope(*auth, table, scope);
    }
};

}  // namespace

TEST_CASE("retractions_tree lists a scope tree's retractions as one list, skipping scopes the caller cannot read") {
    TreeHarness h;
    h.know(1, kScope);
    h.know(2, TreeHarness::kChild);
    h.know(3, TreeHarness::kGrandchild);
    h.know(4, TreeHarness::kHidden);
    h.know(5, kOther);
    h.retract(3, 20, RetractionReason::user(), TreeHarness::kGrandchild);
    h.retract(1, 21, RetractionReason::user(), kScope);
    h.retract(4, 22, RetractionReason::user(), TreeHarness::kHidden);
    h.retract(2, 23, RetractionReason::forgotten(ClaimId{77}), TreeHarness::kChild);
    h.retract(5, 24, RetractionReason::user(), kOther);

    CapSet reader = h.caps(kScope, Rights::Read);
    reader.add(h.caps(TreeHarness::kChild, Rights::Read).caps().front());
    reader.add(h.caps(TreeHarness::kGrandchild, Rights::Read).caps().front());
    const auto tree = h.knowledge.retractions_tree(reader, kScope, 0);
    REQUIRE(tree.has_value());
    REQUIRE(tree->size() == 3);  // kHidden is skipped, kOther is outside the tree
    CHECK((*tree)[0].claim.id == ClaimId{3});
    CHECK((*tree)[0].scope == TreeHarness::kGrandchild);
    CHECK((*tree)[1].claim.id == ClaimId{1});
    CHECK((*tree)[1].scope == kScope);
    CHECK((*tree)[2].claim.id == ClaimId{2});

    constexpr std::array kForgotten{RetractionReason::Kind::SourceForgotten};
    const auto forgotten = h.knowledge.retractions_tree(reader, kScope, 0, kForgotten);
    REQUIRE(forgotten.has_value());
    REQUIRE(forgotten->size() == 1);
    CHECK(forgotten->front().claim.id == ClaimId{2});
    CHECK(h.knowledge.retractions_tree(reader, kScope, 22)->size() == 1);

    CHECK(h.knowledge.retractions_tree(h.caps(TreeHarness::kChild, Rights::Read), kScope, 0).error().code ==
          KnowledgeError::Code::MissingCapability);
    CHECK(h.knowledge.retractions_tree(reader, ObjectId{999}, 0).error().code == KnowledgeError::Code::UnknownScope);
}

TEST_CASE("an exhausted positive-limit page clears the cursor, so a caller cannot loop on it") {
    Harness h;
    h.know(1);
    h.retract(1, 20);
    const CapSet read = h.caps(kScope, Rights::Read);
    const auto page = h.knowledge.retractions_page(read, kScope, 0, 5, std::nullopt);
    REQUIRE(page.has_value());
    REQUIRE(page->entries.size() == 1);
    const RetractionCursor end{page->entries[0].at, page->entries[0].claim.id};
    const auto past = h.knowledge.retractions_page(read, kScope, 0, 5, end);
    REQUIRE(past.has_value());
    CHECK(past->entries.empty());
    CHECK_FALSE(past->more);
    CHECK_FALSE(past->next.has_value());  // the last page: nullopt, as the header promises
    const auto zero = h.knowledge.retractions_page(read, kScope, 0, 0, end);
    REQUIRE(zero.has_value());
    CHECK(zero->next.has_value());  // a zero-limit page still leaves the cursor where it was
}

TEST_CASE("scope_activity says when a scope was last written, retracted from and read (M2.90)") {
    Harness h;
    Instant clock = 0;
    const CapSet read = h.caps(kScope, Rights::Read);

    auto act = h.knowledge.scope_activity(read, kScope);
    REQUIRE(act.has_value());
    CHECK(*act == ScopeActivity{});  // nothing yet

    h.know(1, kScope, 10);
    h.know(2, kScope, 20);
    h.know(3, kOther, 30);
    h.retract(1, 40);
    act = h.knowledge.scope_activity(read, kScope);
    REQUIRE(act.has_value());
    CHECK(act->last_assert == Instant{20});  // the retraction is not an assert
    CHECK(act->last_retraction == Instant{40});
    CHECK_FALSE(act->last_read.has_value());  // no read clock: reads are not noted

    // With a read clock, query, semantic_query and find note the read on the scope they read.
    h.knowledge.set_read_clock([&clock] { return clock; });
    clock = 50;
    REQUIRE(h.knowledge.query(read, kScope, Pattern{}, AsOf{100, 100}).has_value());
    clock = 45;  // an earlier read never moves the time back
    REQUIRE(h.knowledge.find(read, ClaimId{2}).has_value());
    act = h.knowledge.scope_activity(read, kScope);
    REQUIRE(act.has_value());
    CHECK(act->last_read == Instant{50});
    clock = 60;
    REQUIRE(h.knowledge.find(read, ClaimId{2}).has_value());
    // A refused read is not a read, and reading another scope does not count.
    CHECK_FALSE(h.knowledge.query(h.caps(kOther, Rights::Write), kScope, Pattern{}, AsOf{100, 100}).has_value());
    clock = 70;
    REQUIRE(h.knowledge.query(h.caps(kOther, Rights::Read), kOther, Pattern{}, AsOf{100, 100}).has_value());
    act = h.knowledge.scope_activity(read, kScope);
    REQUIRE(act.has_value());
    CHECK(act->last_read == Instant{60});
    // Asking for activity is not itself a read.
    act = h.knowledge.scope_activity(read, kScope);
    REQUIRE(act.has_value());
    CHECK(act->last_read == Instant{60});

    CHECK(h.knowledge.scope_activity(h.caps(kScope, Rights::Write), kScope).error().code ==
          KnowledgeError::Code::MissingCapability);
}
