#include <algorithm>
#include <functional>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/context.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/services/memory.hpp"
#include "aios/services/vector_index.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr PrincipalId kAlice{1};
constexpr ObjectId kScope{7};
constexpr ObjectId kSpace{100};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

Claim claim(std::uint64_t id, std::string object, Instant at) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{id};
    c.predicate = "about";
    c.object = std::move(object);
    c.recorded_at = at;
    return c;
}

CapTable& table() {
    static CapTable t;
    return t;
}

CapSet held(ObjectId target, Rights r) {
    CapSet set;
    set.add(*table().mint_root(kAlice, target, r));
    return set;
}

struct Harness {
    HashingEmbedder embedder{256};
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(KnowledgeService::register_contracts(r));
        REQUIRE(MemoryService::register_contracts(r));
        return r;
    }();
    AuditLog audit;
    Governor gov{Policy{}, contracts, table(), audit};
    KnowledgeService knowledge{gov, table(), embedder};
    MemoryService memory{audit, gov, table(), aios::test::kMemorySecret};
    ContextService context{knowledge, memory, embedder};

    Harness() { REQUIRE(memory.open_space(kSpace, kAlice)); }

    void write(const ContractId& contract, Operation op, ClaimId arg, ObjectId scope, Rights r,
               const std::function<void(const Authorized<StepSpec>&)>& apply) {
        const StepSpec spec{StepId{arg.v},
                            StepName{contract.view()},
                            {Effect{op, scope, ContentRef::of(KnowledgeService::payload_for(arg)),
                                    Reversibility::Reversible, kTrusted, contract}},
                            Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held(scope, r), kPlenty);
        REQUIRE(auth.has_value());
        apply(*auth);
    }

    void know(const Claim& c) {
        write("knowledge.assert", Operation::Create, c.id, kScope, Rights::Create,
              [&](const Authorized<StepSpec>& a) { REQUIRE(knowledge.assert_claim(a, c).has_value()); });
    }

    void remember(Claim c, ObjectId space = kSpace, const char* kind = "episode") {
        c.valid_from = c.recorded_at;
        c.status = EpistemicStatus::UserAsserted;
        const StepSpec spec{StepId{c.id.v},
                            StepName{"memory.record"},
                            {Effect{Operation::Create, space, ContentRef::of(MemoryService::payload_for(c.id)),
                                    Reversibility::Reversible, kTrusted, "memory.record"}},
                            Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}},
                                  held(space, Rights::Create), kPlenty);
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, kind).has_value());
    }

    void retract(std::uint64_t id, std::uint64_t retraction) {
        write("knowledge.retract", Operation::Write, ClaimId{id}, kScope, Rights::Write,
              [&](const Authorized<StepSpec>& a) {
                  REQUIRE(knowledge.retract(a, ClaimId{id}, ClaimId{retraction}, 10).has_value());
              });
    }

    void forget(std::uint64_t id) {
        const StepSpec spec{StepId{500 + id},
                            StepName{"memory.forget"},
                            {Effect{Operation::Delete, kSpace, ContentRef::of(MemoryService::payload_for(ClaimId{id})),
                                    Reversibility::Irreversible, kTrusted, "memory.forget"}},
                            Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}},
                                  held(kSpace, Rights::Delete), kPlenty, UserApproval{StepId{500 + id}, kAlice});
        REQUIRE(auth.has_value());
        REQUIRE(memory.forget(*auth, ClaimId{id}).has_value());
    }
};

}  // namespace

TEST_CASE("stale lists the sources of a view that are no longer believed or no longer remembered") {
    Harness h;
    h.know(claim(1, "kitchen is red", 1));
    h.know(claim(2, "hall is blue", 2));
    h.remember(claim(11, "said tea", 3));
    h.remember(claim(12, "said coffee", 4));
    const CapSet scope_caps = held(kScope, Rights::Read);
    CapSet caps = held(kSpace, Rights::Read);
    caps.add(scope_caps.caps().front());
    ContextQuery q;
    q.knowledge_scopes = {kScope};
    q.memory_spaces = {kSpace};
    q.now = 10;
    q.budget = kPlenty;
    auto view = h.context.assemble(caps, GoalId{1}, StepId{1}, q);
    REQUIRE(view.has_value());
    REQUIRE(h.context.view(*view)->claims().size() == 4);

    auto fresh = h.context.stale(caps, *view);
    REQUIRE(fresh.has_value());
    CHECK(fresh->empty());

    h.retract(2, 90);
    h.forget(11);
    auto stale = h.context.stale(caps, *view);
    REQUIRE(stale.has_value());
    CHECK(*stale == std::vector<ClaimId>{ClaimId{2}, ClaimId{11}});  // by id
    // The view itself is a snapshot: it still holds what it was built from.
    CHECK(h.context.view(*view)->claims().size() == 4);

    // A requester who can no longer read a scope sees its Claims as stale too.
    auto narrow = h.context.stale(held(kSpace, Rights::Read), *view);
    REQUIRE(narrow.has_value());
    CHECK(narrow->size() == 3);

    REQUIRE(h.context.release(*view));
    CHECK_FALSE(h.context.stale(caps, *view).has_value());
}

TEST_CASE("stale_sources says why each source went: forgotten, retracted with its reason, or unavailable") {
    Harness h;
    h.know(claim(1, "kitchen is red", 1));
    h.know(claim(2, "hall is blue", 2));
    h.remember(claim(11, "said tea", 3));
    CapSet caps = held(kSpace, Rights::Read);
    caps.add(held(kScope, Rights::Read).caps().front());
    ContextQuery q;
    q.knowledge_scopes = {kScope};
    q.memory_spaces = {kSpace};
    q.now = 10;
    q.budget = kPlenty;
    auto view = h.context.assemble(caps, GoalId{1}, StepId{1}, q);
    REQUIRE(view.has_value());

    h.retract(2, 90);
    const AuditId retracted_by{h.audit.count()};  // the retracting Step's decision
    h.forget(11);
    const AuditId tombstone{h.audit.count()};
    CHECK(h.memory.tombstone_of(ClaimId{11}) == tombstone);
    CHECK_FALSE(h.memory.tombstone_of(ClaimId{2}).has_value());
    const auto sources = h.context.stale_sources(caps, *view);
    REQUIRE(sources.has_value());
    REQUIRE(sources->size() == 2);
    CHECK((*sources)[0].id == ClaimId{2});
    CHECK((*sources)[0].why == StaleSource::Why::Retracted);
    CHECK((*sources)[0].reason == std::optional{RetractionReason::user()});
    CHECK((*sources)[0].audit == retracted_by);
    CHECK((*sources)[1].audit == tombstone);
    CHECK((*sources)[1].id == ClaimId{11});
    CHECK((*sources)[1].why == StaleSource::Why::Forgotten);
    CHECK_FALSE((*sources)[1].reason.has_value());

    // Without Read on the scope, the caller learns only that its Claims are unavailable.
    const auto narrow = h.context.stale_sources(held(kSpace, Rights::Read), *view);
    REQUIRE(narrow.has_value());
    REQUIRE(narrow->size() == 3);
    CHECK((*narrow)[0].why == StaleSource::Why::Unavailable);
    CHECK((*narrow)[1].why == StaleSource::Why::Unavailable);
    CHECK_FALSE((*narrow)[1].reason.has_value());
    CHECK_FALSE((*narrow)[1].audit.has_value());  // nothing about why it went
    CHECK((*narrow)[2].audit == tombstone);
    CHECK((*narrow)[2].why == StaleSource::Why::Forgotten);
}

TEST_CASE("refresh rebuilds a view only when it went stale, for the same Goal and Step, and audits it") {
    Harness h;
    h.context.record_to(h.audit);
    h.know(claim(1, "kitchen is red", 1));
    h.know(claim(2, "hall is blue", 2));
    h.remember(claim(11, "said tea", 3));
    CapSet caps = held(kSpace, Rights::Read);
    caps.add(held(kScope, Rights::Read).caps().front());
    ContextQuery q;
    q.knowledge_scopes = {kScope};
    q.memory_spaces = {kSpace};
    q.now = 10;
    q.budget = kPlenty;
    auto first = h.context.assemble(caps, GoalId{4}, StepId{9}, q);
    REQUIRE(first.has_value());

    const std::size_t audited = h.audit.entries().size();
    auto same = h.context.refresh(caps, *first, q);
    REQUIRE(same.has_value());
    CHECK(*same == *first);  // nothing stale: the view is kept, nothing audited
    CHECK(h.audit.entries().size() == audited);

    h.retract(2, 90);
    const std::size_t before = h.audit.entries().size();
    auto rebuilt = h.context.refresh(caps, *first, q);
    REQUIRE(rebuilt.has_value());
    CHECK(*rebuilt != *first);
    CHECK(h.context.view(*first) == nullptr);  // the stale view is released
    REQUIRE(h.context.view(*rebuilt) != nullptr);
    CHECK(h.context.view(*rebuilt)->claims().size() == 2);
    CHECK(h.context.stale(caps, *rebuilt)->empty());
    CHECK(h.context.live_views() == 1);
    REQUIRE(h.audit.entries().size() == before + 1);
    const AuditRecord& r = h.audit.entries().back();
    CHECK(r.contract.view() == "context.assemble");
    CHECK(r.step == StepId{9});
    CHECK(r.args == h.context.digest(*rebuilt));

    CHECK(h.context.refresh(caps, *first, q).error() == ContextError::UnknownView);
}

TEST_CASE("refresh_goal refreshes every live view of one Goal and maps old to new view ids") {
    Harness h;
    h.context.record_to(h.audit);
    h.know(claim(1, "kitchen is red", 1));
    h.know(claim(2, "hall is blue", 2));
    h.remember(claim(11, "said tea", 3));
    CapSet caps = held(kSpace, Rights::Read);
    caps.add(held(kScope, Rights::Read).caps().front());
    ContextQuery knowledge_only;
    knowledge_only.knowledge_scopes = {kScope};
    knowledge_only.now = 10;
    knowledge_only.budget = kPlenty;
    ContextQuery memory_only = knowledge_only;
    memory_only.knowledge_scopes = {};
    memory_only.memory_spaces = {kSpace};
    ContextQuery both = knowledge_only;
    both.memory_spaces = {kSpace};

    const auto a = h.context.assemble(caps, GoalId{4}, StepId{9}, knowledge_only);
    const auto b = h.context.assemble(caps, GoalId{4}, StepId{10}, memory_only);
    const auto other = h.context.assemble(caps, GoalId{5}, StepId{9}, knowledge_only);
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    REQUIRE(other.has_value());

    h.retract(2, 90);
    const std::size_t before = h.audit.entries().size();
    const auto refreshed = h.context.refresh_goal(caps, GoalId{4}, both);
    REQUIRE(refreshed.size() == 2);  // in old view id order; the other Goal's view is not touched
    CHECK(refreshed[0].from == *a);
    REQUIRE(refreshed[0].to.has_value());
    CHECK(*refreshed[0].to != *a);  // stale: rebuilt for its own Step and released
    CHECK(h.context.view(*a) == nullptr);
    CHECK(h.context.view(*refreshed[0].to)->claims().size() == 2);
    CHECK(h.audit.entries().back().step == StepId{9});
    CHECK(refreshed[1].from == *b);
    REQUIRE(refreshed[1].to.has_value());
    CHECK(*refreshed[1].to == *b);  // not stale: kept as it is
    CHECK(h.audit.entries().size() == before + 1);
    CHECK(h.context.view(*other) != nullptr);
    CHECK(h.context.stale(caps, *other)->size() == 1);

    CHECK(h.context.refresh_goal(caps, GoalId{99}, both).empty());
}

TEST_CASE("refresh_goal keeps a view whose rebuild fails and reports the error for that view only") {
    Harness h;
    h.know(claim(1, "kitchen is red", 1));
    h.remember(claim(11, "said tea", 3));
    CapSet caps = held(kSpace, Rights::Read);
    caps.add(held(kScope, Rights::Read).caps().front());
    ContextQuery knowledge_only;
    knowledge_only.knowledge_scopes = {kScope};
    knowledge_only.now = 10;
    knowledge_only.budget = kPlenty;
    ContextQuery memory_only = knowledge_only;
    memory_only.knowledge_scopes = {};
    memory_only.memory_spaces = {kSpace};
    const auto a = h.context.assemble(caps, GoalId{4}, StepId{9}, knowledge_only);
    const auto b = h.context.assemble(caps, GoalId{4}, StepId{10}, memory_only);
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());

    // Without Read on the scope the Knowledge view is stale and cannot be rebuilt from a query
    // that names the scope; the Memory view is still current.
    const CapSet memory_caps = held(kSpace, Rights::Read);
    const auto refreshed = h.context.refresh_goal(memory_caps, GoalId{4}, knowledge_only);
    REQUIRE(refreshed.size() == 2);
    REQUIRE_FALSE(refreshed[0].to.has_value());
    CHECK(refreshed[0].to.error() == ContextError::MissingCapability);
    CHECK(h.context.view(*a) != nullptr);  // the old view stays
    REQUIRE(refreshed[1].to.has_value());
    CHECK(*refreshed[1].to == *b);
}

TEST_CASE("Context notes which scopes and spaces each view read, and which live views read a source (M2.95)") {
    Harness h;
    h.know(claim(1, "kitchen is red", 1));
    h.remember(claim(11, "said tea", 3));
    CapSet caps = held(kSpace, Rights::Read);
    caps.add(held(kScope, Rights::Read).caps().front());
    ContextQuery both;
    both.knowledge_scopes = {kScope, kScope};  // listed twice: read once
    both.memory_spaces = {kSpace};
    both.now = 10;
    both.budget = kPlenty;
    ContextQuery memory_only = both;
    memory_only.knowledge_scopes.clear();

    const auto a = h.context.assemble(caps, GoalId{1}, StepId{1}, both);
    const auto b = h.context.assemble(caps, GoalId{2}, StepId{5}, memory_only);
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());

    const auto src = h.context.sources(*a);
    REQUIRE(src.has_value());
    CHECK(src->goal == GoalId{1});
    CHECK(src->step == StepId{1});
    CHECK(src->knowledge_scopes == std::vector{kScope});
    CHECK(src->memory_spaces == std::vector{kSpace});
    CHECK(h.context.sources(*b)->knowledge_scopes.empty());

    CHECK(h.context.readers(kScope) == std::vector{*a});
    CHECK(h.context.readers(kSpace) == std::vector{*a, *b});  // by view id
    CHECK(h.context.readers(ObjectId{999}).empty());

    // A failed assemble makes no view and so no reader; a released view is no longer one.
    ContextQuery unreadable = both;
    unreadable.knowledge_scopes = {ObjectId{999}};
    CHECK_FALSE(h.context.assemble(caps, GoalId{3}, StepId{1}, unreadable).has_value());
    REQUIRE(h.context.release(*a));
    CHECK_FALSE(h.context.sources(*a).has_value());
    CHECK(h.context.readers(kScope).empty());
    CHECK(h.context.readers(kSpace) == std::vector{*b});
}
