#include <algorithm>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/context.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr PrincipalId kAlice{1};
constexpr ObjectId kScope{7};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

CapTable& table() {
    static CapTable t;
    return t;
}

CapSet caps(ObjectId target, Rights r) {
    CapSet set;
    set.add(*table().mint_root(kAlice, target, r));
    return set;
}

struct Harness {
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(KnowledgeService::register_contracts(r));
        REQUIRE(MemoryService::register_contracts(r));
        REQUIRE(ContextService::register_contracts(r));
        return r;
    }();
    AuditLog audit;
    Governor gov{Policy{}, contracts, table(), audit};
    KnowledgeService knowledge{gov, table()};
    MemoryService memory{audit, gov, table(), aios::test::kMemorySecret};
    ContextService context{knowledge, memory};
    std::uint64_t next{1};

    std::uint64_t fact(ObjectId subject, std::string predicate, std::string object, Instant at = 10) {
        Claim c{};
        c.id = ClaimId{next++};
        c.subject = subject;
        c.predicate = std::move(predicate);
        c.object = std::move(object);
        c.valid_from = 0;
        c.recorded_at = at;
        c.status = EpistemicStatus::UserAsserted;
        c.label = kTrusted;
        const Effect e{Operation::Create,         kScope,   ContentRef::of(KnowledgeService::payload_for(c.id)),
                       Reversibility::Reversible, kTrusted, "knowledge.assert"};
        auto auth = gov.authorize(
            Proposal<StepSpec>{StepSpec{StepId{1}, "assert", {e}, Budget{1, 0, 0}}, {}, {}, kTrusted, {}, JudgeId{1}},
            caps(kScope, Rights::Create), kPlenty);
        REQUIRE(auth.has_value());
        REQUIRE(knowledge.assert_claim(*auth, c).has_value());
        return c.id.v;
    }
};

std::vector<std::uint64_t> sorted_ids(const ContextView& v) {
    std::vector<std::uint64_t> out;
    for (const Claim& c : v.claims()) {
        out.push_back(c.id.v);
    }
    std::ranges::sort(out);
    return out;
}

ContextQuery along(ObjectId start, std::vector<std::string> predicates, Budget budget = kPlenty) {
    ContextQuery q;
    q.knowledge_scopes = {kScope};
    q.now = 100;
    q.budget = budget;
    q.path = ContextPath{start, std::move(predicates)};
    return q;
}

}  // namespace

TEST_CASE("a context path holds only the Claims on the path") {
    Harness h;
    const auto a = h.fact(ObjectId{1}, "member_of", object_ref(ObjectId{10}));
    const auto b = h.fact(ObjectId{10}, "located_in", object_ref(ObjectId{100}));
    h.fact(ObjectId{1}, "likes", "tea");                              // off the path
    h.fact(ObjectId{2}, "member_of", object_ref(ObjectId{11}));       // another start
    h.fact(ObjectId{100}, "located_in", object_ref(ObjectId{1000}));  // past its end

    auto id = h.context.assemble(caps(kScope, Rights::Read), GoalId{1}, StepId{1},
                                 along(ObjectId{1}, {"member_of", "located_in"}));
    REQUIRE(id.has_value());
    CHECK(sorted_ids(*h.context.view(*id)) == std::vector<std::uint64_t>{a, b});
}

TEST_CASE("a context path still applies the pattern, the budget and the capabilities") {
    Harness h;
    const auto a = h.fact(ObjectId{1}, "member_of", object_ref(ObjectId{10}));
    const auto b = h.fact(ObjectId{10}, "located_in", object_ref(ObjectId{100}));

    ContextQuery q = along(ObjectId{1}, {"member_of", "located_in"});
    q.pattern.predicate = "located_in";
    auto filtered = h.context.assemble(caps(kScope, Rights::Read), GoalId{1}, StepId{1}, q);
    REQUIRE(filtered.has_value());
    CHECK(sorted_ids(*h.context.view(*filtered)) == std::vector<std::uint64_t>{b});

    const ContextCost one = ContextService::cost(*h.knowledge.find(caps(kScope, Rights::Read), ClaimId{a}));
    auto cut =
        h.context.assemble(caps(kScope, Rights::Read), GoalId{1}, StepId{1},
                           along(ObjectId{1}, {"member_of", "located_in"}, Budget{1'000'000, one.bytes, 1'000'000}));
    REQUIRE(cut.has_value());
    CHECK(h.context.view(*cut)->claims().size() == 1);

    CHECK(h.context.assemble(caps(kScope, Rights::Write), GoalId{1}, StepId{1}, along(ObjectId{1}, {"member_of"}))
              .error() == ContextError::MissingCapability);
}

TEST_CASE("a context path ranks nearer hops first, so a tight budget keeps the first hop") {
    Harness h;
    const auto near = h.fact(ObjectId{1}, "member_of", object_ref(ObjectId{10}), 10);
    const auto far = h.fact(ObjectId{10}, "located_in", object_ref(ObjectId{100}), 50);  // newer

    // Room for either Claim alone, never both.
    const std::uint64_t one =
        std::max(ContextService::cost(*h.knowledge.find(caps(kScope, Rights::Read), ClaimId{near})).bytes,
                 ContextService::cost(*h.knowledge.find(caps(kScope, Rights::Read), ClaimId{far})).bytes);
    auto cut = h.context.assemble(caps(kScope, Rights::Read), GoalId{1}, StepId{1},
                                  along(ObjectId{1}, {"member_of", "located_in"}, Budget{1'000'000, one, 1'000'000}));
    REQUIRE(cut.has_value());
    CHECK(sorted_ids(*h.context.view(*cut)) == std::vector<std::uint64_t>{near});

    const auto* why = h.context.explain(*cut);
    REQUIRE(why != nullptr);
    REQUIRE(why->size() == 2);
    CHECK((*why)[0].id == ClaimId{near});
    CHECK((*why)[0].hop == 0);
    CHECK((*why)[1].id == ClaimId{far});
    CHECK((*why)[1].hop == 1);
    CHECK_FALSE((*why)[1].included);

    // A relevance tag still outranks distance.
    ContextQuery tagged = along(ObjectId{1}, {"member_of", "located_in"}, Budget{1'000'000, one, 1'000'000});
    tagged.relevant_predicates = {"located_in"};
    auto relevant = h.context.assemble(caps(kScope, Rights::Read), GoalId{1}, StepId{1}, tagged);
    REQUIRE(relevant.has_value());
    CHECK(sorted_ids(*h.context.view(*relevant)) == std::vector<std::uint64_t>{far});
}
