// M2.9: content-addressed objects found by meaning, through Claims about them.

#include "aios/sim/object_finder.hpp"

#include <functional>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/services/vector_index.hpp"
#include "aios/sim/object_store.hpp"

using namespace aios;
using namespace aios::core;
using services::AsOf;

namespace {

constexpr PrincipalId kAlice{1};
constexpr ObjectId kScope{70};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

CapTable& table() {
    static CapTable t;
    return t;
}

Cap mint(ObjectId target, Rights r) {
    return *table().mint_root(kAlice, target, r);
}

struct Harness {
    services::HashingEmbedder embedder{256};
    ContractRegistry contracts = [] {
        ContractRegistry r = ContractRegistry::builtin();
        REQUIRE(services::KnowledgeService::register_contracts(r));
        return r;
    }();
    AuditLog audit;
    Governor gov{Policy{}, contracts, table(), audit};
    services::KnowledgeService knowledge{gov, table(), embedder};
    sim::ObjectStore store;
    sim::ObjectFinder finder{knowledge, store, table()};
    std::uint64_t next_claim{1};

    void run(const ContractId& contract, Operation op, ClaimId arg, Rights r,
             const std::function<void(const Authorized<StepSpec>&)>& apply) {
        const StepSpec spec{StepId{arg.v},
                            StepName{contract.view()},
                            {Effect{op, kScope, ContentRef::of(services::KnowledgeService::payload_for(arg)),
                                    Reversibility::Reversible, kTrusted, contract}},
                            Budget{1, 0, 0}};
        CapSet held;
        held.add(mint(kScope, r));
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held, kPlenty);
        REQUIRE(auth.has_value());
        apply(*auth);
    }

    /// Asserts "object is about `text`" in the scope; returns the Claim's id.
    ClaimId describe(ObjectId object, std::string text, Instant at) {
        Claim c{};
        c.id = ClaimId{next_claim++};
        c.subject = object;
        c.predicate = "about";
        c.object = std::move(text);
        c.recorded_at = at;
        c.status = EpistemicStatus::UserAsserted;
        run("knowledge.assert", Operation::Create, c.id, Rights::Create,
            [&](const Authorized<StepSpec>& a) { REQUIRE(knowledge.assert_claim(a, c).has_value()); });
        return c.id;
    }
};

CapSet reader(std::initializer_list<ObjectId> objects) {
    CapSet set;
    set.add(mint(kScope, Rights::Read));
    for (const ObjectId o : objects) {
        set.add(mint(o, Rights::Read));
    }
    return set;
}

std::vector<std::uint64_t> objects(const std::vector<sim::ObjectHit>& hits) {
    std::vector<std::uint64_t> out;
    for (const auto& h : hits) {
        out.push_back(h.object.v);
    }
    return out;
}

}  // namespace

TEST_CASE("objects are found by meaning, once each, with their current version") {
    Harness h;
    h.store.put(ObjectId{1}, "Q3 revenue table");
    h.store.put(ObjectId{2}, "beach.jpg bytes");
    h.store.put(ObjectId{3}, "forecast workbook");
    const ClaimId best = h.describe(ObjectId{1}, "quarterly sales report", 1);
    h.describe(ObjectId{2}, "holiday photos from the beach", 2);
    h.describe(ObjectId{3}, "sales forecast for next year", 3);
    h.describe(ObjectId{1}, "sales numbers for the board", 4);  // a second Claim about object 1

    auto hits = h.finder.find(reader({ObjectId{1}, ObjectId{2}, ObjectId{3}}), kScope, "sales report", 5,
                              AsOf{.valid_at = 10, .known_at = 10});
    REQUIRE(hits.has_value());
    CHECK(objects(*hits) == std::vector<std::uint64_t>{1, 3, 2});
    CHECK(hits->front().because == best);
    CHECK(hits->front().version == *h.store.version(ObjectId{1}));

    auto top = h.finder.find(reader({ObjectId{1}, ObjectId{2}, ObjectId{3}}), kScope, "sales report", 1,
                             AsOf{.valid_at = 10, .known_at = 10});
    CHECK(objects(*top) == std::vector<std::uint64_t>{1});
}

TEST_CASE("a Claim never reveals an object the caller cannot read or that no longer exists") {
    Harness h;
    h.store.put(ObjectId{1}, "payroll");
    h.store.put(ObjectId{2}, "minutes");
    h.describe(ObjectId{1}, "salary of every employee", 1);
    h.describe(ObjectId{2}, "salary review meeting minutes", 2);
    h.describe(ObjectId{9}, "salary history (object since deleted)", 3);

    auto hits = h.finder.find(reader({ObjectId{2}, ObjectId{9}}), kScope, "salary", 5, AsOf{10, 10});
    REQUIRE(hits.has_value());
    CHECK(objects(*hits) == std::vector<std::uint64_t>{2});
}

TEST_CASE("finding by meaning needs read authority on the scope, and an embedder") {
    Harness h;
    h.store.put(ObjectId{1}, "x");
    h.describe(ObjectId{1}, "anything", 1);
    CapSet no_scope;
    no_scope.add(mint(ObjectId{1}, Rights::Read));
    CHECK(h.finder.find(no_scope, kScope, "anything", 1, AsOf{10, 10}).error() == sim::FindError::MissingCapability);

    services::KnowledgeService plain{h.gov, table()};
    const sim::ObjectFinder blind{plain, h.store, table()};
    CHECK(blind.find(reader({ObjectId{1}}), kScope, "anything", 1, AsOf{10, 10}).error() == sim::FindError::NoEmbedder);
}

TEST_CASE("as-of: a retracted description finds the object only as known before the retraction") {
    Harness h;
    h.store.put(ObjectId{1}, "driver log");
    const ClaimId about = h.describe(ObjectId{1}, "kernel panic in the network driver", 1);
    h.run("knowledge.retract", Operation::Write, about, Rights::Write,
          [&](const Authorized<StepSpec>& a) { REQUIRE(h.knowledge.retract(a, about, ClaimId{100}, 5).has_value()); });
    const CapSet r = reader({ObjectId{1}});
    CHECK(h.finder.find(r, kScope, "kernel panic", 3, AsOf{.valid_at = 2, .known_at = 6})->empty());
    CHECK(objects(*h.finder.find(r, kScope, "kernel panic", 3, AsOf{.valid_at = 2, .known_at = 4})) ==
          std::vector<std::uint64_t>{1});
}

TEST_CASE("hidden or duplicate Claims never crowd out an eligible object") {
    Harness h;
    h.store.put(ObjectId{1}, "visible");
    for (std::uint64_t hidden = 10; hidden < 20; ++hidden) {  // more than any fixed fan-out
        h.describe(ObjectId{hidden}, "budget spreadsheet copy", hidden);
    }
    h.describe(ObjectId{1}, "budget notes", 30);
    auto hits = h.finder.find(reader({ObjectId{1}}), kScope, "budget spreadsheet copy", 1, AsOf{50, 50});
    REQUIRE(hits.has_value());
    CHECK(objects(*hits) == std::vector<std::uint64_t>{1});
}
