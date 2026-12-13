#include "aios/services/context.hpp"

#include <array>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/nn/tokenizer.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr PrincipalId kAlice{1};
constexpr ObjectId kScope{7};
constexpr ObjectId kOtherScope{8};
constexpr ObjectId kSpace{100};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};
constexpr GoalId kGoal{1};
constexpr StepId kStep{1};

Claim claim(std::uint64_t id, std::string predicate, std::string object, Instant at, Label label = kTrusted) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{1};
    c.predicate = std::move(predicate);
    c.object = std::move(object);
    c.valid_from = 0;
    c.recorded_at = at;
    c.status = EpistemicStatus::Observed;
    c.label = label;
    return c;
}

CapTable& table() {
    static CapTable t;
    return t;
}

Cap mint(PrincipalId who, ObjectId target, Rights r) {
    return *table().mint_root(who, target, r);
}

CapSet read_caps() {
    CapSet set;
    set.add(mint(kAlice, kScope, Rights::Read));
    set.add(mint(kAlice, kSpace, Rights::Read));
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

    Harness() { REQUIRE(memory.open_space(kSpace, kAlice)); }

    void know(const Claim& c, ObjectId scope = kScope) {
        CapSet held;
        held.add(mint(kAlice, scope, Rights::Create));
        const StepSpec spec{StepId{9},
                            "assert",
                            {Effect{Operation::Create, scope, ContentRef::of(KnowledgeService::payload_for(c.id)),
                                    Reversibility::Reversible, c.label, "knowledge.assert"}},
                            Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held, kPlenty,
                                  UserApproval{StepId{9}, kAlice});
        REQUIRE(auth.has_value());
        REQUIRE(knowledge.assert_claim(*auth, c).has_value());
    }

    void remember(const Claim& c) {
        CapSet held;
        held.add(mint(kAlice, kSpace, Rights::Create));
        const StepSpec spec{StepId{10},
                            "record",
                            {Effect{Operation::Create, kSpace, ContentRef::of(MemoryService::payload_for(c.id)),
                                    Reversibility::Reversible, c.label, "memory.record"}},
                            Budget{1, 0, 0}};
        auto auth = gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held, kPlenty,
                                  UserApproval{StepId{10}, kAlice});
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, "episode").has_value());
    }
};

ContextQuery query(Budget budget) {
    ContextQuery q;
    q.knowledge_scopes = {kScope};
    q.memory_spaces = {kSpace};
    q.now = 100;
    q.budget = budget;
    return q;
}

std::vector<std::uint64_t> ids(const ContextView& v) {
    std::vector<std::uint64_t> out;
    for (const Claim& c : v.claims()) {
        out.push_back(c.id.v);
    }
    return out;
}

}  // namespace

TEST_CASE("context registers assemble (read-only) and release") {
    Harness h;
    CHECK(h.contracts.find("context.assemble")->effect == EffectClass::ReadLocal);
    CHECK(h.contracts.find("context.release")->effect == EffectClass::ControlLocal);
}

TEST_CASE("assemble pulls from knowledge and memory, newest first, and joins their labels") {
    Harness h;
    h.know(claim(1, "colour", "red", 10));
    h.remember(claim(2, "said", "hello", 20, kUntrusted));
    h.know(claim(3, "size", "big", 30));

    auto id = h.context.assemble(read_caps(), kGoal, kStep, query(kPlenty));
    REQUIRE(id.has_value());
    const ContextView* view = h.context.view(*id);
    REQUIRE(view != nullptr);
    CHECK(ids(*view) == std::vector<std::uint64_t>{3, 2, 1});
    CHECK(view->label().tainted());
}

TEST_CASE("relevance tags rank before recency") {
    Harness h;
    h.know(claim(1, "colour", "red", 10));
    h.know(claim(2, "size", "big", 20));
    ContextQuery q = query(kPlenty);
    q.relevant_predicates = {"colour"};
    auto id = h.context.assemble(read_caps(), kGoal, kStep, q);
    REQUIRE(id.has_value());
    CHECK(ids(*h.context.view(*id)) == std::vector<std::uint64_t>{1, 2});
}

TEST_CASE("assemble cuts to the token and byte budget and charges the goal") {
    Harness h;
    h.know(claim(1, "p", "aaaa", 10));
    h.know(claim(2, "p", "bbbb", 20));
    h.know(claim(3, "p", "cccc", 30));
    const ContextCost one = ContextService::cost(claim(1, "p", "aaaa", 10));

    auto id = h.context.assemble(read_caps(), kGoal, kStep, query(Budget{0, one.bytes * 2, one.tokens * 2}));
    REQUIRE(id.has_value());
    CHECK(ids(*h.context.view(*id)) == std::vector<std::uint64_t>{3, 2});
    CHECK(h.context.charged(kGoal) == ContextCost{one.bytes * 2, one.tokens * 2});

    auto again = h.context.assemble(read_caps(), kGoal, kStep, query(Budget{0, one.bytes, 1'000}));
    REQUIRE(again.has_value());
    CHECK(h.context.charged(kGoal) == ContextCost{one.bytes * 3, one.tokens * 3});
}

TEST_CASE("assemble only reads what the requester's capabilities allow") {
    Harness h;
    h.know(claim(1, "p", "secret", 10), kOtherScope);
    ContextQuery q = query(kPlenty);
    q.knowledge_scopes = {kOtherScope};
    auto id = h.context.assemble(read_caps(), kGoal, kStep, q);
    REQUIRE_FALSE(id.has_value());
    CHECK(id.error() == ContextError::MissingCapability);
}

TEST_CASE("a view holds copies; release and step end free it") {
    Harness h;
    h.know(claim(1, "p", "o", 10));
    auto a = h.context.assemble(read_caps(), kGoal, kStep, query(kPlenty));
    auto b = h.context.assemble(read_caps(), kGoal, StepId{2}, query(kPlenty));
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    CHECK(h.context.live_views() == 2);

    CHECK(h.context.release(*a));
    CHECK_FALSE(h.context.release(*a));
    CHECK(h.context.view(*a) == nullptr);

    h.context.end_step(StepId{2});
    CHECK(h.context.view(*b) == nullptr);
    CHECK(h.context.live_views() == 0);
}

TEST_CASE("knowledge is read as believed now and memory as valid now") {
    Harness h;
    Claim future = claim(1, "p", "later", 10);
    future.valid_from = 500;
    h.know(future);
    auto id = h.context.assemble(read_caps(), kGoal, kStep, query(kPlenty));
    REQUIRE(id.has_value());
    CHECK(h.context.view(*id)->claims().empty());
}

TEST_CASE("only the Context service stamps a view as assembled") {
    static_assert(!std::is_default_constructible_v<AssemblyKey>, "only ContextService may mint an AssemblyKey");
    // Not forgeable from bytes either (std::bit_cast and memcpy need trivially copyable types).
    static_assert(!std::is_trivially_copyable_v<AssemblyKey>);
    static_assert(!std::is_copy_constructible_v<AssemblyKey> && !std::is_move_constructible_v<AssemblyKey>);
    static_assert(!std::is_trivially_destructible_v<AssemblyKey>);

    const ContextView hand_built({claim(1, "colour", "red", 10)}, {});
    CHECK_FALSE(hand_built.assembled());
    CHECK_FALSE(hand_built.view_id().has_value());

    Harness h;
    h.know(claim(1, "colour", "red", 10));
    auto first = h.context.assemble(read_caps(), kGoal, kStep, query(kPlenty));
    auto second = h.context.assemble(read_caps(), kGoal, kStep, query(kPlenty));
    REQUIRE(first.has_value());
    REQUIRE(second.has_value());
    const ContextView* view = h.context.view(*first);
    REQUIRE(view != nullptr);
    CHECK(view->assembled());
    CHECK(view->view_id() == std::optional<ViewId>{*first});
    CHECK(h.context.view(*second)->view_id() == std::optional<ViewId>{*second});

    // A copy keeps the stamp: it holds the same Claims the service selected.
    const ContextView copy = *view;
    CHECK(copy.assembled());
}

namespace {
/// A Judge that releases the very view it is judging, then cites one of its Claims.
struct ReleasingJudge {
    using output_type = int;
    ContextService* context{nullptr};
    ViewId id{};
    std::expected<Proposal<int>, JudgeError> judge(const ContextView& view, Budget /*budget*/) {
        const ClaimId cited = view.claims().front().id;
        REQUIRE(context->release(id));
        return Proposal<int>{1, std::nullopt, {cited}, kTrusted, {}, JudgeId{9}};
    }
};
}  // namespace

TEST_CASE("a Judge that releases its own view gets no Proposal, and nothing reads freed memory") {
    Harness h;
    h.know(claim(1, "colour", "red", 10));
    auto id = h.context.assemble(read_caps(), kGoal, kStep, query(kPlenty));
    REQUIRE(id.has_value());
    ReleasingJudge judge{&h.context, *id};
    auto p = h.context.run(*id, judge, kPlenty);
    REQUIRE_FALSE(p.has_value());
    CHECK(p.error().code == JudgeErrorCode::Internal);
}

TEST_CASE("assemble can be narrowed to named Claims, still under the requester's capabilities") {
    Harness h;
    h.know(claim(1, "colour", "red", 10));
    h.remember(claim(2, "said", "hello", 20));
    h.know(claim(3, "size", "big", 30));
    h.know(claim(4, "shape", "round", 40), kOtherScope);  // no capability on this scope

    ContextQuery q = query(kPlenty);
    q.only = {ClaimId{1}, ClaimId{2}, ClaimId{4}};
    auto id = h.context.assemble(read_caps(), kGoal, kStep, q);
    REQUIRE(id.has_value());
    CHECK(ids(*h.context.view(*id)) == std::vector<std::uint64_t>{2, 1});
}

TEST_CASE("a view explains, in rank order, why each candidate is in it or was cut for budget") {
    Harness h;
    h.know(claim(1, "p", "aaaa", 10));
    h.know(claim(2, "q", "bbbb", 20));
    h.know(claim(3, "p", "cccc", 30));
    const ContextCost one = ContextService::cost(claim(1, "p", "aaaa", 10));

    ContextQuery q = query(Budget{0, one.bytes * 2, one.tokens * 2});
    q.relevant_predicates = {"q"};
    auto id = h.context.assemble(read_caps(), kGoal, kStep, q);
    REQUIRE(id.has_value());

    const auto* why = h.context.explain(*id);
    REQUIRE(why != nullptr);
    REQUIRE(why->size() == 3);
    CHECK((*why)[0].id == ClaimId{2});
    CHECK((*why)[0].relevant);
    CHECK((*why)[0].included);
    CHECK((*why)[1].id == ClaimId{3});
    CHECK_FALSE((*why)[1].relevant);
    CHECK((*why)[1].included);
    CHECK((*why)[1].recorded_at == 30);
    CHECK((*why)[2].id == ClaimId{1});
    CHECK_FALSE((*why)[2].included);  // cut: the budget held two
    CHECK((*why)[2].cost == one);
    for (std::size_t i = 0; i < why->size(); ++i) {
        CHECK((*why)[i].rank == i);
    }

    REQUIRE(h.context.release(*id));
    CHECK(h.context.explain(*id) == nullptr);  // the explanation lives and dies with its view
}

TEST_CASE("the explanation lists only what the requester could read") {
    Harness h;
    h.know(claim(1, "p", "visible", 10));
    h.know(claim(2, "p", "hidden", 20), kOtherScope);
    auto id = h.context.assemble(read_caps(), kGoal, kStep, query(kPlenty));
    REQUIRE(id.has_value());
    const auto* why = h.context.explain(*id);
    REQUIRE(why != nullptr);
    REQUIRE(why->size() == 1);
    CHECK((*why)[0].id == ClaimId{1});
}

TEST_CASE("with the model's tokenizer, a view is cut by real token counts instead of the estimate") {
    Harness h;
    const std::array<std::string_view, 2> corpus{"aaaaaaaaaaaaaaaa aaaaaaaaaaaaaaaa", "p aaaaaaaaaaaaaaaa"};
    const aios::nn::BpeTokenizer tok = aios::nn::BpeTokenizer::train(corpus, 300);
    h.know(claim(1, "p", "aaaaaaaaaaaaaaaa", 10));
    h.know(claim(2, "p", "aaaaaaaaaaaaaaaa", 20));

    const Claim one = claim(1, "p", "aaaaaaaaaaaaaaaa", 10);
    const ContextCost estimate = ContextService::cost(one);
    CHECK(h.context.charge(one) == estimate);  // no tokenizer yet: the estimate

    h.context.use_tokenizer(tok);
    const ContextCost real = h.context.charge(one);
    CHECK(real.bytes == estimate.bytes);
    CHECK(real.tokens == 1 + tok.encode(claim_text(one)).size());
    REQUIRE(real.tokens * 2 <= estimate.tokens);  // the merges make it far cheaper

    auto id = h.context.assemble(read_caps(), kGoal, kStep, query(Budget{0, 1'000'000, estimate.tokens}));
    REQUIRE(id.has_value());
    CHECK(h.context.view(*id)->claims().size() == 2);  // both fit by real count; one by estimate
    CHECK(h.context.charged(kGoal).tokens == real.tokens * 2);
}
