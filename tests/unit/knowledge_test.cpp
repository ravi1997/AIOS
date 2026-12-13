#include "aios/services/knowledge.hpp"

#include <new>
#include <optional>
#include <string>
#include <string_view>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/services/vector_index.hpp"

using namespace aios::core;
using namespace aios::services;

namespace {

constexpr ObjectId kScope{7};
constexpr PrincipalId kUser{1};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

ContractRegistry registry() {
    ContractRegistry r = ContractRegistry::builtin();
    REQUIRE(KnowledgeService::register_contracts(r));
    return r;
}

CapTable& table() {
    static CapTable t;
    return t;
}

CapSet caps(Rights r, ObjectId target = kScope) {
    CapSet set;
    set.add(*table().mint_root(kUser, target, r));
    return set;
}

Claim claim(std::uint64_t id, EpistemicStatus status = EpistemicStatus::Observed, Label label = kTrusted) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{100};
    c.predicate = "colour";
    c.object = "red";
    c.recorded_at = 10;
    c.status = status;
    c.label = label;
    return c;
}

/// Runs one knowledge operation through a real Governor, as a Step would.
struct Harness {
    ContractRegistry contracts = registry();
    AuditLog audit;
    Governor gov{Policy{}, contracts, table(), audit};
    KnowledgeService knowledge{gov, table()};

    std::expected<Authorized<StepSpec>, Denial> authorize(const ContractId& contract, Operation op, ClaimId arg,
                                                          Label arg_label, const CapSet& held,
                                                          std::optional<UserApproval> approval = std::nullopt,
                                                          std::optional<ClaimId> promoted_as = std::nullopt) {
        const std::string payload =
            promoted_as ? KnowledgeService::promote_payload(arg, *promoted_as) : KnowledgeService::payload_for(arg);
        const Effect e{op, kScope, ContentRef::of(payload), Reversibility::Reversible, arg_label, contract};
        const StepSpec spec{StepId{1}, StepName{contract.view()}, {e}, Budget{1, 0, 0}};
        return gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held, kPlenty, approval);
    }

    void assert_ok(const Claim& c) {
        auto auth = authorize("knowledge.assert", Operation::Create, c.id, c.label, caps(Rights::Create));
        REQUIRE(auth.has_value());
        REQUIRE(knowledge.assert_claim(*auth, c).has_value());
    }
};

}  // namespace

TEST_CASE("knowledge registers its four contracts") {
    const ContractRegistry r = registry();
    for (const char* id : {"knowledge.query", "knowledge.assert", "knowledge.retract", "knowledge.promote"}) {
        CHECK(r.find(id) != nullptr);
    }
    CHECK(r.find("knowledge.query")->effect == EffectClass::ReadLocal);
    CHECK(r.find("knowledge.assert")->effect == EffectClass::WriteLocal);
}

TEST_CASE("an asserted claim is readable by anyone holding Read on its scope, and only by them") {
    Harness h;
    h.assert_ok(claim(1));
    const AsOf now{.valid_at = 10, .known_at = 10};

    auto shared = h.knowledge.query(caps(Rights::Read), kScope, {}, now);
    REQUIRE(shared.has_value());
    CHECK(shared->size() == 1);

    CHECK(h.knowledge.query(caps(Rights::Write), kScope, {}, now).error().code ==
          KnowledgeError::Code::MissingCapability);
    CHECK(h.knowledge.query(caps(Rights::Read, ObjectId{8}), kScope, {}, now).error().code ==
          KnowledgeError::Code::MissingCapability);
    // A different scope holds nothing.
    CHECK(h.knowledge.query(caps(Rights::Read, ObjectId{8}), ObjectId{8}, {}, now)->empty());
}

TEST_CASE("assert rejects model-inferred claims: they enter only by promotion") {
    Harness h;
    const Claim inferred = claim(1, EpistemicStatus::ModelInferred, kUntrusted);
    auto auth = h.authorize("knowledge.assert", Operation::Create, inferred.id, kUntrusted, caps(Rights::Create),
                            UserApproval{StepId{1}, kUser});
    REQUIRE(auth.has_value());
    CHECK(h.knowledge.assert_claim(*auth, inferred).error().code == KnowledgeError::Code::ModelInferredRejected);
}

TEST_CASE("an authorization covers only the claim, scope and operation it names") {
    Harness h;
    auto auth = h.authorize("knowledge.assert", Operation::Create, ClaimId{1}, kTrusted, caps(Rights::Create));
    REQUIRE(auth.has_value());
    CHECK(h.knowledge.assert_claim(*auth, claim(2)).error().code == KnowledgeError::Code::NotAuthorized);
    CHECK(h.knowledge.retract(*auth, ClaimId{1}, ClaimId{3}, 20).error().code == KnowledgeError::Code::NotAuthorized);
}

TEST_CASE("assert refuses a claim more tainted than the Governor was told") {
    Harness h;
    const Claim tainted = claim(1, EpistemicStatus::Observed, kUntrusted);
    auto auth = h.authorize("knowledge.assert", Operation::Create, tainted.id, kTrusted, caps(Rights::Create));
    REQUIRE(auth.has_value());
    CHECK(h.knowledge.assert_claim(*auth, tainted).error().code == KnowledgeError::Code::LabelMismatch);
}

TEST_CASE("retract adds a superseding claim; history keeps the original") {
    Harness h;
    h.assert_ok(claim(1));
    auto auth = h.authorize("knowledge.retract", Operation::Write, ClaimId{1}, kTrusted, caps(Rights::Write));
    REQUIRE(auth.has_value());
    REQUIRE(h.knowledge.retract(*auth, ClaimId{1}, ClaimId{2}, 20).has_value());

    auto now = h.knowledge.query(caps(Rights::Read), kScope, {}, AsOf{.valid_at = 10, .known_at = 20});
    CHECK(now->empty());
    auto before = h.knowledge.query(caps(Rights::Read), kScope, {}, AsOf{.valid_at = 10, .known_at = 19});
    CHECK(before->size() == 1);
    CHECK(h.knowledge.size() == 2);
    CHECK(h.knowledge.find(caps(Rights::Read), ClaimId{2})->supersedes == ClaimId{1});
}

TEST_CASE("promoting a model inference needs user approval") {
    Harness h;
    const Claim inferred = claim(1, EpistemicStatus::ModelInferred, kUntrusted);

    SUBCASE("the Governor refuses without approval, because the claim argument is tainted") {
        auto auth = h.authorize("knowledge.promote", Operation::Create, inferred.id, kUntrusted, caps(Rights::Create));
        REQUIRE_FALSE(auth.has_value());
        CHECK(auth.error().reason == DenialReason::NeedsApproval);
    }
    SUBCASE("declaring a model inference trusted to dodge approval is refused by the service") {
        Claim laundered = inferred;
        laundered.label = kTrusted;
        auto auth = h.authorize("knowledge.promote", Operation::Create, inferred.id, kTrusted, caps(Rights::Create),
                                std::nullopt, ClaimId{2});
        REQUIRE(auth.has_value());
        CHECK(h.knowledge.promote(*auth, laundered, ClaimId{2}, 20).error().code ==
              KnowledgeError::Code::LabelMismatch);
    }
    SUBCASE("with approval the claim enters, keeping its status and label and citing its source") {
        auto auth = h.authorize("knowledge.promote", Operation::Create, inferred.id, kUntrusted, caps(Rights::Create),
                                UserApproval{StepId{1}, kUser}, ClaimId{2});
        REQUIRE(auth.has_value());
        REQUIRE(h.knowledge.promote(*auth, inferred, ClaimId{2}, 20).has_value());
        const auto promoted = h.knowledge.find(caps(Rights::Read), ClaimId{2});
        REQUIRE(promoted.has_value());
        CHECK(promoted->status == EpistemicStatus::ModelInferred);
        CHECK(promoted->label.tainted());
        CHECK(promoted->recorded_at == 20);
        CHECK(promoted->provenance.evidence_claims == std::vector<ClaimId>{ClaimId{1}});
        CHECK(promoted->provenance.step == StepId{1});
    }
}

TEST_CASE("promoting a trusted memory claim needs no approval") {
    Harness h;
    const Claim remembered = claim(1, EpistemicStatus::UserAsserted);
    auto auth = h.authorize("knowledge.promote", Operation::Create, remembered.id, kTrusted, caps(Rights::Create),
                            std::nullopt, ClaimId{2});
    REQUIRE(auth.has_value());
    CHECK(h.knowledge.promote(*auth, remembered, ClaimId{2}, 20).has_value());
}

TEST_CASE("a forged capability reads nothing") {
    Harness h;
    h.assert_ok(claim(1));
    CapSet forged;
    forged.add(Cap{CapId{77}, kScope, Rights::Read, kUser});  // built from fields, never minted
    CHECK(h.knowledge.query(forged, kScope, {}, AsOf{.valid_at = 10, .known_at = 10}).error().code ==
          KnowledgeError::Code::MissingCapability);
}

TEST_CASE("revoking a capability after authorization stops the write") {
    Harness h;
    const CapSet held = caps(Rights::Create);
    auto auth = h.authorize("knowledge.assert", Operation::Create, ClaimId{1}, kTrusted, held);
    REQUIRE(auth.has_value());
    table().revoke(held.caps().front().id);
    CHECK(h.knowledge.assert_claim(*auth, claim(1)).error().code == KnowledgeError::Code::MissingCapability);
    CHECK(h.knowledge.size() == 0);
    CHECK(h.audit.entries().back().verdict == Verdict::Aborted);
}

// M2.10a: review findings on the Knowledge service.

TEST_CASE("a Claim is read back only with Read on its scope") {
    Harness h;
    h.assert_ok(claim(1));
    CHECK(h.knowledge.find(caps(Rights::Read), ClaimId{1})->object == "red");
    CHECK(h.knowledge.find(caps(Rights::Read, ObjectId{8}), ClaimId{1}).error().code ==
          KnowledgeError::Code::UnknownClaim);  // indistinguishable from a Claim that does not exist
    CHECK(h.knowledge.find(caps(Rights::Read), ClaimId{9}).error().code == KnowledgeError::Code::UnknownClaim);
}

TEST_CASE("assert cannot supersede: a correction is a retract, which needs Write") {
    Harness h;
    h.assert_ok(claim(1));
    Claim sneaky = claim(2);
    sneaky.supersedes = ClaimId{1};
    sneaky.valid_to = sneaky.valid_from;  // would silently retract claim 1
    auto auth = h.authorize("knowledge.assert", Operation::Create, sneaky.id, kTrusted, caps(Rights::Create));
    REQUIRE(auth.has_value());
    CHECK(h.knowledge.assert_claim(*auth, sneaky).error().code == KnowledgeError::Code::NotAuthorized);
    CHECK(h.knowledge.query(caps(Rights::Read), kScope, {}, AsOf{.valid_at = 10, .known_at = 30})->size() == 1);
}

TEST_CASE("a retraction keeps the taint of the Claim it retracts") {
    Harness h;
    const Claim tainted = claim(1, EpistemicStatus::Observed, kUntrusted);
    auto asserted = h.authorize("knowledge.assert", Operation::Create, tainted.id, kUntrusted, caps(Rights::Create),
                                UserApproval{StepId{1}, kUser});
    REQUIRE(asserted.has_value());
    REQUIRE(h.knowledge.assert_claim(*asserted, tainted).has_value());

    auto auth = h.authorize("knowledge.retract", Operation::Write, ClaimId{1}, kTrusted, caps(Rights::Write));
    REQUIRE(auth.has_value());
    REQUIRE(h.knowledge.retract(*auth, ClaimId{1}, ClaimId{2}, 20).has_value());
    CHECK(h.knowledge.find(caps(Rights::Read), ClaimId{2})->label.tainted());
}

TEST_CASE("one promotion authorization creates exactly the Claim it names") {
    Harness h;
    const Claim remembered = claim(1, EpistemicStatus::UserAsserted);
    const Effect e{
        Operation::Create,         kScope,   ContentRef::of(KnowledgeService::promote_payload(ClaimId{1}, ClaimId{2})),
        Reversibility::Reversible, kTrusted, "knowledge.promote"};
    auto auth = h.gov.authorize(
        Proposal<StepSpec>{StepSpec{StepId{1}, "promote", {e}, Budget{1, 0, 0}}, {}, {}, kTrusted, {}, JudgeId{1}},
        caps(Rights::Create), kPlenty);
    REQUIRE(auth.has_value());
    CHECK(h.knowledge.promote(*auth, remembered, ClaimId{3}, 20).error().code == KnowledgeError::Code::NotAuthorized);
    REQUIRE(h.knowledge.promote(*auth, remembered, ClaimId{2}, 20).has_value());
    CHECK_FALSE(h.knowledge.promote(*auth, remembered, ClaimId{2}, 21).has_value());
    CHECK(h.knowledge.size() == 1);
}

namespace {
/// Throws while `fail` is set, like an embedder that runs out of memory.
struct FlakyEmbedder final : Embedder {
    HashingEmbedder inner{64};
    bool fail{false};
    [[nodiscard]] std::size_t dim() const noexcept override { return inner.dim(); }
    [[nodiscard]] Embedding embed(std::string_view text) const override {
        if (fail) {
            throw std::bad_alloc();
        }
        return inner.embed(text);
    }
    [[nodiscard]] Digest model_hash() const noexcept override { return inner.model_hash(); }
};
}  // namespace

TEST_CASE("a Claim committed while the index failed is still found by meaning later") {
    FlakyEmbedder embedder;
    AuditLog audit;
    const ContractRegistry contracts = registry();
    Governor gov{Policy{}, contracts, table(), audit};
    KnowledgeService knowledge{gov, table(), embedder};
    const Claim c = claim(1);
    const Effect e{Operation::Create,         kScope,   ContentRef::of(KnowledgeService::payload_for(c.id)),
                   Reversibility::Reversible, kTrusted, "knowledge.assert"};
    auto auth = gov.authorize(
        Proposal<StepSpec>{StepSpec{StepId{1}, "assert", {e}, Budget{1, 0, 0}}, {}, {}, kTrusted, {}, JudgeId{1}},
        caps(Rights::Create), kPlenty);
    REQUIRE(auth.has_value());
    embedder.fail = true;
    CHECK(knowledge.assert_claim(*auth, c).has_value());  // committed: the index is derived data
    embedder.fail = false;
    auto hits = knowledge.semantic_query(caps(Rights::Read), kScope, "colour red", 1, AsOf{10, 10});
    REQUIRE(hits.has_value());
    REQUIRE(hits->size() == 1);
    CHECK(hits->front().id == ClaimId{1});
}

namespace {
Claim colour(std::uint64_t id, std::string value, Instant from = 0, std::optional<Instant> to = std::nullopt) {
    Claim c = claim(id);
    c.object = std::move(value);
    c.valid_from = from;
    c.valid_to = to;
    return c;
}
std::expected<void, KnowledgeError> try_assert(Harness& h, const Claim& c) {
    auto auth = h.authorize("knowledge.assert", Operation::Create, c.id, c.label, caps(Rights::Create));
    REQUIRE(auth.has_value());
    return h.knowledge.assert_claim(*auth, c);
}
}  // namespace

TEST_CASE("a single-valued predicate refuses a contradicting assert and names the conflict") {
    Harness h;
    h.knowledge.declare_single_valued("colour");
    h.assert_ok(colour(1, "red"));

    auto r = try_assert(h, colour(2, "blue"));
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().code == KnowledgeError::Code::Contradiction);
    CHECK(r.error().conflict == ClaimId{1});
    CHECK(h.knowledge.size() == 1);

    // Agreement is not a contradiction; another subject is not either.
    CHECK(try_assert(h, colour(3, "red")).has_value());
    Claim other = colour(4, "blue");
    other.subject = ObjectId{101};
    CHECK(try_assert(h, other).has_value());
}

TEST_CASE("values that hold at different valid times do not contradict") {
    Harness h;
    h.knowledge.declare_single_valued("colour");
    h.assert_ok(colour(1, "red", 0, Instant{50}));
    CHECK(try_assert(h, colour(2, "blue", 50)).has_value());
    auto overlapping = try_assert(h, colour(3, "green", 40, Instant{60}));
    REQUIRE_FALSE(overlapping.has_value());
    CHECK(overlapping.error().conflict == ClaimId{1});
}

TEST_CASE("after a retraction the corrected value can be asserted; as-of history keeps the old one") {
    Harness h;
    h.knowledge.declare_single_valued("colour");
    h.assert_ok(colour(1, "red"));
    auto auth = h.authorize("knowledge.retract", Operation::Write, ClaimId{1}, kTrusted, caps(Rights::Write));
    REQUIRE(auth.has_value());
    REQUIRE(h.knowledge.retract(*auth, ClaimId{1}, ClaimId{2}, 20).has_value());

    Claim fixed = colour(3, "blue");
    fixed.recorded_at = 20;
    CHECK(try_assert(h, fixed).has_value());
    auto before = h.knowledge.query(caps(Rights::Read), kScope, {}, AsOf{.valid_at = 10, .known_at = 10});
    REQUIRE(before.has_value());
    REQUIRE(before->size() == 1);
    CHECK(before->front().object == "red");
}

TEST_CASE("predicates are multi-valued unless declared single-valued") {
    Harness h;
    h.assert_ok(colour(1, "red"));
    CHECK(try_assert(h, colour(2, "blue")).has_value());
}

TEST_CASE("a promoted inference cannot contradict what Knowledge already holds") {
    Harness h;
    h.knowledge.declare_single_valued("colour");
    h.assert_ok(colour(1, "red"));
    Claim inferred = colour(5, "blue");
    inferred.status = EpistemicStatus::ModelInferred;
    inferred.label = kUntrusted;
    auto auth = h.authorize("knowledge.promote", Operation::Create, inferred.id, kUntrusted, caps(Rights::Create),
                            UserApproval{StepId{1}, kUser}, ClaimId{6});
    REQUIRE(auth.has_value());
    auto r = h.knowledge.promote(*auth, inferred, ClaimId{6}, 20);
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().code == KnowledgeError::Code::Contradiction);
    CHECK(r.error().conflict == ClaimId{1});
}

namespace {
Claim fact(std::uint64_t id, std::uint64_t subject, std::string predicate, std::string object) {
    Claim c = claim(id);
    c.subject = ObjectId{subject};
    c.predicate = std::move(predicate);
    c.object = std::move(object);
    return c;
}
}  // namespace

TEST_CASE("a conjunctive query finds the subjects that match every pattern") {
    Harness h;
    h.assert_ok(fact(1, 10, "colour", "red"));
    h.assert_ok(fact(2, 10, "size", "big"));
    h.assert_ok(fact(3, 11, "colour", "red"));
    h.assert_ok(fact(4, 11, "size", "small"));
    h.assert_ok(fact(5, 12, "size", "big"));
    const AsOf now{.valid_at = 10, .known_at = 10};

    const std::vector<Pattern> red_and_big{{.predicate = "colour", .object = "red"},
                                           {.predicate = "size", .object = "big"}};
    auto both = h.knowledge.subjects_matching(caps(Rights::Read), kScope, red_and_big, now);
    REQUIRE(both.has_value());
    CHECK(*both == std::vector<ObjectId>{ObjectId{10}});

    const std::vector<Pattern> red{{.predicate = "colour", .object = "red"}};
    CHECK(*h.knowledge.subjects_matching(caps(Rights::Read), kScope, red, now) ==
          std::vector<ObjectId>{ObjectId{10}, ObjectId{11}});

    // No patterns match nothing (rather than every subject); no capability, no answer.
    CHECK(h.knowledge.subjects_matching(caps(Rights::Read), kScope, {}, now)->empty());
    CHECK(h.knowledge.subjects_matching(caps(Rights::Write), kScope, red, now).error().code ==
          KnowledgeError::Code::MissingCapability);
}

TEST_CASE("a conjunctive query is as of a time: a retracted fact stops matching from then on") {
    Harness h;
    h.assert_ok(fact(1, 10, "colour", "red"));
    h.assert_ok(fact(2, 10, "size", "big"));
    auto auth = h.authorize("knowledge.retract", Operation::Write, ClaimId{2}, kTrusted, caps(Rights::Write));
    REQUIRE(auth.has_value());
    REQUIRE(h.knowledge.retract(*auth, ClaimId{2}, ClaimId{3}, 20).has_value());

    const std::vector<Pattern> red_and_big{{.predicate = "colour", .object = "red"},
                                           {.predicate = "size", .object = "big"}};
    CHECK(h.knowledge.subjects_matching(caps(Rights::Read), kScope, red_and_big, AsOf{10, 10})->size() == 1);
    CHECK(h.knowledge.subjects_matching(caps(Rights::Read), kScope, red_and_big, AsOf{30, 30})->empty());
}
