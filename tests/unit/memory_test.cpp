#include "aios/services/memory.hpp"

#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"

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
CapSet alice(Rights r) {
    return caps(kAliceSpace, r, kAlice);
}
CapSet bob(Rights r) {
    return caps(kBobSpace, r, kBob);
}

Claim episode(std::uint64_t id, std::string object, Instant at = 10) {
    Claim c{};
    c.id = ClaimId{id};
    c.subject = ObjectId{1};
    c.predicate = "said";
    c.object = std::move(object);
    c.valid_from = at;
    c.recorded_at = at;
    c.status = EpistemicStatus::UserAsserted;
    return c;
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
    }

    std::expected<Authorized<StepSpec>, Denial> authorize(const ContractId& contract, Operation op, ObjectId space,
                                                          std::vector<std::string> payloads, const CapSet& held,
                                                          Reversibility rev = Reversibility::Reversible,
                                                          std::optional<UserApproval> approval = std::nullopt) {
        StepSpec spec{StepId{1}, StepName{contract.view()}, {}, Budget{1, 0, 0}};
        for (auto& p : payloads) {
            spec.effects.push_back(Effect{op, space, ContentRef::of(std::move(p)), rev, kTrusted, contract});
        }
        return gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held, kPlenty, approval);
    }

    void record(ObjectId space, const CapSet& held, const Claim& c, std::string kind = "episode") {
        auto auth = authorize("memory.record", Operation::Create, space, {MemoryService::payload_for(c.id)}, held);
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, std::move(kind)).has_value());
    }

    std::vector<Claim> recall(const CapSet& held, ObjectId space, Instant now = 10) {
        auto r = memory.recall(held, space, {}, now);
        REQUIRE(r.has_value());
        return *r;
    }
};

}  // namespace

TEST_CASE("memory registers its contracts; forget is irreversible") {
    Harness h;
    for (const char* id :
         {"memory.record", "memory.recall", "memory.list", "memory.forget", "memory.share", "memory.unshare"}) {
        CHECK(h.contracts.find(id) != nullptr);
    }
    CHECK(h.contracts.find("memory.forget")->floor == Reversibility::Irreversible);
    CHECK(h.contracts.find("memory.unshare")->inverse == std::nullopt);
    CHECK(h.contracts.find("memory.share")->inverse == ContractId{"memory.unshare"});
}

TEST_CASE("a record is owned by the space's principal and not shared by default") {
    Harness h;
    h.record(kAliceSpace, alice(Rights::Create), episode(1, "hello"));
    CHECK(h.memory.owner_of(ClaimId{1}) == kAlice);
    CHECK(h.recall(alice(Rights::Read), kAliceSpace).size() == 1);
    CHECK(h.recall(bob(Rights::Read), kBobSpace).empty());
    // Bob cannot read Alice's space without a capability to it.
    CHECK(h.memory.recall(bob(Rights::Read), kAliceSpace, {}, 10).error().code == MemoryError::Code::MissingCapability);
}

TEST_CASE("recording into someone else's space needs a capability to it") {
    Harness h;
    auto auth = h.authorize("memory.record", Operation::Create, kAliceSpace, {MemoryService::payload_for(ClaimId{1})},
                            bob(Rights::Create));
    CHECK_FALSE(auth.has_value());  // the Governor refuses first
}

TEST_CASE("sharing is explicit, per record, and revocable") {
    Harness h;
    h.record(kAliceSpace, alice(Rights::Create), episode(1, "shared"));
    h.record(kAliceSpace, alice(Rights::Create), episode(2, "private"));

    auto share = h.authorize("memory.share", Operation::Write, kAliceSpace,
                             {MemoryService::share_payload(ClaimId{1}, kBob)}, alice(Rights::Write | Rights::Delegate));
    REQUIRE(share.has_value());
    REQUIRE(h.memory.share(*share, ClaimId{1}, kBob).has_value());

    auto seen = h.recall(bob(Rights::Read), kBobSpace);
    REQUIRE(seen.size() == 1);
    CHECK(seen[0].id == ClaimId{1});

    auto unshare =
        h.authorize("memory.unshare", Operation::Write, kAliceSpace, {MemoryService::share_payload(ClaimId{1}, kBob)},
                    alice(Rights::Write | Rights::Delegate));
    REQUIRE(unshare.has_value());
    REQUIRE(h.memory.unshare(*unshare, ClaimId{1}, kBob).has_value());
    CHECK(h.recall(bob(Rights::Read), kBobSpace).empty());
}

TEST_CASE("forget erases content and leaves an audit tombstone with the hash, never the content") {
    Harness h;
    h.record(kAliceSpace, alice(Rights::Create), episode(1, "my secret diary entry"));
    // The owner can read the record's salt while it exists and keep it as private proof.
    const auto salt = h.memory.salt_of(alice(Rights::Read), kAliceSpace, ClaimId{1});
    REQUIRE(salt.has_value());
    const Digest hash = MemoryService::content_hash(episode(1, "my secret diary entry"), *salt);

    SUBCASE("forget is irreversible, so the Governor asks the user") {
        auto auth = h.authorize("memory.forget", Operation::Delete, kAliceSpace,
                                {MemoryService::payload_for(ClaimId{1})}, alice(Rights::Delete));
        REQUIRE_FALSE(auth.has_value());
        CHECK(auth.error().reason == DenialReason::NeedsApproval);
    }
    SUBCASE("with approval the record is gone and the tombstone remains") {
        auto auth =
            h.authorize("memory.forget", Operation::Delete, kAliceSpace, {MemoryService::payload_for(ClaimId{1})},
                        alice(Rights::Delete), Reversibility::Irreversible, UserApproval{StepId{1}, kAlice});
        REQUIRE(auth.has_value());
        REQUIRE(h.memory.forget(*auth, ClaimId{1}).has_value());

        CHECK(h.recall(alice(Rights::Read), kAliceSpace).empty());
        CHECK(h.memory.size() == 0);

        // Audit records hold digests only, so the content cannot be in the log at all.
        const AuditRecord& tombstone = h.audit.entries().back();
        CHECK(tombstone.contract == "memory.forget");
        CHECK(tombstone.verdict == Verdict::Committed);
        CHECK(tombstone.args == hash);
        // Without the (now erased) salt the content cannot be confirmed by guessing it.
        CHECK(tombstone.args != MemoryService::content_hash(episode(1, "my secret diary entry"), Digest{}));
        CHECK_FALSE(h.memory.salt_of(alice(Rights::Read), kAliceSpace, ClaimId{1}).has_value());
        CHECK(tombstone.actor == kAlice);
        CHECK(tombstone.step == StepId{1});
        CHECK(tombstone.effective == Reversibility::Irreversible);
        CHECK(h.audit.verify());
    }
}

TEST_CASE("retention expires records by kind and tombstones each one") {
    Harness h;
    h.memory.set_retention("conversation", 100);
    h.record(kAliceSpace, alice(Rights::Create), episode(1, "chat", 10), "conversation");
    h.record(kAliceSpace, alice(Rights::Create), episode(2, "likes tea", 10), "preference");
    const auto salt = h.memory.salt_of(alice(Rights::Read), kAliceSpace, ClaimId{1});
    REQUIRE(salt.has_value());
    const std::size_t before = h.audit.entries().size();

    CHECK(h.memory.expire(109) == 0);
    CHECK(h.memory.expire(110) == 1);
    CHECK(h.memory.size() == 1);
    CHECK(h.memory.owner_of(ClaimId{2}) == kAlice);
    REQUIRE(h.audit.entries().size() == before + 1);
    const AuditRecord& tombstone = h.audit.entries().back();
    CHECK(tombstone.contract == "memory.forget");
    CHECK(tombstone.actor == MemoryService::kRetentionActor);
    CHECK(tombstone.args == MemoryService::content_hash(episode(1, "chat", 10), *salt));
}

TEST_CASE("an authorization names one record; it cannot be reused for another") {
    Harness h;
    h.record(kAliceSpace, alice(Rights::Create), episode(1, "a"));
    auto auth = h.authorize("memory.record", Operation::Create, kAliceSpace, {MemoryService::payload_for(ClaimId{2})},
                            alice(Rights::Create));
    REQUIRE(auth.has_value());
    CHECK(h.memory.record(*auth, episode(3, "b"), "episode").error().code == MemoryError::Code::NotAuthorized);
}

namespace {

class SwitchableSink final : public AuditSink {
public:
    bool ok{true};
    [[nodiscard]] bool write(std::span<const AuditRecord>) noexcept override { return ok; }
};

}  // namespace

TEST_CASE("forget fails closed: no tombstone, no erasure") {
    SwitchableSink sink;
    AuditLog audit{sink};
    ContractRegistry contracts = ContractRegistry::builtin();
    REQUIRE(MemoryService::register_contracts(contracts));
    Governor gov{Policy{}, contracts, table(), audit};
    MemoryService memory{audit, gov, table(), aios::test::kMemorySecret};
    REQUIRE(memory.open_space(kAliceSpace, kAlice));

    const StepSpec rec{StepId{1},
                       "r",
                       {Effect{Operation::Create, kAliceSpace, ContentRef::of(MemoryService::payload_for(ClaimId{1})),
                               Reversibility::Reversible, kTrusted, "memory.record"}},
                       Budget{1, 0, 0}};
    auto r = gov.authorize(Proposal<StepSpec>{rec, {}, {}, kTrusted, {}, JudgeId{1}}, alice(Rights::Create), kPlenty);
    REQUIRE(r.has_value());
    REQUIRE(memory.record(*r, episode(1, "x"), "conversation").has_value());

    const StepSpec fgt{StepId{2},
                       "f",
                       {Effect{Operation::Delete, kAliceSpace, ContentRef::of(MemoryService::payload_for(ClaimId{1})),
                               Reversibility::Irreversible, kTrusted, "memory.forget"}},
                       Budget{1, 0, 0}};
    auto f = gov.authorize(Proposal<StepSpec>{fgt, {}, {}, kTrusted, {}, JudgeId{1}}, alice(Rights::Delete), kPlenty,
                           UserApproval{StepId{2}, kAlice});
    REQUIRE(f.has_value());

    sink.ok = false;  // the disk fills up after the Governor decided
    CHECK(memory.forget(*f, ClaimId{1}).error().code == MemoryError::Code::AuditUnavailable);
    CHECK(memory.size() == 1);

    memory.set_retention("conversation", 1);
    CHECK(memory.expire(1'000) == 0);
    CHECK(memory.size() == 1);
}

TEST_CASE("a forged capability recalls nothing, and a revoked one stops forget") {
    Harness h;
    h.record(kAliceSpace, alice(Rights::Create), episode(1, "x"));
    CapSet forged;
    forged.add(Cap{CapId{5}, kAliceSpace, Rights::Read, kAlice});
    CHECK(h.memory.recall(forged, kAliceSpace, {}, 10).error().code == MemoryError::Code::MissingCapability);

    const CapSet del = alice(Rights::Delete);
    auto auth = h.authorize("memory.forget", Operation::Delete, kAliceSpace, {MemoryService::payload_for(ClaimId{1})},
                            del, Reversibility::Irreversible, UserApproval{StepId{1}, kAlice});
    REQUIRE(auth.has_value());
    table().revoke(del.caps().front().id);
    CHECK(h.memory.forget(*auth, ClaimId{1}).error().code == MemoryError::Code::MissingCapability);
    CHECK(h.memory.size() == 1);
}

TEST_CASE("each record gets its own salt, so equal contents leave unlinkable tombstones") {
    Harness h;
    h.record(kAliceSpace, alice(Rights::Create), episode(1, "same words"));
    h.record(kAliceSpace, alice(Rights::Create), episode(2, "same words"));
    const auto a = h.memory.salt_of(alice(Rights::Read), kAliceSpace, ClaimId{1});
    const auto b = h.memory.salt_of(alice(Rights::Read), kAliceSpace, ClaimId{2});
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    CHECK(*a != *b);
    // Only the owner's space capability reads a salt.
    CHECK_FALSE(h.memory.salt_of(bob(Rights::Read), kBobSpace, ClaimId{1}).has_value());
}

TEST_CASE("salts are deterministic for a given service secret, so replays match") {
    Harness one;
    Harness two;
    one.record(kAliceSpace, alice(Rights::Create), episode(1, "x"));
    two.record(kAliceSpace, alice(Rights::Create), episode(1, "x"));
    CHECK(one.memory.salt_of(alice(Rights::Read), kAliceSpace, ClaimId{1}) ==
          two.memory.salt_of(alice(Rights::Read), kAliceSpace, ClaimId{1}));
}

TEST_CASE("a public all-zero secret is refused") {
    AuditLog audit;
    const ContractRegistry contracts = ContractRegistry::builtin();
    Governor gov{Policy{}, contracts, table(), audit};
    CHECK_THROWS_AS(MemoryService(audit, gov, table(), Digest{}), std::invalid_argument);
}

// M2.10b: review findings on the Memory service.

TEST_CASE("the service cannot be copied, so erased content or revoked sharing cannot be restored") {
    static_assert(!std::is_copy_constructible_v<MemoryService> && !std::is_copy_assignable_v<MemoryService>);
    static_assert(!std::is_move_constructible_v<MemoryService> && !std::is_move_assignable_v<MemoryService>);
}

TEST_CASE("a forgotten Claim id is retired: an old forget authorization cannot erase a newcomer") {
    Harness h;
    h.record(kAliceSpace, alice(Rights::Create), episode(1, "first"));
    auto forget = h.authorize("memory.forget", Operation::Delete, kAliceSpace, {MemoryService::payload_for(ClaimId{1})},
                              alice(Rights::Delete), Reversibility::Irreversible, UserApproval{StepId{1}, kAlice});
    REQUIRE(forget.has_value());
    REQUIRE(h.memory.forget(*forget, ClaimId{1}).has_value());

    auto again = h.authorize("memory.record", Operation::Create, kAliceSpace, {MemoryService::payload_for(ClaimId{1})},
                             alice(Rights::Create));
    REQUIRE(again.has_value());
    CHECK(h.memory.record(*again, episode(1, "second"), "episode").error().code == MemoryError::Code::DuplicateId);
}

TEST_CASE("no write happens once the audit log is exhausted") {
    SwitchableSink sink;
    AuditLog audit{sink};
    ContractRegistry contracts = ContractRegistry::builtin();
    REQUIRE(MemoryService::register_contracts(contracts));
    Governor gov{Policy{}, contracts, table(), audit};
    MemoryService memory{audit, gov, table(), aios::test::kMemorySecret};
    REQUIRE(memory.open_space(kAliceSpace, kAlice));
    const StepSpec rec{StepId{1},
                       "r",
                       {Effect{Operation::Create, kAliceSpace, ContentRef::of(MemoryService::payload_for(ClaimId{1})),
                               Reversibility::Reversible, kTrusted, "memory.record"}},
                       Budget{1, 0, 0}};
    auto r = gov.authorize(Proposal<StepSpec>{rec, {}, {}, kTrusted, {}, JudgeId{1}}, alice(Rights::Create), kPlenty);
    REQUIRE(r.has_value());

    sink.ok = false;
    const StepSpec other{StepId{9}, "x", {}, Budget{1, 0, 0}};
    (void)gov.authorize(Proposal<StepSpec>{other, {}, {}, kTrusted, {}, JudgeId{1}}, alice(Rights::Create), kPlenty);
    REQUIRE(audit.exhausted());
    CHECK(memory.record(*r, episode(1, "x"), "episode").error().code == MemoryError::Code::AuditUnavailable);
    CHECK(memory.size() == 0);
}

TEST_CASE("a forget tombstone names who acted (as the Governor did) and whose record it was") {
    Harness h;
    h.record(kAliceSpace, alice(Rights::Create), episode(1, "x"));
    // Bob holds Delete on Alice's space (say she delegated it); the Governor audits Bob.
    auto auth = h.authorize("memory.forget", Operation::Delete, kAliceSpace, {MemoryService::payload_for(ClaimId{1})},
                            caps(kAliceSpace, Rights::Delete, kBob), Reversibility::Irreversible,
                            UserApproval{StepId{1}, kBob});
    REQUIRE(auth.has_value());
    REQUIRE(h.memory.forget(*auth, ClaimId{1}).has_value());
    const AuditRecord& tombstone = h.audit.entries().back();
    CHECK(tombstone.actor == kBob);
    CHECK(tombstone.actor == auth->actor());
    CHECK(tombstone.effects == MemoryService::tombstone_effects(ClaimId{1}, kAlice));
}

TEST_CASE("retention tombstones keep the claim id and owner, and never expire future records") {
    Harness h;
    h.memory.set_retention("conversation", 0);
    h.record(kAliceSpace, alice(Rights::Create), episode(1, "later", 100), "conversation");
    CHECK(h.memory.expire(99) == 0);  // recorded after `now`: not yet old enough for any TTL
    CHECK(h.memory.expire(100) == 1);
    const AuditRecord& tombstone = h.audit.entries().back();
    CHECK(tombstone.actor == MemoryService::kRetentionActor);
    CHECK(tombstone.effects == MemoryService::tombstone_effects(ClaimId{1}, kAlice));
}

TEST_CASE("memory.list shows the owner every record in their space, with kind, time and deadline") {
    Harness h;
    h.memory.set_retention("conversation", 100);
    h.record(kAliceSpace, alice(Rights::Create), episode(2, "likes tea", 20), "preference");
    h.record(kAliceSpace, alice(Rights::Create), episode(1, "chat", 10), "conversation");
    h.record(kBobSpace, bob(Rights::Create), episode(3, "bob's", 30));
    auto share = h.authorize("memory.share", Operation::Write, kAliceSpace,
                             {MemoryService::share_payload(ClaimId{2}, kBob)}, alice(Rights::Write | Rights::Delegate));
    REQUIRE(share.has_value());
    REQUIRE(h.memory.share(*share, ClaimId{2}, kBob).has_value());

    auto mine = h.memory.list(alice(Rights::Read), kAliceSpace);
    REQUIRE(mine.has_value());
    REQUIRE(mine->size() == 2);
    CHECK((*mine)[0].id == ClaimId{1});
    CHECK((*mine)[0].kind == "conversation");
    CHECK((*mine)[0].recorded_at == 10);
    CHECK((*mine)[0].expires_at == Instant{110});
    CHECK((*mine)[1].id == ClaimId{2});
    CHECK((*mine)[1].expires_at == std::nullopt);
    CHECK((*mine)[1].shared_with == std::vector<PrincipalId>{kBob});

    // Bob's list holds his own record only, not the one Alice shared with him.
    auto his = h.memory.list(bob(Rights::Read), kBobSpace);
    REQUIRE(his.has_value());
    REQUIRE(his->size() == 1);
    CHECK((*his)[0].id == ClaimId{3});
}

TEST_CASE("memory.list needs Read on the space and drops what was forgotten") {
    Harness h;
    h.record(kAliceSpace, alice(Rights::Create), episode(1, "x"));
    CHECK(h.memory.list(bob(Rights::Read), kAliceSpace).error().code == MemoryError::Code::MissingCapability);
    CHECK(h.memory.list(alice(Rights::Create), kAliceSpace).error().code == MemoryError::Code::MissingCapability);
    CHECK(h.memory.list(alice(Rights::Read), ObjectId{999}).error().code == MemoryError::Code::UnknownSpace);

    auto auth = h.authorize("memory.forget", Operation::Delete, kAliceSpace, {MemoryService::payload_for(ClaimId{1})},
                            alice(Rights::Delete), Reversibility::Irreversible, UserApproval{StepId{1}, kAlice});
    REQUIRE(auth.has_value());
    REQUIRE(h.memory.forget(*auth, ClaimId{1}).has_value());
    auto after = h.memory.list(alice(Rights::Read), kAliceSpace);
    REQUIRE(after.has_value());
    CHECK(after->empty());
}

TEST_CASE("a record whose Claim stops being valid is erased then, or earlier by its kind's TTL (M2.180)") {
    Harness h;
    h.memory.set_retention("conversation", 100);
    Claim brief = episode(1, "until 20");
    brief.valid_to = 20;
    h.record(kAliceSpace, alice(Rights::Create), brief, "note");
    Claim capped = episode(2, "until 500");
    capped.valid_to = 500;
    h.record(kAliceSpace, alice(Rights::Create), capped, "conversation");  // TTL ends at 110
    const auto listed = h.memory.list(alice(Rights::Read), kAliceSpace);
    REQUIRE(listed.has_value());
    REQUIRE(listed->size() == 2);
    CHECK((*listed)[0].expires_at == std::optional<Instant>{20});
    CHECK((*listed)[1].expires_at == std::optional<Instant>{110});
    CHECK(h.memory.expire(19) == 0);
    CHECK(h.memory.expire(20) == 1);
    CHECK(h.memory.owner_of(ClaimId{1}) == std::nullopt);
    CHECK(h.memory.expire(110) == 1);
}

TEST_CASE("retention(kind) reads back the TTL set for a kind, nullopt when none (M2.186)") {
    Harness h;
    CHECK_FALSE(h.memory.retention("conversation").has_value());
    h.memory.set_retention("conversation", 100);
    CHECK(h.memory.retention("conversation").value_or(0) == 100);
    CHECK_FALSE(h.memory.retention("preference").has_value());
}
