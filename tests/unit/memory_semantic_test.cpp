#include <algorithm>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../support/fixtures.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/memory.hpp"
#include "aios/services/vector_index.hpp"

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
    HashingEmbedder embedder{64};

    Harness() {
        REQUIRE(memory.open_space(kAliceSpace, kAlice));
        REQUIRE(memory.open_space(kBobSpace, kBob));
    }

    std::expected<Authorized<StepSpec>, Denial> authorize(const ContractId& contract, Operation op, ObjectId space,
                                                          std::string payload, const CapSet& held,
                                                          Reversibility rev = Reversibility::Reversible,
                                                          std::optional<UserApproval> approval = std::nullopt) {
        const StepSpec spec{StepId{1},
                            StepName{contract.view()},
                            {Effect{op, space, ContentRef::of(std::move(payload)), rev, kTrusted, contract}},
                            Budget{1, 0, 0}};
        return gov.authorize(Proposal<StepSpec>{spec, {}, {}, kTrusted, {}, JudgeId{1}}, held, kPlenty, approval);
    }

    void record(ObjectId space, PrincipalId by, const Claim& c) {
        auto auth = authorize("memory.record", Operation::Create, space, MemoryService::payload_for(c.id),
                              caps(space, Rights::Create, by));
        REQUIRE(auth.has_value());
        REQUIRE(memory.record(*auth, c, "episode").has_value());
    }

    std::vector<std::uint64_t> by_meaning(ObjectId space, PrincipalId by, std::string_view text, std::size_t k,
                                          Instant now = 10) {
        auto got = memory.recall_by_meaning(caps(space, Rights::Read, by), space, embedder, text, k, now);
        REQUIRE(got.has_value());
        std::vector<std::uint64_t> out;
        for (const Claim& c : *got) {
            out.push_back(c.id.v);
        }
        return out;
    }
};

}  // namespace

TEST_CASE("recall by meaning ranks the owner's records by similarity, ties by id") {
    Harness h;
    h.record(kAliceSpace, kAlice, episode(1, "visited paris in spring"));
    h.record(kAliceSpace, kAlice, episode(2, "green tea every morning"));
    h.record(kAliceSpace, kAlice, episode(3, "tea"));
    h.record(kAliceSpace, kAlice, episode(4, "booked a flight", 50));  // not yet recorded at 10

    const auto top = h.by_meaning(kAliceSpace, kAlice, "said tea", 2);
    CHECK(top == std::vector<std::uint64_t>{3, 2});
    CHECK(h.by_meaning(kAliceSpace, kAlice, "said tea", 10).size() == 3);
    CHECK(h.by_meaning(kAliceSpace, kAlice, "said tea", 0).empty());
    CHECK(h.by_meaning(kAliceSpace, kAlice, "said tea", 10, 50).size() == 4);
}

TEST_CASE("recall by meaning never returns another principal's records, even shared ones") {
    Harness h;
    h.record(kAliceSpace, kAlice, episode(1, "tea"));
    h.record(kBobSpace, kBob, episode(2, "tea with lemon"));
    auto share =
        h.authorize("memory.share", Operation::Write, kBobSpace, MemoryService::share_payload(ClaimId{2}, kAlice),
                    caps(kBobSpace, Rights::Write | Rights::Delegate, kBob));
    REQUIRE(share.has_value());
    REQUIRE(h.memory.share(*share, ClaimId{2}, kAlice).has_value());

    CHECK(h.by_meaning(kAliceSpace, kAlice, "tea", 10) == std::vector<std::uint64_t>{1});
    CHECK(h.by_meaning(kBobSpace, kBob, "tea", 10) == std::vector<std::uint64_t>{2});
}

TEST_CASE("recall by meaning needs Read on the space and a known space") {
    Harness h;
    h.record(kAliceSpace, kAlice, episode(1, "tea"));
    CHECK(h.memory.recall_by_meaning(caps(kAliceSpace, Rights::Create, kAlice), kAliceSpace, h.embedder, "tea", 1, 10)
              .error()
              .code == MemoryError::Code::MissingCapability);
    CHECK(h.memory.recall_by_meaning(caps(kBobSpace, Rights::Read, kBob), kAliceSpace, h.embedder, "tea", 1, 10)
              .error()
              .code == MemoryError::Code::MissingCapability);
    CHECK(h.memory.recall_by_meaning(caps(ObjectId{999}, Rights::Read, kAlice), ObjectId{999}, h.embedder, "tea", 1, 10)
              .error()
              .code == MemoryError::Code::UnknownSpace);
}

TEST_CASE("a forgotten record is never recalled by meaning") {
    Harness h;
    h.record(kAliceSpace, kAlice, episode(1, "tea"));
    h.record(kAliceSpace, kAlice, episode(2, "coffee"));
    auto forget = h.authorize("memory.forget", Operation::Delete, kAliceSpace, MemoryService::payload_for(ClaimId{1}),
                              caps(kAliceSpace, Rights::Delete, kAlice), Reversibility::Irreversible,
                              UserApproval{StepId{1}, kAlice});
    REQUIRE(forget.has_value());
    REQUIRE(h.memory.forget(*forget, ClaimId{1}).has_value());
    CHECK(h.by_meaning(kAliceSpace, kAlice, "tea", 10) == std::vector<std::uint64_t>{2});
}

TEST_CASE("recall by meaning counts as the owner using exactly the records it returns (review of #659)") {
    Harness h;
    h.record(kAliceSpace, kAlice, episode(1, "visited paris in spring"));
    h.record(kAliceSpace, kAlice, episode(2, "green tea every morning"));
    h.record(kAliceSpace, kAlice, episode(3, "tea"));
    const auto used = [&h](std::uint64_t id) {
        const auto stats = h.memory.recall_stats(caps(kAliceSpace, Rights::Read, kAlice), kAliceSpace);
        REQUIRE(stats.has_value());
        const auto it = std::ranges::find(*stats, ClaimId{id}, &RecallStat::record);
        REQUIRE(it != stats->end());
        return it->last_recall;
    };

    CHECK(h.by_meaning(kAliceSpace, kAlice, "said tea", 0, 15).empty());
    CHECK_FALSE(used(3).has_value());  // k = 0 returned nothing, so nothing was used

    REQUIRE(h.by_meaning(kAliceSpace, kAlice, "said tea", 1, 20) == std::vector<std::uint64_t>{3});
    CHECK(used(3) == Instant{20});
    CHECK_FALSE(used(2).has_value());  // scored but not returned
    CHECK_FALSE(used(1).has_value());

    REQUIRE(h.by_meaning(kAliceSpace, kAlice, "said tea", 1, 12) == std::vector<std::uint64_t>{3});
    CHECK(used(3) == Instant{20});  // an earlier tick never moves use backward
}
