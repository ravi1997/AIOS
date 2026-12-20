// Counts heap allocations around Governor operations. Built as its own executable (and not
// under sanitizers) because it replaces the global operator new.

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>

#include <doctest/doctest.h>

#include "aios/core/capability.hpp"
#include "aios/core/ed25519.hpp"
#include "aios/core/governor.hpp"
#include "alloc_counter.hpp"

std::atomic<std::size_t> g_allocations{0};
std::atomic<std::size_t> g_fail_at{std::numeric_limits<std::size_t>::max()};

void* operator new(std::size_t size) {
    if (g_allocations.fetch_add(1, std::memory_order_relaxed) == g_fail_at.load(std::memory_order_relaxed)) {
        throw std::bad_alloc{};
    }
    if (void* p = std::malloc(size == 0 ? 1 : size)) {  // NOLINT(cppcoreguidelines-no-malloc)
        return p;
    }
    throw std::bad_alloc{};
}
void operator delete(void* p) noexcept {
    std::free(p);
}  // NOLINT(cppcoreguidelines-no-malloc)
void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}  // NOLINT(cppcoreguidelines-no-malloc)

using namespace aios::core;

TEST_CASE("building and querying a CapSet never allocates") {
    const auto before = g_allocations.load();
    CapSet set;
    for (std::uint64_t i = 0; i < CapSet::kCapacity; ++i) {
        (void)set.add(Cap{CapId{i}, ObjectId{i % 4}, Rights::Read | Rights::Write, PrincipalId{1}});
    }
    bool any = false;
    for (std::uint64_t i = 0; i < 1000; ++i) {
        any = set.grants(ObjectId{i % 8}, Rights::Write) || any;  // query every time
    }
    const CapSet copy = set;
    CHECK(any);
    CHECK(copy.size() == CapSet::kCapacity);
    CHECK(g_allocations.load() == before);
}

namespace {

constexpr ObjectId kDoc{1};
constexpr PrincipalId kUser{1};
constexpr Budget kPlenty{1'000'000, 1'000'000, 1'000'000};

// Built before counting starts: the Step and its Proposal are the caller's, not the Governor's.
Proposal<StepSpec> propose(Operation op, const char* contract) {
    StepSpec spec{StepId{1},
                  "step",
                  {Effect{op, kDoc, ContentRef::of("payload"), Reversibility::Reversible, kTrusted, contract}},
                  Budget{10, 0, 0}};
    return Proposal<StepSpec>{std::move(spec), {}, {}, kTrusted, {}, JudgeId{1}};
}

struct Fixture {
    ContractRegistry contracts = ContractRegistry::builtin();
    CapTable table;
    AuditLog log;
    Governor gov{Policy{}, contracts, table, log};
    CapSet caps;

    explicit Fixture(Rights r) {
        log.reserve(64);
        caps.add(*table.mint_root(kUser, kDoc, r));
    }
};

}  // namespace

TEST_CASE("a denial allocates nothing and is still audited") {
    Fixture f{Rights::Read};
    const auto proposal = propose(Operation::Write, "object.write");
    const auto before = g_allocations.load();
    const auto result = f.gov.authorize(proposal, f.caps, kPlenty);
    const auto after = g_allocations.load();
    REQUIRE_FALSE(result.has_value());
    CHECK(result.error().reason == DenialReason::MissingCapability);
    CHECK(f.log.entries().size() == 1);
    CHECK(after == before);
}

TEST_CASE("an unknown contract is denied without allocating") {
    Fixture f{Rights::Write};
    const auto proposal = propose(Operation::Write, "no.such.op");
    const auto before = g_allocations.load();
    const auto result = f.gov.authorize(proposal, f.caps, kPlenty);
    const auto after = g_allocations.load();
    REQUIRE_FALSE(result.has_value());
    CHECK(result.error().reason == DenialReason::UnknownContract);
    CHECK(result.error().detail.view() == "unknown contract 'no.such.op'");
    CHECK(after == before);
}

TEST_CASE("authorising a Step allocates nothing, its private copy included") {
    Fixture f{Rights::Write};
    const auto proposal = propose(Operation::Write, "object.write");
    const auto before = g_allocations.load();
    const auto result = f.gov.authorize(proposal, f.caps, kPlenty);
    const auto after = g_allocations.load();
    REQUIRE(result.has_value());
    CHECK(result->value().effects.size() == 1);
    CHECK(f.log.entries().size() == 1);
    CHECK(after == before);
}

namespace {

// Three Steps of two effects each, in a chain. Built before counting starts.
Proposal<Plan> propose_plan() {
    Plan plan;
    plan.goal = GoalId{7};
    for (std::uint64_t i = 1; i <= 3; ++i) {
        plan.steps.push_back(StepSpec{
            StepId{i},
            "step",
            {Effect{Operation::Write, kDoc, ContentRef::of("a"), Reversibility::Reversible, kTrusted, "object.write"},
             Effect{Operation::Write, kDoc, ContentRef::of("b"), Reversibility::Reversible, kTrusted, "object.write"}},
            Budget{10, 0, 0}});
    }
    plan.edges = {PlanEdge{0, 1}, PlanEdge{1, 2}};
    return Proposal<Plan>{std::move(plan), {}, {}, kTrusted, {}, JudgeId{1}};
}

}  // namespace

TEST_CASE("denying a Plan allocates nothing, and audits every effect") {
    Fixture f{Rights::Read};
    const auto proposal = propose_plan();
    const auto before = g_allocations.load();
    const auto result = f.gov.authorize(proposal, f.caps, kPlenty);
    const auto after = g_allocations.load();
    REQUIRE_FALSE(result.has_value());
    CHECK(result.error().reason == DenialReason::MissingCapability);
    REQUIRE(f.log.entries().size() == 6);
    CHECK(f.log.entries()[0].step == StepId{1});
    CHECK(f.log.entries()[5].step == StepId{3});
    CHECK(after == before);
}

TEST_CASE("authorising a Plan allocates only its private copy") {
    Fixture f{Rights::Write};
    const auto proposal = propose_plan();
    auto before = g_allocations.load();
    const Plan copy = proposal.value;
    const auto copying = g_allocations.load() - before;
    before = g_allocations.load();
    const auto result = f.gov.authorize(proposal, f.caps, kPlenty);
    const auto after = g_allocations.load();
    REQUIRE(result.has_value());
    CHECK(result->value().steps.size() == copy.steps.size());
    CHECK(f.log.entries().size() == 6);
    CHECK(after - before == copying);
}

TEST_CASE("a Plan preflight allocates nothing, pass or deny (M1.9)") {
    Fixture f{Rights::Write};
    const auto proposal = propose_plan();
    auto before = g_allocations.load();
    const auto passed = f.gov.check(proposal, f.caps, kPlenty);
    CHECK(g_allocations.load() == before);
    REQUIRE(passed.has_value());
    CHECK(f.log.entries().size() == 6);

    before = g_allocations.load();
    const auto denied = f.gov.check(proposal, f.caps, Budget{1, 0, 0});
    CHECK(g_allocations.load() == before);
    REQUIRE_FALSE(denied.has_value());
    CHECK(f.log.entries().size() == 12);
}

TEST_CASE("an aborted revalidation allocates nothing and is audited") {
    Fixture f{Rights::Write};
    auto token = f.gov.authorize(propose(Operation::Write, "object.write"), f.caps, kPlenty);
    REQUIRE(token.has_value());
    f.table.revoke(f.caps.caps().front().id);
    const auto before = g_allocations.load();
    const bool ok = f.gov.revalidate(*token);
    const auto after = g_allocations.load();
    CHECK_FALSE(ok);
    CHECK(f.log.entries().size() == 2);
    CHECK(f.log.entries().back().verdict == Verdict::Aborted);
    CHECK(after == before);
}

TEST_CASE("an audit record carries a long contract id without allocating") {
    // Longer than any small-string buffer: a std::string id would allocate on every copy.
    const ContractId id{"tool.a_contract_name_well_past_small_string_size"};
    AuditRecord r;
    const auto before = g_allocations.load();
    r.contract = id;
    const AuditRecord copy = r;
    const auto after = g_allocations.load();
    CHECK(copy.contract == id);
    CHECK(after == before);
}

TEST_CASE("copying a Step with a long name allocates nothing for the name") {
    // Longer than any small-string buffer: a std::string name would allocate on every copy.
    const StepSpec spec{StepId{1}, "a_step_name_well_past_any_small_string_size", {}, Budget{}};
    const auto before = g_allocations.load();
    const StepSpec copy = spec;
    const auto after = g_allocations.load();
    CHECK(copy.name == spec.name);
    CHECK(after == before);
}

namespace {

/// Counts records and discards them: durability is the sink's business, not the window's.
class CountingSink final : public AuditSink {
public:
    bool write(std::span<const AuditRecord> records) noexcept override {
        written += records.size();
        return true;
    }
    std::size_t written{0};
};

}  // namespace

TEST_CASE("a windowed audit log appends far past its window without allocating") {
    CountingSink sink;
    AuditLog log{sink, 8};  // preallocates its window
    AuditRecord r;
    r.contract = "object.write";
    const auto before = g_allocations.load();
    for (std::uint64_t i = 0; i < 1000; ++i) {
        r.step = StepId{i};
        CHECK(log.append_each(1, [&](std::size_t) { return r; }).has_value());
    }
    CHECK(g_allocations.load() == before);
    CHECK(sink.written == 1000);
    CHECK(log.count() == 1000);
    CHECK(log.entries().size() <= 16);
}

TEST_CASE("ed25519 key derivation, signing and verifying never allocate") {
    namespace ed = aios::core::ed25519;
    const ed::Seed seed{{0x4c, 0xcd, 0x08, 0x9b}};
    const std::array<std::uint8_t, 3> message{1, 2, 3};
    const auto before = g_allocations.load();
    const auto key = ed::public_key(seed);
    const auto sig = ed::sign(seed, message);
    const bool ok = ed::verify(key, message, sig);
    CHECK(g_allocations.load() == before);
    CHECK(ok);
}
