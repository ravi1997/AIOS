#include "aios/core/audit.hpp"

#include <cstddef>
#include <expected>
#include <optional>
#include <stdexcept>
#include <type_traits>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"

using namespace aios::core;

namespace {

AuditRecord draft(std::uint64_t step, Verdict v = Verdict::Allowed) {
    AuditRecord r;
    r.step = StepId{step};
    r.contract = "object.write";
    r.verdict = v;
    r.args = Sha256::hash("payload");
    return r;
}

/// A sink that accepts `capacity` records and then reports the disk full.
class LimitedSink final : public AuditSink {
public:
    explicit LimitedSink(std::size_t capacity) : capacity_(capacity) {}
    bool write(std::span<const AuditRecord> records) noexcept override {
        if (written_ + records.size() > capacity_) {
            return false;  // all-or-nothing
        }
        written_ += records.size();
        return true;
    }
    [[nodiscard]] std::size_t written() const noexcept { return written_; }

private:
    std::size_t capacity_;
    std::size_t written_{0};
};

}  // namespace

TEST_CASE("records are sealed with gapless seq, clock time and a hash chain") {
    AuditLog log;
    Instant t = 100;
    log.set_clock([&] { return t; });
    CHECK(log.head() == Digest{});

    REQUIRE(log.append(draft(1)).has_value());
    t = 250;
    REQUIRE(log.append(draft(2)).has_value());

    REQUIRE(log.entries().size() == 2);
    CHECK(log.entries()[0].seq == 1);
    CHECK(log.entries()[1].seq == 2);
    CHECK(log.entries()[0].at == 100);
    CHECK(log.entries()[1].at == 250);
    CHECK(log.entries()[0].prev == Digest{});
    CHECK(log.entries()[1].prev == log.entries()[0].self);
    CHECK(log.entries()[1].self == record_digest(log.entries()[1]));
    CHECK(log.verify());
}

TEST_CASE("caller-supplied seq, prev and self are ignored") {
    AuditLog log;
    auto r = draft(1);
    r.seq = 99;
    r.prev = Sha256::hash("forged");
    REQUIRE(log.append(r).has_value());
    CHECK(log.entries()[0].seq == 1);
    CHECK(log.entries()[0].prev == Digest{});
    CHECK(log.verify());
}

TEST_CASE("changing any field of a copy breaks verification") {
    AuditLog log;
    for (std::uint64_t i = 1; i <= 3; ++i) {
        REQUIRE(log.append(draft(i)).has_value());
    }

    auto flipped = log.entries();
    flipped[0].verdict = Verdict::Denied;
    CHECK_FALSE(AuditLog::verify(flipped));

    auto relabeled = log.entries();
    relabeled[1].args_label = kUntrusted;
    CHECK_FALSE(AuditLog::verify(relabeled));

    auto truncated = log.entries();
    truncated.erase(truncated.begin());
    CHECK_FALSE(AuditLog::verify(truncated));

    auto gap = log.entries();
    gap.erase(gap.begin() + 1);
    CHECK_FALSE(AuditLog::verify(gap));
}

TEST_CASE("a failed sink write exhausts the log, which then refuses everything") {
    LimitedSink sink{2};
    AuditLog log{sink};
    CHECK(log.append(draft(1)).has_value());
    CHECK(log.append(draft(2)).has_value());
    CHECK_FALSE(log.exhausted());

    auto third = log.append(draft(3));
    REQUIRE_FALSE(third.has_value());
    CHECK(third.error() == AuditError::Exhausted);
    CHECK(log.exhausted());
    CHECK(log.entries().size() == 2);  // nothing un-durable is kept
    CHECK_FALSE(log.append(draft(4)).has_value());
    CHECK(sink.written() == 2);
    CHECK(log.verify());
}

TEST_CASE("the Governor records hashes of arguments, never the arguments") {
    AuditLog log;
    const auto contracts = ContractRegistry::builtin();
    CapTable table;
    Governor gov{Policy{}, contracts, table, log};
    CapSet caps;
    caps.add(*table.mint_root(PrincipalId{7}, ObjectId{1}, Rights::Send));
    const Effect e{Operation::Send, ObjectId{1}, ContentRef::of("top secret body"), Reversibility::Irreversible,
                   kTrusted,        "mail.send"};
    const Proposal<StepSpec> p{StepSpec{StepId{5}, "send", {e}, Budget{}}, {}, {}, kTrusted, {}, JudgeId{3}};

    auto denied = gov.authorize(p, caps, Budget{1'000'000, 0, 0});
    REQUIRE_FALSE(denied.has_value());
    REQUIRE(log.entries().size() == 1);
    const AuditRecord& r = log.entries()[0];
    CHECK(r.verdict == Verdict::Denied);
    CHECK(r.reason == DenialReason::NeedsApproval);
    CHECK(r.args == Sha256::hash("top secret body"));
    CHECK(r.contract == "mail.send");
    CHECK(r.actor == PrincipalId{7});
    CHECK(r.step == StepId{5});
    CHECK(r.proposed_by == JudgeId{3});
    CHECK(r.effective == Reversibility::Irreversible);

    auto approved = gov.authorize(p, caps, Budget{1'000'000, 0, 0}, UserApproval{StepId{5}, PrincipalId{7}});
    REQUIRE(approved.has_value());
    CHECK(log.entries().back().verdict == Verdict::Approved);
    CHECK(log.entries().back().approved_by == PrincipalId{7});
    CHECK(approved->audit() == AuditId{log.entries().back().seq});
}

TEST_CASE("an exhausted log makes the Governor deny everything except reads") {
    LimitedSink sink{0};
    AuditLog log{sink};
    const auto contracts = ContractRegistry::builtin();
    CapTable table;
    Governor gov{Policy{}, contracts, table, log};
    CapSet caps;
    caps.add(*table.mint_root(PrincipalId{1}, ObjectId{1}, Rights::Read | Rights::Write));
    auto step = [](Operation op, const char* contract) {
        return Proposal<StepSpec>{
            StepSpec{StepId{1}, "s", {Effect{op, ObjectId{1}, {}, Reversibility::Pure, kTrusted, contract}}, Budget{}},
            {},
            {},
            kTrusted,
            {},
            JudgeId{1}};
    };

    // The first write cannot be recorded, so it is refused and the log is now exhausted.
    auto first = gov.authorize(step(Operation::Write, "object.write"), caps, Budget{1'000'000, 0, 0});
    REQUIRE_FALSE(first.has_value());
    CHECK(first.error().reason == DenialReason::AuditUnavailable);
    CHECK(log.exhausted());

    auto write = gov.authorize(step(Operation::Write, "object.write"), caps, Budget{1'000'000, 0, 0});
    REQUIRE_FALSE(write.has_value());
    CHECK(write.error().reason == DenialReason::AuditUnavailable);

    CHECK(gov.authorize(step(Operation::Read, "object.read"), caps, Budget{1'000'000, 0, 0}).has_value());
}

// Audit integrity outranks user control: no principal can disable, clear or rewrite the log.
template <class L>
concept CanDisable = requires(L& l) { l.disable(); };
template <class L>
concept CanClear = requires(L& l) { l.clear(); };
template <class L>
concept CanTruncate = requires(L& l) { l.truncate(std::size_t{}); };
template <class L>
concept CanMutateEntries = requires(L& l) { l.entries().clear(); };
template <class L>
concept CanPop = requires(L& l) { l.pop_back(); };
template <class L>
concept CanResetExhaustion = requires(L& l) { l.reset(); };

static_assert(!CanDisable<AuditLog>);
static_assert(!CanClear<AuditLog>);
static_assert(!CanTruncate<AuditLog>);
static_assert(!CanMutateEntries<AuditLog>);
static_assert(!CanPop<AuditLog>);
static_assert(!CanResetExhaustion<AuditLog>);
// A fresh log can never be assigned over (or moved into) one the Governor holds.
static_assert(!std::is_copy_constructible_v<AuditLog>);
static_assert(!std::is_copy_assignable_v<AuditLog>);
static_assert(!std::is_move_constructible_v<AuditLog>);
static_assert(!std::is_move_assignable_v<AuditLog>);

namespace {

Proposal<StepSpec> two_writes() {
    const Effect w{Operation::Write,          ObjectId{1}, ContentRef::of("x"),
                   Reversibility::Reversible, kTrusted,    "object.write"};
    return Proposal<StepSpec>{StepSpec{StepId{9}, "two", {w, w}, Budget{}}, {}, {}, kTrusted, {}, JudgeId{1}};
}

}  // namespace

TEST_CASE("a decision is recorded as one atomic batch") {
    LimitedSink sink{1};  // room for one record, the decision needs two
    AuditLog log{sink};
    const auto contracts = ContractRegistry::builtin();
    CapTable table;
    Governor gov{Policy{}, contracts, table, log};
    CapSet caps;
    caps.add(*table.mint_root(PrincipalId{1}, ObjectId{1}, Rights::Write));

    auto r = gov.authorize(two_writes(), caps, Budget{1'000'000, 0, 0});
    REQUIRE_FALSE(r.has_value());
    CHECK(r.error().reason == DenialReason::AuditUnavailable);
    CHECK(sink.written() == 0);  // no half-recorded "allowed" decision survives
    CHECK(log.entries().empty());
}

TEST_CASE("reads that discover exhaustion still pass, unaudited, with the zero id") {
    LimitedSink sink{1};
    AuditLog log{sink};
    const auto contracts = ContractRegistry::builtin();
    CapTable table;
    Governor gov{Policy{}, contracts, table, log};
    CapSet caps;
    caps.add(*table.mint_root(PrincipalId{1}, ObjectId{1}, Rights::Read | Rights::Write));
    const auto read = Proposal<StepSpec>{
        StepSpec{StepId{2},
                 "r",
                 {Effect{Operation::Read, ObjectId{1}, {}, Reversibility::Pure, kTrusted, "object.read"}},
                 Budget{}},
        {},
        {},
        kTrusted,
        {},
        JudgeId{1}};

    auto first = gov.authorize(read, caps, Budget{1'000'000, 0, 0});  // recorded: seq 1
    REQUIRE(first.has_value());
    CHECK(first->audit() == AuditId{1});

    auto second = gov.authorize(read, caps, Budget{1'000'000, 0, 0});  // sink full now
    REQUIRE(second.has_value());
    CHECK(log.exhausted());
    CHECK(second->audit() == AuditId{0});  // never someone else's record

    auto third = gov.authorize(read, caps, Budget{1'000'000, 0, 0});
    REQUIRE(third.has_value());
    CHECK(third->audit() == AuditId{0});
}

TEST_CASE("an append from inside a batch is rejected, so each batch stays atomic") {
    LimitedSink sink{100};
    AuditLog log{sink};
    REQUIRE(log.append(draft(1)).has_value());

    std::optional<std::expected<AuditId, AuditError>> nested;
    const auto outer = log.append_each(2, [&](std::size_t i) {
        if (i == 0) {
            nested = log.append(draft(99));
        }
        return draft(10 + i);
    });
    REQUIRE(nested.has_value());
    REQUIRE_FALSE(nested->has_value());
    CHECK(nested->error() == AuditError::Busy);
    REQUIRE(outer.has_value());
    CHECK(log.entries().size() == 3);
    CHECK(sink.written() == 3);  // nothing written twice
    CHECK(log.entries()[1].step == StepId{10});
    CHECK(log.verify());
}

TEST_CASE("a batch that throws after a nested append leaves the chain as it was") {
    LimitedSink sink{100};
    AuditLog log{sink};
    REQUIRE(log.append(draft(1)).has_value());
    const auto outer = log.append_each(2, [&](std::size_t i) -> AuditRecord {
        if (i == 1) {
            (void)log.append(draft(99));
            throw std::runtime_error("make failed");
        }
        return draft(10);
    });
    CHECK_FALSE(outer.has_value());
    CHECK(log.entries().size() == 1);
    CHECK(sink.written() == 1);
    CHECK(log.verify());
}
