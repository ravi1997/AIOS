// M1.5d: the AuditLog keeps a bounded in-memory window; the sink keeps the whole chain.

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include <doctest/doctest.h>

#include "aios/core/audit.hpp"

using namespace aios::core;

namespace {

AuditRecord draft(std::uint64_t step) {
    AuditRecord r;
    r.step = StepId{step};
    r.contract = "object.write";
    r.verdict = Verdict::Allowed;
    return r;
}

/// Keeps every record and reads them back by seq, like a disk would.
class StoreSink final : public AuditSink {
public:
    bool write(std::span<const AuditRecord> records) noexcept override {
        if (fail_) {
            return false;
        }
        records_.insert(records_.end(), records.begin(), records.end());
        return true;
    }
    std::size_t read(std::uint64_t first_seq, std::span<AuditRecord> out) const noexcept override {
        std::size_t n = 0;
        for (std::uint64_t s = first_seq; n < out.size() && s >= 1 && s <= records_.size(); ++s) {
            out[n++] = records_[s - 1];
        }
        return n;
    }
    std::vector<AuditRecord> records_;
    bool fail_{false};
};

/// Durable, but cannot read anything back.
class WriteOnlySink final : public AuditSink {
public:
    bool write(std::span<const AuditRecord> /*records*/) noexcept override { return true; }
};

}  // namespace

TEST_CASE("a window must hold at least one record") {
    StoreSink sink;
    CHECK_THROWS_AS(AuditLog(sink, 0), std::invalid_argument);
}

TEST_CASE("a windowed log keeps the newest records in memory and the whole chain in the sink") {
    StoreSink sink;
    AuditLog log{sink, 4};
    for (std::uint64_t i = 1; i <= 25; ++i) {
        REQUIRE(log.append(draft(i)) == AuditId{i});  // ids stay gapless past the window
    }
    CHECK(log.count() == 25);
    CHECK(log.entries().size() >= 4);
    CHECK(log.entries().size() <= 8);
    CHECK(log.entries().back().seq == 25);
    CHECK(log.head() == log.entries().back().self);
    REQUIRE(sink.records_.size() == 25);
    CHECK(AuditLog::verify(sink.records_));  // the sink's copy is one unbroken chain
    CHECK(sink.records_.back().self == log.head());
    CHECK(log.verify());
}

TEST_CASE("verify reads the whole chain back from the sink, so tampering on disk is caught") {
    StoreSink sink;
    AuditLog log{sink, 2};
    for (std::uint64_t i = 1; i <= 40; ++i) {
        REQUIRE(log.append(draft(i)).has_value());
    }
    REQUIRE(log.verify());
    sink.records_[3].step = StepId{999};  // long since dropped from memory
    CHECK_FALSE(log.verify());
}

TEST_CASE("verify fails closed when dropped records cannot be read back") {
    WriteOnlySink sink;
    AuditLog log{sink, 2};
    REQUIRE(log.append(draft(1)).has_value());
    CHECK(log.verify());  // everything is still in memory
    for (std::uint64_t i = 2; i <= 10; ++i) {
        REQUIRE(log.append(draft(i)).has_value());
    }
    CHECK_FALSE(log.verify());  // records 1.. left memory and the sink cannot prove them
}

TEST_CASE("a sink that lost its newest records does not verify") {
    StoreSink sink;
    AuditLog log{sink, 2};
    for (std::uint64_t i = 1; i <= 10; ++i) {
        REQUIRE(log.append(draft(i)).has_value());
    }
    sink.records_.pop_back();
    CHECK_FALSE(log.verify());
}

TEST_CASE("a failed write in a windowed log drops only that batch and exhausts the log") {
    StoreSink sink;
    AuditLog log{sink, 3};
    for (std::uint64_t i = 1; i <= 7; ++i) {
        REQUIRE(log.append(draft(i)).has_value());
    }
    const auto head = log.head();
    sink.fail_ = true;
    CHECK(log.append_batch({draft(8), draft(9)}).error() == AuditError::Exhausted);
    CHECK(log.exhausted());
    CHECK(log.count() == 7);
    CHECK(log.head() == head);
    CHECK(log.entries().back().seq == 7);
    sink.fail_ = false;
    CHECK(log.append(draft(10)).error() == AuditError::Exhausted);  // fails closed for good
    CHECK(log.verify());
}

TEST_CASE("a batch larger than the window is still written whole") {
    StoreSink sink;
    AuditLog log{sink, 2};
    REQUIRE(log.append(draft(1)).has_value());
    std::vector<AuditRecord> batch;
    for (std::uint64_t i = 2; i <= 6; ++i) {
        batch.push_back(draft(i));
    }
    REQUIRE(log.append_batch(std::move(batch)) == AuditId{6});
    CHECK(sink.records_.size() == 6);
    CHECK(log.verify());
}

TEST_CASE("an unbounded log keeps everything, as before") {
    AuditLog log;
    for (std::uint64_t i = 1; i <= 20; ++i) {
        REQUIRE(log.append(draft(i)).has_value());
    }
    CHECK(log.entries().size() == 20);
    CHECK(log.count() == 20);
    CHECK(log.verify());
}
