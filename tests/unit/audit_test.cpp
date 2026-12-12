#include "aios/core/audit.hpp"

#include <cstddef>

#include <doctest/doctest.h>

using namespace aios::core;

TEST_CASE("audit log is hash-chained") {
    AuditLog log;
    CHECK(log.verify());
    CHECK(log.head() == Digest{});

    log.append("first");
    log.append("second");
    REQUIRE(log.entries().size() == 2);
    CHECK(log.entries()[1].prev_hash == log.entries()[0].hash);
    CHECK(log.verify());
}

TEST_CASE("tampering with a copy of the log breaks verification") {
    AuditLog log;
    log.append("allow step#1");
    log.append("deny step#2");
    log.append("allow step#3");

    auto rewritten = log.entries();
    rewritten[0].event = "allow step#99";
    CHECK_FALSE(AuditLog::verify(rewritten));

    auto truncated = log.entries();
    truncated.erase(truncated.begin());
    CHECK_FALSE(AuditLog::verify(truncated));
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

static_assert(!CanDisable<AuditLog>);
static_assert(!CanClear<AuditLog>);
static_assert(!CanTruncate<AuditLog>);
static_assert(!CanMutateEntries<AuditLog>);
static_assert(!CanPop<AuditLog>);
