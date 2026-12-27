#pragma once
// Shared by the alloc_tests binary, which replaces the global operator new
// (tests/alloc/governor_alloc_test.cpp defines these).

#include <atomic>
#include <cstddef>
#include <limits>

/// Heap allocations made so far by this process.
extern std::atomic<std::size_t> g_allocations;
/// The allocation (counted as by g_allocations) that throws std::bad_alloc; max = never.
extern std::atomic<std::size_t> g_fail_at;

/// Makes the `n`-th allocation from now throw (0 = the next one) until the guard ends.
class FailAllocation {
public:
    explicit FailAllocation(std::size_t n) { g_fail_at.store(g_allocations.load() + n); }
    ~FailAllocation() { g_fail_at.store(std::numeric_limits<std::size_t>::max()); }
    FailAllocation(const FailAllocation&) = delete;
    FailAllocation& operator=(const FailAllocation&) = delete;
};
