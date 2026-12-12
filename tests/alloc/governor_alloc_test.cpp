// Counts heap allocations around Governor operations. Built as its own executable (and not
// under sanitizers) because it replaces the global operator new.

#include <atomic>
#include <cstdlib>
#include <new>

#include <doctest/doctest.h>

#include "aios/core/capability.hpp"

namespace {
std::atomic<std::size_t> g_allocations{0};
}  // namespace

void* operator new(std::size_t size) {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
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

// TODO(roadmap M1.5b): extend to Governor::authorize once audit records and denials stop
// using std::string and std::vector.
