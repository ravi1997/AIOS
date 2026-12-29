// A snooze that fails to allocate must leave the review as it was (review of #678): not a
// permanent dismissal without its end time.

#include <new>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "aios/sim/review.hpp"
#include "alloc_counter.hpp"

using aios::core::Instant;
using aios::sim::EventQueue;

namespace review_alloc_test {

struct Unused {
    int thing{0};
    Instant since{0};

    friend bool operator==(const Unused&, const Unused&) = default;
    friend auto operator<=>(const Unused&, const Unused&) = default;
    friend auto order_key(const Unused& u) noexcept { return std::pair{u.since, u.thing}; }
};

class Toy : public aios::sim::Review<Toy, Unused> {
public:
    explicit Toy(EventQueue& queue) : Review{queue, 10, 5} {}
    void sweep(Instant now) {
        update(now, unused, [](const Unused&) { return true; });
    }
    bool dismiss(int thing) {
        return dismiss_if([&](const Unused& u) { return u.thing == thing; });
    }
    std::vector<Unused> unused;
};

}  // namespace review_alloc_test

TEST_CASE("a snooze that cannot allocate changes nothing, and a retry succeeds (review of #678)") {
    EventQueue queue;
    review_alloc_test::Toy r{queue};
    r.unused = {{1, 0}, {2, 0}};
    r.sweep(20);
    const auto before = r.state();
    REQUIRE(before.pending.size() == 2);
    const review_alloc_test::Unused one{1, 0};

    for (std::size_t n = 0; n < 4; ++n) {
        bool threw = false;
        try {
            const FailAllocation fail{n};
            if (r.snooze_pending(one, 50, [&] { return r.dismiss(1); })) {
                break;  // n allocations were enough: it succeeded
            }
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        REQUIRE(threw);
        CHECK(r.state() == before);  // all or nothing
        CHECK_FALSE(r.snoozed_until(one).has_value());
    }
    CHECK(r.snoozed_until(one) == 50);
    CHECK(r.dismissed() == std::vector{one});
}

TEST_CASE("a restore that cannot allocate leaves the review as it was (review of #678)") {
    EventQueue queue;
    review_alloc_test::Toy saved_from{queue};
    saved_from.unused = {{1, 0}, {2, 0}, {3, 0}};
    saved_from.sweep(20);
    for (int t : {1, 2}) {
        REQUIRE(saved_from.snooze_pending(review_alloc_test::Unused{t, 0}, 50, [&] { return saved_from.dismiss(t); }));
    }
    const auto saved = saved_from.state();
    REQUIRE(saved.snoozed.size() == 2);

    review_alloc_test::Toy r{queue};
    r.unused = saved_from.unused;
    r.sweep(20);
    const auto before = r.state();
    bool restored = false;
    for (std::size_t n = 0; n < 64 && !restored; ++n) {
        try {
            const FailAllocation fail{n};
            r.restore(saved, 30);
            restored = true;
        } catch (const std::bad_alloc&) {
            CHECK(r.state() == before);  // nothing half-restored
        }
    }
    REQUIRE(restored);
    CHECK(r.state() == saved);
    r.sweep(49);
    CHECK(r.dismissed().size() == 2);
    r.sweep(50);  // the restored deadlines still wake them
    CHECK(r.dismissed().empty());
    CHECK(r.pending().size() == 3);
}
