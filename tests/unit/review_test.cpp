#include "aios/sim/review.hpp"

#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

using aios::core::Instant;
using aios::sim::EventQueue;

namespace {

struct Unused {
    int thing{0};
    Instant since{0};

    friend bool operator==(const Unused&, const Unused&) = default;
    friend auto order_key(const Unused& u) noexcept { return std::pair{u.since, u.thing}; }
    friend auto operator<=>(const Unused&, const Unused&) = default;
};

/// The smallest review: `last_use` says since when each thing is unused; odd things are eligible.
class ToyReview : public aios::sim::Review<ToyReview, Unused> {
public:
    ToyReview(EventQueue& queue, Instant idle, Instant period) : Review{queue, idle, period} {}

    void sweep(Instant now) {
        ++sweeps;
        std::vector<Unused> found;
        for (const auto& [thing, since] : last_use) {
            found.push_back(Unused{thing, since});
        }
        update(now, found, [this](const Unused& u) { return u.thing % 2 == 1 || even_ok; });
    }
    bool dismiss(int thing) {
        return dismiss_if([&](const Unused& u) { return u.thing == thing; });
    }
    bool reconsider(int thing) {
        return reconsider_if([&](const Unused& u) { return u.thing == thing; });
    }

    std::map<int, Instant> last_use;
    bool even_ok{false};
    int sweeps{0};
};

}  // namespace

TEST_CASE("Review keeps suggestions and dismissals in step with what is unused (M2.105)") {
    EventQueue queue;
    CHECK_THROWS_AS(ToyReview(queue, 10, 0), std::invalid_argument);
    ToyReview r{queue, 10, 5};
    r.last_use = {{1, 0}, {2, 0}, {3, 8}};
    r.sweep(10);
    CHECK(r.pending() == std::vector{Unused{1, 0}});  // 2 not eligible, 3 not idle long enough
    r.sweep(20);
    CHECK(r.pending() == std::vector{Unused{1, 0}, Unused{3, 8}});

    CHECK(r.dismiss(1));
    CHECK_FALSE(r.dismiss(1));
    r.sweep(30);
    CHECK(r.dismissed() == std::vector{Unused{1, 0}});  // still unused from 0: stays kept
    CHECK(r.pending() == std::vector{Unused{3, 8}});

    r.last_use[1] = 25;   // used again: the dismissal lapses, and later it is a new suggestion
    r.last_use.erase(3);  // gone: its suggestion lapses
    r.sweep(30);
    CHECK(r.dismissed().empty());
    CHECK(r.pending().empty());
    r.sweep(35);
    CHECK(r.pending() == std::vector{Unused{1, 25}});

    r.even_ok = true;  // eligibility is checked on every sweep, for new and standing suggestions
    r.sweep(35);
    CHECK(r.pending() == std::vector{Unused{2, 0}, Unused{1, 25}});  // oldest first (order_key)
    r.even_ok = false;
    r.sweep(35);
    CHECK(r.pending() == std::vector{Unused{1, 25}});
}

TEST_CASE("Review restores only what holds, and a destroyed review's queued sweep does nothing (M2.105)") {
    EventQueue queue;
    auto r = std::make_unique<ToyReview>(queue, 10, 5);
    r->last_use = {{1, 0}, {3, 0}};
    r->restore({{Unused{1, 0}, Unused{1, 0}, Unused{3, 0}, Unused{5, 0}}, {Unused{3, 0}}}, 20);
    CHECK(r->pending() == std::vector{Unused{1, 0}});  // repeat gone, 3 dismissed, 5 no longer unused
    CHECK(r->dismissed() == std::vector{Unused{3, 0}});
    CHECK(r->reconsider(3));
    CHECK_FALSE(r->reconsider(3));

    r->start();
    r->start();  // starting twice schedules one sweep
    queue.run(5);
    CHECK(r->sweeps == 2);  // restore's and the scheduled one
    r.reset();
    queue.run(10);  // the queued sweep finds the review gone
}

// Not in an anonymous namespace: Counted::operator== is required by the ordering concept but
// never called, which clang would flag for an internal function.
namespace review_test {

std::size_t g_compares = 0;  ///< Comparisons of Counted, to bound the work of one sweep.

struct Counted {
    int thing{0};
    Instant since{0};

    friend bool operator==(const Counted& a, const Counted& b) {
        ++g_compares;
        return a.thing == b.thing && a.since == b.since;
    }
    friend auto operator<=>(const Counted& a, const Counted& b) {
        ++g_compares;
        return std::tie(a.thing, a.since) <=> std::tie(b.thing, b.since);
    }
    friend auto order_key(const Counted& c) noexcept { return std::pair{c.since, c.thing}; }
};

class BigReview : public aios::sim::Review<BigReview, Counted> {
public:
    explicit BigReview(EventQueue& queue) : Review{queue, 10, 5} {}
    void sweep(Instant now) {
        update(now, unused, [](const Counted& c) { return c.thing % 3 != 0; });
    }
    bool dismiss(int thing) {
        return dismiss_if([&](const Counted& c) { return c.thing == thing; });
    }
    std::vector<Counted> unused;
};

}  // namespace review_test

using review_test::BigReview;
using review_test::Counted;
using review_test::g_compares;

TEST_CASE("a Review sweep over many unused things does O(n log n) comparisons (M2.109)") {
    constexpr int kN = 20'000;
    EventQueue queue;
    BigReview r{queue};
    for (int i = 0; i < kN; ++i) {
        r.unused.push_back(Counted{i, 0});
    }
    g_compares = 0;
    r.sweep(100);
    CHECK(r.pending().size() == 13'333);
    r.sweep(100);  // a second sweep keeps what stands
    CHECK(r.pending().size() == 13'333);
    REQUIRE(r.dismiss(1));
    r.unused.erase(r.unused.begin() + 2);  // thing 2 is used again
    r.sweep(100);
    CHECK(r.pending().size() == 13'331);
    CHECK(r.dismissed().size() == 1);
    // Linear scans would need about kN * kN / 2 comparisons per sweep.
    CHECK(g_compares < std::size_t{kN} * 3 * 64);
}

TEST_CASE("a snoozed dismissal lapses at its time and the thing is suggested again (M2.110)") {
    EventQueue queue;
    ToyReview r{queue, 10, 5};
    r.last_use = {{1, 0}, {3, 0}};
    r.sweep(20);
    REQUIRE(r.pending() == std::vector{Unused{1, 0}, Unused{3, 0}});
    CHECK_FALSE(r.snooze(Unused{1, 0}, 50));  // only a dismissal can be snoozed
    REQUIRE(r.dismiss(1));
    REQUIRE(r.dismiss(3));
    CHECK(r.snooze(Unused{1, 0}, 50));
    CHECK(r.snoozed_until(Unused{1, 0}) == 50);
    CHECK_FALSE(r.snoozed_until(Unused{3, 0}).has_value());  // kept for good

    // Saved and restored with the snooze.
    const auto saved = r.state();
    ToyReview again{queue, 10, 5};
    again.last_use = r.last_use;
    again.restore(saved, 30);
    CHECK(again.snoozed_until(Unused{1, 0}) == 50);

    r.sweep(49);
    CHECK(r.pending().empty());
    r.sweep(50);
    CHECK(r.pending() == std::vector{Unused{1, 0}});  // woke, still unused
    CHECK(r.dismissed() == std::vector{Unused{3, 0}});
    CHECK_FALSE(r.snoozed_until(Unused{1, 0}).has_value());

    // Reconsidering a snoozed dismissal drops its snooze too.
    REQUIRE(r.dismiss(1));
    REQUIRE(r.snooze(Unused{1, 0}, 90));
    REQUIRE(r.reconsider(1));
    CHECK_FALSE(r.snoozed_until(Unused{1, 0}).has_value());
}

TEST_CASE("many standing snoozes keep a sweep O(n log n) (review of #678)") {
    constexpr int kN = 20'000;
    EventQueue queue;
    BigReview r{queue};
    for (int i = 0; i < kN; ++i) {
        r.unused.push_back(Counted{i, 0});
    }
    r.sweep(100);
    for (int i = 1; i < kN; i += 3) {
        REQUIRE(r.dismiss(i));
        REQUIRE(r.snooze(Counted{i, 0}, i % 2 == 0 ? 200 : 300));
    }
    g_compares = 0;
    r.sweep(150);  // nothing wakes
    r.sweep(200);  // the even ones wake
    CHECK(g_compares < std::size_t{kN} * 3 * 64);
    CHECK_FALSE(r.snoozed_until(Counted{4, 0}).has_value());
    CHECK(r.snoozed_until(Counted{1, 0}) == 300);
}

TEST_CASE("Review counts what each sweep did: suggested, lapsed, woke, and what stands after (M2.115)") {
    using Counts = ToyReview::SweepCounts;
    EventQueue queue;
    ToyReview r{queue, 10, 5};
    CHECK(r.last_sweep() == Counts{});  // no sweep yet
    r.even_ok = true;
    r.last_use = {{1, 0}, {2, 0}, {3, 0}, {4, 0}};
    r.sweep(10);
    CHECK(r.last_sweep() == Counts{.suggested = 4, .pending = 4});

    REQUIRE(r.dismiss(1));  // kept for good
    REQUIRE(r.dismiss(2));  // snoozed until 20
    REQUIRE(r.snooze(Unused{2, 0}, 20));
    r.sweep(15);
    CHECK(r.last_sweep() == Counts{.pending = 2, .kept = 1, .snoozed = 1});

    r.last_use[1] = 14;  // the kept one was used: its dismissal lapses
    r.last_use[3] = 14;  // a suggestion was used: it lapses
    r.sweep(20);         // and the snooze of 2 ends: suggested again
    CHECK(r.last_sweep() == Counts{.suggested = 1, .lapsed = 2, .woke = 1, .pending = 2});
}
