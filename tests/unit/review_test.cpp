#include "aios/sim/review.hpp"

#include <map>
#include <memory>
#include <stdexcept>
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
