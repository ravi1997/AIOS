#pragma once

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "aios/core/claim.hpp"
#include "aios/sim/event_queue.hpp"

namespace aios::sim {

/// What the review sweeps share (roadmap M2.105): a sweep every `period` on the simulator clock,
/// the suggestions (`pending`) and the user's dismissals of them, and the state saved across a
/// restart. `Derived` supplies `sweep(now)`, which finds what is unused now and passes it to
/// `update`; `Idle` names one unused thing and when it became unused (`since`), compared whole
/// and totally ordered (so a sweep is O(n log n), M2.109), and `order_key(idle)` (found by ADL)
/// gives the order of `pending()` and `dismissed()`: oldest first, then by id (reviews of #661
/// and #664).
///
/// A suggestion is something unused for at least `idle`. The user can dismiss it to keep the
/// thing: it is not suggested again while it stays unused from the same time. Once it is used (a
/// new `since`) or gone, its suggestion or dismissal lapses at the next sweep. A review may be
/// destroyed with a sweep still queued: that sweep then does nothing.
template <typename Derived, typename Idle>
class Review {
    static_assert(std::totally_ordered<Idle>, "a review sweep sorts what is unused (M2.109)");

public:
    /// What the user decided, to keep across a restart (M2.94): the suggestions and dismissals.
    struct State {
        std::vector<Idle> pending;
        std::vector<Idle> dismissed;

        friend bool operator==(const State&, const State&) = default;
    };

    // Queued sweeps find a review through self_, so it never moves.
    Review(const Review&) = delete;  // NOLINT(bugprone-crtp-constructor-accessibility)
    Review& operator=(const Review&) = delete;
    Review(Review&&) = delete;  // NOLINT(bugprone-crtp-constructor-accessibility)
    Review& operator=(Review&&) = delete;
    ~Review() = default;

    /// Schedules a sweep every `period` from now, until `stop` or destruction. Starting twice
    /// changes nothing.
    void start() {
        running_ = true;
        if (!scheduled_) {
            scheduled_ = true;
            // A tick queued before a stop carries an older generation and does nothing, so a
            // restart sweeps a full period after it (review of #658).
            queue_->schedule_after(period_, [self = std::weak_ptr<Review*>{self_}, generation = generation_] {
                if (const auto alive = self.lock()) {
                    (*alive)->tick(generation);
                }
            });
        }
    }
    /// No further sweeps; the one already scheduled does nothing when it runs, even if this
    /// review has been destroyed or started again by then.
    void stop() noexcept {
        running_ = false;
        scheduled_ = false;
        ++generation_;
    }

    /// The suggestions, oldest first.
    [[nodiscard]] const std::vector<Idle>& pending() const noexcept { return pending_; }
    /// The dismissals still in force, oldest first.
    [[nodiscard]] const std::vector<Idle>& dismissed() const noexcept { return dismissed_; }

    [[nodiscard]] State state() const { return State{pending_, dismissed_}; }
    /// Replaces the suggestions and dismissals with a saved `state`, then sweeps at `now`. Nothing
    /// is trusted from it (review of #664): repeats go, a suggestion also dismissed stays only
    /// dismissed, and the sweep drops whatever no longer holds or is not idle long enough now.
    /// Strong guarantee: if the checking sweep throws, the lists are as before.
    void restore(State state, core::Instant now) {
        dedupe(state.dismissed);
        dedupe(state.pending);
        std::erase_if(state.pending, [&](const Idle& i) { return std::ranges::contains(state.dismissed, i); });
        oldest_first(state.dismissed);  // saved in any order; the sweep sorts pending
        auto previous_pending = std::exchange(pending_, std::move(state.pending));
        auto previous_dismissed = std::exchange(dismissed_, std::move(state.dismissed));
        try {
            static_cast<Derived*>(this)->sweep(now);
        } catch (...) {
            pending_ = std::move(previous_pending);
            dismissed_ = std::move(previous_dismissed);
            throw;
        }
    }

protected:
    /// Unused for at least `idle` at `now`.
    [[nodiscard]] bool idle_at(core::Instant since, core::Instant now) const noexcept {
        return now >= since && now - since >= idle_;
    }

    /// One sweep's result: `unused` is everything unused at `now`, each once, in the order new
    /// suggestions are added. Dismissals not in it lapse; suggestions lapse unless in it, idle long enough and
    /// `eligible`; then whatever in it is idle long enough, eligible, and neither suggested nor
    /// dismissed is suggested. `eligible` may read `dismissed()`, which is already pruned. All or
    /// nothing: if anything throws, the lists are as before.
    template <typename Eligible>
    void update(core::Instant now, const std::vector<Idle>& unused, Eligible eligible) {
        all_or_nothing([&] {
            // Sorted copies, so each membership test is a binary search (M2.109): Idle is ordered.
            std::vector<Idle> sorted_unused = unused;
            std::ranges::sort(sorted_unused);
            const auto holds = [&](const Idle& i) { return std::ranges::binary_search(sorted_unused, i); };
            std::erase_if(dismissed_, [&](const Idle& i) { return !holds(i); });
            std::erase_if(pending_, [&](const Idle& i) { return !holds(i) || !idle_at(i.since, now) || !eligible(i); });
            std::vector<Idle> known = pending_;
            known.insert(known.end(), dismissed_.begin(), dismissed_.end());
            std::ranges::sort(known);
            for (const Idle& i : unused) {
                if (idle_at(i.since, now) && !std::ranges::binary_search(known, i) && eligible(i)) {
                    pending_.push_back(i);
                }
            }
            oldest_first(pending_);
        });
    }

    /// Runs `change`; if it throws, the suggestions and dismissals are put back as they were.
    template <typename Change>
    void all_or_nothing(Change change) {
        State saved = state();
        try {
            change();
        } catch (...) {
            pending_ = std::move(saved.pending);
            dismissed_ = std::move(saved.dismissed);
            throw;
        }
    }

    /// Moves the first suggestion matching `match` to the dismissals. False if none.
    template <typename Match>
    bool dismiss_if(Match match) {
        const auto it = std::ranges::find_if(pending_, match);
        if (it == pending_.end()) {
            return false;
        }
        dismissed_.push_back(*it);
        pending_.erase(it);
        oldest_first(dismissed_);
        return true;
    }

    /// Withdraws the suggestions matching `match`, without remembering them as dismissed.
    template <typename Match>
    void withdraw_if(Match match) {
        std::erase_if(pending_, match);
    }

    /// Drops the dismissals matching `match`. False if none.
    template <typename Match>
    bool reconsider_if(Match match) {
        return std::erase_if(dismissed_, match) > 0;
    }

private:
    friend Derived;

    /// Throws std::invalid_argument when `period` is 0.
    Review(EventQueue& queue, core::Instant idle, core::Instant period) : queue_{&queue}, idle_{idle}, period_{period} {
        if (period == 0) {
            throw std::invalid_argument("review period must be positive");
        }
    }

    static void oldest_first(std::vector<Idle>& v) {
        std::ranges::sort(v, {}, [](const Idle& i) { return order_key(i); });
    }

    static void dedupe(std::vector<Idle>& v) {
        std::vector<Idle> kept;
        kept.reserve(v.size());
        for (const Idle& i : v) {
            if (!std::ranges::contains(kept, i)) {
                kept.push_back(i);
            }
        }
        v = std::move(kept);
    }

    void tick(std::uint64_t generation) {
        if (generation != generation_) {
            return;  // queued before a stop
        }
        scheduled_ = false;
        if (!running_) {
            return;
        }
        static_cast<Derived*>(this)->sweep(queue_->now());
        start();
    }

    EventQueue* queue_;
    core::Instant idle_;
    core::Instant period_;
    bool running_{false};
    bool scheduled_{false};
    std::uint64_t generation_{0};  ///< Bumped by stop, so ticks queued before it do nothing.
    std::shared_ptr<Review*> self_ = std::make_shared<Review*>(this);
    std::vector<Idle> pending_;
    std::vector<Idle> dismissed_;
};

}  // namespace aios::sim
