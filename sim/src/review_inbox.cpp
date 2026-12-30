#include "aios/sim/review_inbox.hpp"

#include <algorithm>
#include <tuple>
#include <utility>

namespace aios::sim {

std::vector<ReviewInbox::Item> ReviewInbox::collect(bool pending) const {
    std::vector<Item> out;
    if (shares_ != nullptr) {
        for (const auto& i : pending ? shares_->pending() : shares_->dismissed()) {
            out.push_back(Item{Item::Kind::Share, i.space, i.with, std::nullopt, i.since, i.grants});
        }
    }
    if (scopes_ != nullptr) {
        for (const auto& i : pending ? scopes_->pending() : scopes_->dismissed()) {
            out.push_back(Item{Item::Kind::Scope, i.scope, std::nullopt, std::nullopt, i.since});
        }
    }
    if (retention_ != nullptr) {
        for (const auto& i : pending ? retention_->pending() : retention_->dismissed()) {
            out.push_back(Item{Item::Kind::Retention, i.space, std::nullopt, i.record, i.since});
        }
    }
    std::ranges::sort(out, [](const Item& a, const Item& b) {
        return std::tuple{a.since, a.kind, a.target, a.with, a.record} <
               std::tuple{b.since, b.kind, b.target, b.with, b.record};
    });
    return out;
}

std::vector<ReviewInbox::Item> ReviewInbox::items() const {
    return collect(true);
}

std::vector<ReviewInbox::Item> ReviewInbox::dismissed() const {
    return collect(false);
}

bool ReviewInbox::dismiss(const Item& item) {
    // Only the suggestion standing now, all of it: one that lapsed and came back with a new
    // `since` is a different suggestion (review of #666).
    if (!std::ranges::contains(items(), item)) {
        return false;
    }
    switch (item.kind) {
        case Item::Kind::Share: return shares_ != nullptr && item.with && shares_->dismiss(item.target, *item.with);
        case Item::Kind::Scope: return scopes_ != nullptr && scopes_->dismiss(item.target);
        case Item::Kind::Retention: return retention_ != nullptr && item.record && retention_->dismiss(*item.record);
    }
    return false;
}

bool ReviewInbox::snooze(const Item& item, core::Instant until) {
    if (!std::ranges::contains(items(), item)) {
        return false;
    }
    // Dismissed through the review's own dismiss, staged so a failure changes nothing (review of #678).
    switch (item.kind) {
        case Item::Kind::Share:
            return shares_ != nullptr && item.with &&
                   shares_->snooze_pending(ShareReviewSweep::Idle{item.target, *item.with, item.since, item.grants},
                                           until, [&] { return shares_->dismiss(item.target, *item.with); });
        case Item::Kind::Scope:
            return scopes_ != nullptr && scopes_->snooze_pending(ScopeReview::Idle{item.target, item.since}, until,
                                                                 [&] { return scopes_->dismiss(item.target); });
        case Item::Kind::Retention:
            return retention_ != nullptr && item.record &&
                   retention_->snooze_pending(RetentionReview::Idle{item.target, *item.record, item.since}, until,
                                              [&] { return retention_->dismiss(*item.record); });
    }
    return false;
}

std::optional<core::Instant> ReviewInbox::snoozed_until(const Item& item) const {
    switch (item.kind) {
        case Item::Kind::Share:
            if (shares_ != nullptr && item.with) {
                return shares_->snoozed_until(ShareReviewSweep::Idle{item.target, *item.with, item.since, item.grants});
            }
            break;
        case Item::Kind::Scope:
            if (scopes_ != nullptr) {
                return scopes_->snoozed_until(ScopeReview::Idle{item.target, item.since});
            }
            break;
        case Item::Kind::Retention:
            if (retention_ != nullptr && item.record) {
                return retention_->snoozed_until(RetentionReview::Idle{item.target, *item.record, item.since});
            }
            break;
    }
    return std::nullopt;
}

bool ReviewInbox::reconsider(const Item& item) {
    if (!std::ranges::contains(dismissed(), item)) {
        return false;
    }
    switch (item.kind) {
        case Item::Kind::Share: return shares_ != nullptr && item.with && shares_->reconsider(item.target, *item.with);
        case Item::Kind::Scope: return scopes_ != nullptr && scopes_->reconsider(item.target);
        case Item::Kind::Retention: return retention_ != nullptr && item.record && retention_->reconsider(*item.record);
    }
    return false;
}

std::expected<core::Plan, ReviewInbox::ProposeError> ReviewInbox::propose(const Item& item, core::GoalId goal,
                                                                          core::StepId first, core::Instant now) {
    using Code = ProposeError::Code;
    // What stands now, not at the last sweep (review of #673).
    switch (item.kind) {
        case Item::Kind::Share:
            if (shares_ != nullptr) {
                shares_->sweep(now);
            }
            break;
        case Item::Kind::Scope:
            if (scopes_ != nullptr) {
                scopes_->sweep(now);
            }
            break;
        case Item::Kind::Retention:
            if (retention_ != nullptr) {
                retention_->sweep(now);
            }
            break;
    }
    // Like dismiss: only exactly the suggestion standing now, so a stale listing acts on nothing.
    if (!std::ranges::contains(items(), item)) {
        return std::unexpected(ProposeError{Code::NotPending});
    }
    const auto memory_error = [](const services::MemoryError& e) {
        return std::unexpected(ProposeError{Code::Memory, e});
    };
    switch (item.kind) {
        case Item::Kind::Share: {
            if (shares_ == nullptr || !item.with) {
                break;
            }
            auto plan = shares_->memory().unshare_all_plan(shares_->caps(), item.target, *item.with, goal, first);
            if (!plan) {
                return memory_error(plan.error());
            }
            return std::move(plan->plan);
        }
        case Item::Kind::Scope: {
            if (scopes_ == nullptr) {
                break;
            }
            auto plan = scopes_->knowledge().close_tree_plan(scopes_->caps(), item.target, goal, first);
            if (!plan) {
                return std::unexpected(ProposeError{Code::Knowledge, std::nullopt, plan.error()});
            }
            return std::move(plan->plan);
        }
        case Item::Kind::Retention: {
            if (retention_ == nullptr || !item.record) {
                break;
            }
            // The Effect memory.forget checks; its Irreversible floor makes the Governor ask the user.
            core::StepSpec step{first, core::StepName{"memory.forget"}, {}, core::Budget{1, 0, 0}};
            step.effects.push_back(
                core::Effect{core::Operation::Delete, item.target,
                             core::ContentRef::of(services::MemoryService::payload_for(*item.record)),
                             core::Reversibility::Irreversible, core::kTrusted, "memory.forget"});
            return core::Plan{goal, {step}, {}};
        }
    }
    return std::unexpected(ProposeError{Code::NotPending});
}

std::expected<core::Plan, ReviewInbox::ProposeError> ReviewInbox::propose(const Item& item, core::GoalId goal,
                                                                          core::StepId first, core::Instant now,
                                                                          const Precheck& precheck) {
    auto plan = propose(item, goal, first, now);
    if (!plan) {
        return plan;
    }
    if (precheck.governor == nullptr) {
        return std::unexpected(ProposeError{ProposeError::Code::Denied});
    }
    const core::Proposal<core::Plan> proposal{*plan, {}, {}, core::kTrusted, {}, {}};
    if (auto checked = precheck.governor->check(proposal, precheck.caps, precheck.available); !checked) {
        return std::unexpected(ProposeError{ProposeError::Code::Denied, std::nullopt, std::nullopt, checked.error()});
    }
    return plan;
}

}  // namespace aios::sim
