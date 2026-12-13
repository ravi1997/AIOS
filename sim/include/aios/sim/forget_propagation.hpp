#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <vector>

#include "aios/core/capability.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/event_queue.hpp"

namespace aios::sim {

/// Carries forgetting from Memory into Knowledge (roadmap M2.48). Every `period` it looks for
/// Memory records that are gone (forgotten, expired or in a closed space) and still have believed
/// Claims promoted from them (knowledge.promoted_from, M2.47), and proposes retracting each one.
/// It also proposes retracting the believed Claims that cite such a promotion, directly or
/// transitively (M2.54), leaves first: each Claim is proposed after every Claim that cites it, so
/// approving in the order of `pending()` never meets Knowledge's DependentsLive refusal. Citing
/// Claims in scopes it cannot read are not seen; those, or a declined dependent, keep the
/// retraction of what they cite refused (it stays pending).
///
/// It only proposes: a retraction runs when the user approves its Step through `approve`. The
/// retraction effect is marked Compensable (others may have read the Claim), so the Governor
/// requires that approval and audits who gave it. The sweep acts with the capabilities in its
/// config (Read and Write on the watched scopes, delegated by their owner); Claims in scopes
/// they cannot read are never seen. It must outlive the queue's pending events.
class ForgetPropagation {
public:
    struct Config {
        core::CapSet caps;                  ///< Read and Write on the Knowledge scopes to watch.
        core::ClaimId first_retraction_id;  ///< Retractions use this id and count up.
        core::Instant period{1};
    };

    /// One retraction waiting for the user.
    struct Pending {
        core::ClaimId source;  ///< The Memory record that is gone.
        core::ClaimId target;  ///< The Claim promoted from it, or one derived from that promotion.
        core::ObjectId scope;  ///< Where `target` lives.
        core::StepId step;     ///< The Step a UserApproval must name.
    };

    enum class RetractionError : std::uint8_t {
        NotPending,  ///< No pending retraction of that Claim.
        Denied,      ///< The Governor refused the Step (e.g. the approval names another Step).
        Refused,     ///< Knowledge refused it (e.g. Claims still cite it); it stays pending.
    };

    /// What became of a proposal (M2.60).
    enum class Outcome : std::uint8_t {
        Approved,      ///< The user approved it and Knowledge retracted the Claim.
        Refused,       ///< Approved, but Knowledge refused it; it stayed pending.
        Declined,      ///< The user kept the Claim.
        Withdrawn,     ///< The Claim stopped being believed some other way; the proposal was dropped.
        Reconsidered,  ///< The user took back a decline; the next sweep may propose it again (M2.62).
    };

    /// One entry of `history`.
    struct HistoryEntry {
        core::ClaimId source;
        core::ClaimId target;
        Outcome outcome;
        core::Instant at;  ///< Queue time when it happened.
    };

    ForgetPropagation(EventQueue& queue, const services::MemoryService& memory, services::KnowledgeService& knowledge,
                      core::Governor& governor, Config config)
        : queue_{&queue},
          memory_{&memory},
          knowledge_{&knowledge},
          governor_{&governor},
          config_{config},
          next_retraction_{config_.first_retraction_id} {}
    ForgetPropagation(const ForgetPropagation&) = delete;
    ForgetPropagation& operator=(const ForgetPropagation&) = delete;
    ForgetPropagation(ForgetPropagation&&) = delete;
    ForgetPropagation& operator=(ForgetPropagation&&) = delete;
    ~ForgetPropagation() = default;

    /// Schedules the next sweep one period from now. Sweeps then re-arm themselves.
    void arm();

    /// Retractions waiting for the user, in the order they were proposed.
    [[nodiscard]] const std::vector<Pending>& pending() const noexcept { return pending_; }

    /// Runs the pending retraction of `target` with the user's approval of its Step.
    std::expected<void, RetractionError> approve(core::ClaimId target, core::UserApproval approval);
    /// The Step a UserApproval must name to retract, with `approve_all`, every pending proposal of
    /// the forgotten record `source` at once (M2.56); nothing if none is pending. A Step holds at
    /// most `core::EffectSet::kCapacity` retractions, so a larger cascade takes several approvals.
    /// Each approval covers one Step only: after one is used, the rest get a new Step.
    [[nodiscard]] std::optional<core::StepId> cascade_step(core::ClaimId source) const;

    /// Retracts the pending proposals of `source`, in the order of `pending()` (leaves first), up
    /// to one Step's capacity, with one user approval of `cascade_step(source)` and one audited
    /// Governor decision. If Knowledge refuses one, the earlier ones stay retracted and it and the
    /// rest stay pending (Refused).
    std::expected<void, RetractionError> approve_all(core::ClaimId source, core::UserApproval approval);

    /// The user keeps `target`: it is dropped and never proposed again. False if not pending.
    bool decline(core::ClaimId target);

    /// Every outcome so far, oldest first, so the user can review what forgetting removed or kept.
    /// Append-only.
    [[nodiscard]] const std::vector<HistoryEntry>& history() const noexcept { return history_; }

    /// The Claims the user chose to keep, ascending (M2.62).
    [[nodiscard]] std::vector<core::ClaimId> declined() const;
    /// Takes back a decline: the next sweep proposes `target` again if it is still believed and
    /// its source still gone. False if `target` was not declined.
    bool reconsider(core::ClaimId target);

    [[nodiscard]] std::size_t retracted() const noexcept { return retracted_; }
    [[nodiscard]] std::size_t sweeps() const noexcept { return sweeps_; }

private:
    void sweep();
    void propose_leaves_first(core::ClaimId source, core::ClaimId root);
    /// Gives every source with pending proposals a cascade Step, and drops the others'.
    void refresh_cascades();
    void note(const Pending& p, Outcome outcome) {
        history_.push_back(HistoryEntry{p.source, p.target, outcome, queue_->now()});
    }

    EventQueue* queue_;
    const services::MemoryService* memory_;
    services::KnowledgeService* knowledge_;
    core::Governor* governor_;
    Config config_;
    core::ClaimId next_retraction_;
    std::uint64_t next_step_{1};
    std::vector<Pending> pending_;
    std::map<core::ClaimId, core::ClaimId> declined_;  ///< Declined target -> its source.
    std::map<core::ClaimId, core::StepId> cascades_;
    std::vector<HistoryEntry> history_;  ///< Source -> its cascade Step.
    std::size_t retracted_{0};
    std::size_t sweeps_{0};
};

}  // namespace aios::sim
