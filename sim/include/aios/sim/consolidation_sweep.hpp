#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>

#include "aios/core/capability.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/consolidation.hpp"
#include "aios/services/context.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/event_queue.hpp"

namespace aios::sim {

/// Runs memory consolidation (roadmap M2.24, M2.30) on the virtual clock: every `period`, for
/// each enrolled memory space in ascending order, it assembles the space's episodes through context.assemble, asks the
/// ConsolidationJudge for a preference, and records it through a Governor-authorised memory.record. A preference that
/// the space already holds for exactly the same evidence is not recorded again.
///
/// The sweep holds no authority of its own: it acts on each space only with the capabilities
/// enrolled for that space (delegated by its owner), and every record still
/// passes the Governor and memory.record's citation check (M2.19a). It must outlive the
/// queue's pending events.
class ConsolidationSweep {
public:
    struct Config {
        core::ObjectId space;                ///< The first enrolled space.
        core::CapSet caps;                   ///< Read and Create on `space`, delegated by its owner.
        services::ConsolidationJudge judge;  ///< `new_id` is the first id to use; later ones count up.
        core::Instant period{1};
    };

    ConsolidationSweep(EventQueue& queue, services::MemoryService& memory, services::ContextService& context,
                       core::Governor& governor, Config config)
        : queue_{&queue}, memory_{&memory}, context_{&context}, governor_{&governor}, config_{std::move(config)} {
        spaces_.emplace(config_.space, config_.caps);
    }
    ConsolidationSweep(const ConsolidationSweep&) = delete;
    ConsolidationSweep& operator=(const ConsolidationSweep&) = delete;
    ConsolidationSweep(ConsolidationSweep&&) = delete;
    ConsolidationSweep& operator=(ConsolidationSweep&&) = delete;
    ~ConsolidationSweep() = default;

    /// Schedules the next sweep one period from now. Sweeps then re-arm themselves.
    void arm();

    /// Adds `space`, swept with `caps` (Read and Create on it, delegated by its owner). False if
    /// already enrolled. A space whose capabilities do not suffice is skipped; others still run.
    bool enroll(core::ObjectId space, const core::CapSet& caps);
    /// Stops sweeping `space` (its owner withdrew). False if it was not enrolled.
    bool withdraw(core::ObjectId space) { return spaces_.erase(space) == 1; }
    [[nodiscard]] std::size_t enrolled() const noexcept { return spaces_.size(); }

    /// Preferences recorded so far.
    [[nodiscard]] std::size_t recorded() const noexcept { return recorded_; }
    /// Sweeps run so far.
    [[nodiscard]] std::size_t sweeps() const noexcept { return sweeps_; }

private:
    void sweep();
    void sweep_space(core::ObjectId space, const core::CapSet& caps);
    /// True when `space` already holds `preference` (same subject, predicate, value and evidence).
    [[nodiscard]] bool already_held(core::ObjectId space, const core::CapSet& caps,
                                    const core::Claim& preference) const;

    EventQueue* queue_;
    services::MemoryService* memory_;
    services::ContextService* context_;
    core::Governor* governor_;
    Config config_;
    std::map<core::ObjectId, core::CapSet> spaces_;
    std::uint64_t next_step_{1};
    std::size_t recorded_{0};
    std::size_t sweeps_{0};
};

}  // namespace aios::sim
