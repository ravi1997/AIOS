#pragma once

#include <cstddef>
#include <utility>

#include "aios/core/capability.hpp"
#include "aios/core/governor.hpp"
#include "aios/services/consolidation.hpp"
#include "aios/services/context.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/event_queue.hpp"

namespace aios::sim {

/// Runs memory consolidation (roadmap M2.24) on the virtual clock: every `period`, it assembles
/// the space's episodes through context.assemble, asks the ConsolidationJudge for a preference,
/// and records it through a Governor-authorised memory.record. A preference that the space
/// already holds for exactly the same evidence is not recorded again.
///
/// The sweep holds no authority of its own: it acts only with `caps`, and every record still
/// passes the Governor and memory.record's citation check (M2.19a). It must outlive the
/// queue's pending events.
class ConsolidationSweep {
public:
    struct Config {
        core::ObjectId space;
        core::CapSet caps;                   ///< Read and Create on `space`, delegated by its owner.
        services::ConsolidationJudge judge;  ///< `new_id` is the first id to use; later ones count up.
        core::Instant period{1};
    };

    ConsolidationSweep(EventQueue& queue, services::MemoryService& memory, services::ContextService& context,
                       core::Governor& governor, Config config)
        : queue_{&queue}, memory_{&memory}, context_{&context}, governor_{&governor}, config_{std::move(config)} {}
    ConsolidationSweep(const ConsolidationSweep&) = delete;
    ConsolidationSweep& operator=(const ConsolidationSweep&) = delete;
    ConsolidationSweep(ConsolidationSweep&&) = delete;
    ConsolidationSweep& operator=(ConsolidationSweep&&) = delete;
    ~ConsolidationSweep() = default;

    /// Schedules the next sweep one period from now. Sweeps then re-arm themselves.
    void arm();

    /// Preferences recorded so far.
    [[nodiscard]] std::size_t recorded() const noexcept { return recorded_; }
    /// Sweeps run so far.
    [[nodiscard]] std::size_t sweeps() const noexcept { return sweeps_; }

private:
    void sweep();
    /// True when the space already holds `preference` (same subject, predicate, value and evidence).
    [[nodiscard]] bool already_held(const core::Claim& preference) const;

    EventQueue* queue_;
    services::MemoryService* memory_;
    services::ContextService* context_;
    core::Governor* governor_;
    Config config_;
    std::size_t recorded_{0};
    std::size_t sweeps_{0};
};

}  // namespace aios::sim
