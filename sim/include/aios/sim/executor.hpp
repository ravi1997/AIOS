#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "aios/core/effect.hpp"
#include "aios/core/governor.hpp"
#include "aios/sim/object_store.hpp"

namespace aios::sim {

/// Effects that leave the machine (Send, Export). A fake mailbox / network for scenarios.
/// The executor takes one ContentStore hold on each sent effect's content, so what was sent stays
/// readable after its proposer lets go (M1.5c2b3b1).
struct Outbox {
    std::vector<core::Effect> sent;
};

enum class ExecError : std::uint8_t {
    EffectFailed,
    Revoked,               ///< A capability behind the authorisation was revoked before commit.
    MissingContent,        ///< An effect references content the store's ContentStore does not hold.
    InvalidAuthorization,  ///< Already consumed, or minted by a different Governor.
};

/// Runs an Authorized Step: local effects commit atomically, outbound effects go to the Outbox
/// only after the local transaction commits. Accepts only Authorized<StepSpec>; a Proposal
/// does not convert.
class Executor {
public:
    /// `governor` rechecks authority at commit time, so revocation reaches queued Steps.
    Executor(ObjectStore& store, Outbox& outbox, core::Governor& governor)
        : store_(&store), outbox_(&outbox), governor_(&governor) {}

    std::expected<void, ExecError> run(const core::Authorized<core::StepSpec>& step);

    [[nodiscard]] std::uint64_t effects_committed() const noexcept { return committed_; }

private:
    ObjectStore* store_;
    Outbox* outbox_;
    core::Governor* governor_;
    std::uint64_t committed_{0};
};

}  // namespace aios::sim
