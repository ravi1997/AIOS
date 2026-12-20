#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "aios/core/content.hpp"
#include "aios/core/effect.hpp"
#include "aios/core/governor.hpp"
#include "aios/sim/object_store.hpp"

namespace aios::sim {

/// Effects that leave the machine (Send, Export). A fake mailbox / network for scenarios.
/// Every entry owns one hold on the content it sent, so the content remains readable after
/// the proposer lets go and is released when the entry is discarded (M1.5c2b3b1).
/// Like ContentHold, the Outbox must not outlive or survive moving its ContentStore.
class Outbox {
public:
    struct Entry {
        core::Effect effect;
        core::ContentHold hold;
    };

    Outbox() = default;
    Outbox(const Outbox&) = delete;
    Outbox& operator=(const Outbox&) = delete;
    Outbox(Outbox&&) noexcept = default;
    Outbox& operator=(Outbox&&) noexcept = default;
    ~Outbox() = default;

    [[nodiscard]] const std::vector<Entry>& sent() const noexcept { return sent_; }
    void clear() noexcept { sent_.clear(); }

private:
    friend class Executor;
    std::vector<Entry> sent_;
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
