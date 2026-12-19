#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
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

/// Data captured for one committed local effect. It describes an inverse but grants no authority;
/// a later slice must put the inverse through the Governor as a new Proposal.
struct UndoEntry {
    core::Effect effect;
    std::optional<core::ContentRef> before;
    std::optional<core::ContentRef> after;
    std::optional<core::ContractId> inverse;

    friend bool operator==(const UndoEntry&, const UndoEntry&) = default;
};

/// Move-only, bounded receipt for the most recent requested local transaction. It explicitly owns
/// holds on old content and releases them when moved away or destroyed.
class UndoReceipt {
public:
    UndoReceipt(const UndoReceipt&) = delete;
    UndoReceipt& operator=(const UndoReceipt&) = delete;
    UndoReceipt(UndoReceipt&&) noexcept = default;
    UndoReceipt& operator=(UndoReceipt&&) noexcept = default;

    [[nodiscard]] std::uint64_t transaction() const noexcept { return transaction_; }
    [[nodiscard]] core::AuditId authorization() const noexcept { return authorization_; }
    [[nodiscard]] std::span<const UndoEntry> entries() const noexcept { return {entries_.data(), size_}; }

private:
    friend class Executor;
    UndoReceipt() = default;
    std::uint64_t transaction_{0};
    core::AuditId authorization_;
    std::array<UndoEntry, core::EffectSet::kCapacity> entries_{};
    std::array<core::ContentHold, core::EffectSet::kCapacity> holds_{};
    std::size_t size_{0};
};

enum class ExecError : std::uint8_t {
    EffectFailed,
    Revoked,               ///< A capability behind the authorisation was revoked before commit.
    MissingContent,        ///< An effect references content the store's ContentStore does not hold.
    InvalidAuthorization,  ///< Already consumed, or minted by a different Governor.
    NoLocalEffects,        ///< A receipt was requested for a Step with no local state change.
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

    /// Runs a local transaction and transfers its receipt to the caller. Ordinary run() does not
    /// retain old content; receipt ownership must be requested explicitly.
    [[nodiscard]] std::expected<UndoReceipt, ExecError> run_with_receipt(const core::Authorized<core::StepSpec>& step);

    [[nodiscard]] std::uint64_t effects_committed() const noexcept { return committed_; }

private:
    [[nodiscard]] std::optional<UndoReceipt> make_receipt(const core::Authorized<core::StepSpec>& step) const;
    std::expected<void, ExecError> run_impl(const core::Authorized<core::StepSpec>& step, bool receipt_requested);

    ObjectStore* store_;
    Outbox* outbox_;
    core::Governor* governor_;
    std::uint64_t committed_{0};
    std::uint64_t next_transaction_{1};
    std::optional<UndoReceipt> last_receipt_;
};

}  // namespace aios::sim