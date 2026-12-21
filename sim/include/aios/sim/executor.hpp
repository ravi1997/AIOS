#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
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
/// ContentHold keeps its backing state alive, so an entry is safe across ContentStore teardown.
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

/// Data captured for one committed local effect. It describes an inverse but grants no authority;
/// a later slice must put the inverse through the Governor as a new Proposal.
struct UndoEntry {
    core::Effect effect;
    std::optional<core::ContentRef> before;
    std::optional<core::ContentRef> after;
    std::optional<core::ContractId> inverse;

    friend bool operator==(const UndoEntry&, const UndoEntry&) = default;
};

/// Move-only, bounded receipt for one requested local transaction. Holds keep retained old content
/// alive independently of the originating ObjectStore; destroying a late receipt is always safe.
class UndoReceipt {
public:
    UndoReceipt(const UndoReceipt&) = delete;
    UndoReceipt& operator=(const UndoReceipt&) = delete;
    UndoReceipt(UndoReceipt&&) noexcept = default;
    UndoReceipt& operator=(UndoReceipt&&) noexcept = default;
    ~UndoReceipt() = default;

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
    [[nodiscard]] std::expected<UndoReceipt, ExecError> run_with_receipt(
        const core::Authorized<core::StepSpec>& step);

    [[nodiscard]] std::uint64_t effects_committed() const noexcept { return committed_; }

private:
    [[nodiscard]] std::optional<UndoReceipt> make_receipt(
        const core::Authorized<core::StepSpec>& step) const;
    [[nodiscard]] std::expected<std::optional<UndoReceipt>, ExecError> run_impl(
        const core::Authorized<core::StepSpec>& step, bool receipt_requested);

    ObjectStore* store_;
    Outbox* outbox_;
    core::Governor* governor_;
    std::uint64_t committed_{0};
    std::uint64_t next_transaction_{1};
};

}  // namespace aios::sim
