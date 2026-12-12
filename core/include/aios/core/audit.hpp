#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "aios/core/claim.hpp"
#include "aios/core/id.hpp"
#include "aios/core/label.hpp"
#include "aios/core/reversibility.hpp"
#include "aios/core/service_contract.hpp"
#include "aios/core/sha256.hpp"

namespace aios::core {

enum class Verdict : std::uint8_t { Allowed, Denied, Approved, Committed, Aborted };

/// Why a request was denied. Kept here so audit records carry the reason as data.
enum class DenialReason : std::uint8_t {
    None,
    UnknownContract,
    ContractMismatch,
    Privileged,
    MissingCapability,
    OverBudget,
    NeedsApproval,
    AuditUnavailable,
    MalformedPlan,  ///< A Plan that is not a DAG of distinct Steps.
    MixedHolders,   ///< Delegated capabilities held by different domains (one actor per request).
};

/// One fixed-schema audit record (design doc, "Audit record format").
///
/// Hashes, not content: arguments and effects are stored by digest, so forgetting content
/// never breaks the chain.
struct AuditRecord {
    std::uint64_t seq{0};  ///< Strictly increasing from 1, no gaps. Set by AuditLog.
    Instant at{0};         ///< Simulator clock; wall clock on hardware. Set by AuditLog.
    Digest prev{};         ///< `self` of record seq-1. Set by AuditLog.
    PrincipalId actor;     ///< Who asked (user, agent domain, service).
    GoalId goal;           ///< Zero for direct user actions.
    StepId step;
    ContractId contract;  ///< Empty when the request named no contract.
    SemVer contract_version;
    Digest args{};  ///< Hash of the arguments, never the arguments.
    Label args_label;
    std::optional<JudgeId> proposed_by;  ///< Empty if a user, not a Judgment, proposed it.
    Verdict verdict{Verdict::Denied};
    DenialReason reason{DenialReason::None};
    std::optional<PrincipalId> approved_by;
    Reversibility effective{Reversibility::Irreversible};
    Digest effects{};  ///< Hash of the EffectSet.
    Digest self{};     ///< Hash over every field above. Set by AuditLog.
};

/// Hash over every field of `r` except `self`, in a fixed little-endian encoding.
[[nodiscard]] Digest record_digest(const AuditRecord& r);

/// Durable storage behind the log (a disk on hardware, a vector in tests).
class AuditSink {
public:
    AuditSink() = default;
    AuditSink(const AuditSink&) = delete;
    AuditSink& operator=(const AuditSink&) = delete;
    AuditSink(AuditSink&&) = delete;
    AuditSink& operator=(AuditSink&&) = delete;
    virtual ~AuditSink() = default;

    /// Makes `records` durable all-or-nothing. Returns false when none of them could be
    /// written (e.g. disk full); a sink must never keep part of a batch.
    [[nodiscard]] virtual bool write(std::span<const AuditRecord> records) noexcept = 0;
};

enum class AuditError : std::uint8_t {
    Exhausted,
    Busy,  ///< An append from inside another batch (a record maker or a sink); rejected, log unchanged.
};

/// Append-only, SHA-256 hash-chained log of AuditRecords.
///
/// Audit integrity ranks above user control (decided 2026-12-12): there is deliberately no
/// way to disable, clear, truncate or rewrite the log, for any principal.
///
/// Exhaustion fails closed: once a write to the sink fails, the log is exhausted and refuses
/// every later append; the Governor then denies everything except reads.
/// TODO(roadmap M1.7): user-signed recovery from exhaustion; sign the head with the system key.
class AuditLog {
public:
    using Clock = std::function<Instant()>;

    AuditLog() = default;
    explicit AuditLog(AuditSink& sink) : sink_(&sink) {}
    // One log, one chain: copying or moving would let a reset log replace an exhausted one, or
    // two chains write duplicate sequence numbers to the same sink.
    AuditLog(const AuditLog&) = delete;
    AuditLog& operator=(const AuditLog&) = delete;
    AuditLog(AuditLog&&) = delete;
    AuditLog& operator=(AuditLog&&) = delete;
    ~AuditLog() = default;

    /// Seals `draft` (seq, at, prev, self) and appends it. Fails once the sink has failed.
    std::expected<AuditId, AuditError> append(AuditRecord draft);

    /// Seals and appends `drafts` as one atomic batch: all become durable or none do.
    /// Returns the id of the last record.
    std::expected<AuditId, AuditError> append_batch(std::vector<AuditRecord> drafts);

    /// Seals and appends `n` records, the i-th made by `make(i)`, as one atomic batch. Records
    /// are built in place, so with room reserved this touches no heap.
    template <class Make>
    std::expected<AuditId, AuditError> append_each(std::size_t n, const Make& make) {
        if (busy_) {
            return std::unexpected(AuditError::Busy);
        }
        if (exhausted_ || n == 0) {
            return std::unexpected(AuditError::Exhausted);
        }
        // No append may interleave with this batch, from `make` or from the sink, so the batch
        // reaches the sink once, whole, and a rollback removes only its own records.
        const BusyScope scope{busy_};
        const std::size_t first = entries_.size();
        try {
            for (std::size_t i = 0; i < n; ++i) {
                seal(make(i));
            }
        } catch (...) {
            entries_.resize(first);
            exhausted_ = true;
            return std::unexpected(AuditError::Exhausted);
        }
        return commit(first);
    }

    /// Preallocates room for `records` in total, so appends up to that many never allocate.
    /// Reserving only adds room; nothing already logged changes.
    /// TODO(roadmap M1.5d): a bounded in-memory window over a sink that keeps the whole chain.
    void reserve(std::size_t records) { entries_.reserve(records); }

    void set_clock(Clock clock) { clock_ = std::move(clock); }

    [[nodiscard]] bool exhausted() const noexcept { return exhausted_; }
    [[nodiscard]] const std::vector<AuditRecord>& entries() const noexcept { return entries_; }
    /// `self` of the newest record; all zeros for an empty log.
    [[nodiscard]] Digest head() const noexcept { return entries_.empty() ? Digest{} : entries_.back().self; }

    [[nodiscard]] bool verify() const { return verify(entries_); }
    /// Verify any sequence of records, e.g. a copy read back from storage.
    [[nodiscard]] static bool verify(std::span<const AuditRecord> records);

private:
    class BusyScope {
    public:
        explicit BusyScope(bool& flag) noexcept : flag_(&flag) { *flag_ = true; }
        BusyScope(const BusyScope&) = delete;
        BusyScope& operator=(const BusyScope&) = delete;
        BusyScope(BusyScope&&) = delete;
        BusyScope& operator=(BusyScope&&) = delete;
        ~BusyScope() { *flag_ = false; }

    private:
        bool* flag_;
    };

    /// Fills in seq, at, prev and self, and appends `draft` to the in-memory chain.
    void seal(AuditRecord draft);
    /// Writes entries from `first` on to the sink; on failure drops them and fails closed.
    std::expected<AuditId, AuditError> commit(std::size_t first);

    AuditSink* sink_{nullptr};
    Clock clock_;
    std::vector<AuditRecord> entries_;
    bool exhausted_{false};
    bool busy_{false};
};

}  // namespace aios::core
