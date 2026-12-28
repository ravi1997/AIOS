#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "aios/core/claim.hpp"
#include "aios/core/id.hpp"
#include "aios/core/label.hpp"
#include "aios/core/reversibility.hpp"
#include "aios/core/service_contract.hpp"
#include "aios/core/sha256.hpp"

namespace aios::core {

/// `Prechecked` records a whole-Plan preflight that passed (Governor::check, M1.9). It grants
/// nothing: the Plan and each of its Steps must still be authorised before anything runs.
enum class Verdict : std::uint8_t { Allowed, Denied, Approved, Committed, Aborted, Prechecked };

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
    MalformedPlan,         ///< A Plan that is not a DAG of distinct Steps.
    MixedHolders,          ///< Delegated capabilities held by different domains (one actor per request).
    InvalidAuthorization,  ///< The authorisation was already consumed or came from another Governor.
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

    /// Copies records seq `first_seq`, `first_seq + 1`, ... into `out` and returns how many it
    /// copied (fewer at the end of the chain). A sink that cannot read back returns 0, so a
    /// windowed log over it cannot verify the records it no longer holds in memory.
    [[nodiscard]] virtual std::size_t read(std::uint64_t first_seq, std::span<AuditRecord> out) const noexcept {
        (void)first_seq;
        (void)out;
        return 0;
    }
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
    /// A log that keeps only a bounded window of recent records in memory: at least the newest
    /// `window` (unless one batch is larger) and never more than `2 * window` outside such a
    /// batch. Every record still reaches `sink`, which holds the whole chain; room for the window
    /// is preallocated, so appends never allocate. Dropping records from memory is not a way to
    /// truncate the log: seq, head() and verify() still cover the whole chain.
    AuditLog(AuditSink& sink, std::size_t window) : sink_(&sink), window_(window) {
        if (window == 0) {
            throw std::invalid_argument("AuditLog window must hold at least one record");
        }
        entries_.reserve(2 * window);
    }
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
        make_room(n);
        const std::size_t first = entries_.size();
        try {
            for (std::size_t i = 0; i < n; ++i) {
                seal(make(i));
            }
        } catch (...) {
            rollback(first);
            exhausted_ = true;
            return std::unexpected(AuditError::Exhausted);
        }
        return commit(first);
    }

    /// Preallocates room for `records` in total, so appends up to that many never allocate.
    /// Reserving only adds room; nothing already logged changes.
    void reserve(std::size_t records) { entries_.reserve(records); }

    void set_clock(Clock clock) { clock_ = std::move(clock); }

    [[nodiscard]] bool exhausted() const noexcept { return exhausted_; }
    /// The records held in memory, oldest first: all of them, or a windowed log's recent window
    /// (index i is not seq i + 1 there; use each record's seq).
    [[nodiscard]] const std::vector<AuditRecord>& entries() const noexcept { return entries_; }
    /// How many records the whole chain holds; also the seq of the newest.
    [[nodiscard]] std::uint64_t count() const noexcept { return count_; }
    /// `self` of the newest record; all zeros for an empty log.
    [[nodiscard]] Digest head() const noexcept { return head_; }

    /// Verifies the whole chain up to head(): in memory when nothing has left it, otherwise read
    /// back from the sink. Fails when the sink cannot read back or its chain does not end at head().
    [[nodiscard]] bool verify() const;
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

    /// In a windowed log, drops the oldest durable records so `n` more fit in the preallocated room.
    void make_room(std::size_t n);
    /// Removes the records from `first` on, which never became durable, and restores the head.
    void rollback(std::size_t first) noexcept;
    /// Fills in seq, at, prev and self, and appends `draft` to the in-memory chain.
    void seal(AuditRecord draft);
    /// Writes entries from `first` on to the sink; on failure drops them and fails closed.
    std::expected<AuditId, AuditError> commit(std::size_t first);

    AuditSink* sink_{nullptr};
    Clock clock_;
    std::size_t window_{0};  ///< 0: keep every record in memory.
    std::vector<AuditRecord> entries_;
    std::uint64_t count_{0};
    Digest head_{};
    bool exhausted_{false};
    bool busy_{false};
};

}  // namespace aios::core
