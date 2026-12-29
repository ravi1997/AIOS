#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "aios/core/audit.hpp"
#include "aios/core/cap_table.hpp"
#include "aios/core/capability.hpp"
#include "aios/core/claim.hpp"
#include "aios/core/content.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/plan.hpp"
#include "aios/core/service_contract.hpp"
#include "aios/services/authorization.hpp"
#include "aios/services/claim_log.hpp"
#include "aios/services/vector_index.hpp"

namespace aios::services {

using core::PrincipalId;

struct MemoryError {
    enum class Code : std::uint8_t {
        MissingCapability,  ///< No capability with the needed rights on the memory space.
        NotAuthorized,      ///< The Authorized Step names no matching effect for this call.
        UnknownSpace,
        UnknownRecord,
        DuplicateId,
        AuditUnavailable,  ///< The tombstone could not be written, so nothing was erased.
        UncitedInference,  ///< A model inference must cite the episodes it was drawn from.
        UnknownEvidence,   ///< A cited record is not a live record of this space's own owner.
        AlreadyApplied,    ///< This effect of this authorisation was already applied (M2.21).
        QuotaExceeded,     ///< Recording it would take the space past its byte quota (M2.37).
        SpaceClosed,       ///< The space was closed (M2.41) and takes no new records.
        UndeclaredKind,    ///< Kinds are declared (M2.50) and this record's kind is not one of them.
        KindViolation,     ///< The record breaks its kind's byte cap or predicate list (M2.50).
        PlanTooLarge,      ///< unshare_all_plan: more grants than kMaxPlanSteps full Steps hold (M2.70).
    };
    Code code{Code::NotAuthorized};
};

/// The rules of one record kind (M2.50).
struct MemoryKind {
    std::optional<std::uint64_t> max_bytes;  ///< Cap on each record's record_bytes; nullopt if none.
    std::vector<std::string> predicates;     ///< Allowed predicates; empty allows any.
};

/// One line of `MemoryService::list`: what is kept and until when, never the content.
struct RecordEntry {
    ClaimId id;
    std::string kind;
    Instant recorded_at{0};
    std::optional<Instant> expires_at;     ///< When retention erases it; nullopt if kept.
    std::vector<PrincipalId> shared_with;  ///< Ascending.
    std::uint64_t bytes{0};                ///< What it counts against the space's quota.
    /// When each grant in `shared_with` ends (same order); nullopt if it lasts until unshare.
    std::vector<std::optional<Instant>> shared_until;
};

/// One record another principal shares into a space (`MemoryService::shared_into`, M2.58).
struct SharedEntry {
    ClaimId id;
    PrincipalId owner;
    std::string kind;
    Instant recorded_at{0};
    std::optional<Instant> until;  ///< When the share ends; nullopt if it lasts until unshare.
    /// The Governor's decision for the memory.share that made it visible (M2.83). Its audit
    /// record's time is when the share was authorized, which can be before it was applied.
    /// Sharing again replaces it.
    std::optional<core::AuditId> granted = std::nullopt;
};

/// What a memory space holds against its quota (`MemoryService::usage`).
struct SpaceUsage {
    std::uint64_t bytes{0};
    std::optional<std::uint64_t> quota;  ///< nullopt: unbounded.
    std::size_t records{0};
};

/// Where a page of `MemoryService::recall_page` ended: the last record's time and id.
struct RecallCursor {
    Instant recorded_at{0};
    ClaimId id;

    constexpr bool operator==(const RecallCursor&) const = default;
};

/// One page of recall (M2.44); `next` is nullopt on the last page.
struct RecallPage {
    std::vector<Claim> claims;
    std::optional<RecallCursor> next;
};

/// One entry of `MemoryService::share_history` (M2.75): a grant on a record of the space given
/// or dropped.
struct ShareEvent {
    enum class Kind : std::uint8_t {
        Granted,   ///< memory.share (also through import); sharing again records a new grant.
        Unshared,  ///< memory.unshare of a grant that existed.
        Expired,   ///< `expire` dropped a timed grant.
        Erased,    ///< The record was erased (forgotten, past retention, or its space closed) (M2.76).
    };
    Kind kind{Kind::Granted};
    ClaimId record;
    PrincipalId with;
    std::optional<Instant> until;  ///< Granted: when it ends; nullopt if it lasts until unshare.
    /// Granted and Unshared: the Governor's decision that authorised it. Erased: the record's
    /// tombstone. That audit record's time is when it happened.
    std::optional<core::AuditId> audit;
    std::optional<Instant> at;  ///< Expired: the grant's end time, when it really stopped.
    /// Position in the space's history, from 1, never reused even after the window drops the
    /// event (M2.77).
    std::uint64_t seq{0};
};

/// Where a page of `MemoryService::share_history_page` ended: the last event's seq (M2.77).
struct ShareCursor {
    std::uint64_t seq{0};

    constexpr bool operator==(const ShareCursor&) const = default;
};

/// One page of share history (M2.77); `next` is nullopt on the last page.
struct ShareHistoryPage {
    std::vector<ShareEvent> events;
    std::optional<ShareCursor> next;
    bool more{false};  ///< Whether events remain after this page (M2.101), as on the other pages.
};

/// One grant of `MemoryService::shared_with` (M2.78): the record and when the grant ends.
struct GrantEntry {
    ClaimId record;
    std::optional<Instant> until;  ///< nullopt if it lasts until unshare.
    /// The latest `now` at which the grantee recalled it under this grant (M2.84); nullopt if never.
    std::optional<Instant> last_recall = std::nullopt;
    /// When the grant was made (M2.87): the time of the memory.share's audit record. Sharing
    /// again replaces it. nullopt if that record had already left the audit log's window.
    std::optional<Instant> granted_at = std::nullopt;
};

/// One line of `MemoryService::exposure` (M2.85): how much of a space one principal can see.
struct Exposure {
    PrincipalId with;
    std::size_t records{0};        ///< Records shared with them and visible now.
    std::optional<Instant> until;  ///< When the last of those grants ends; nullopt if one never does.
    /// The latest recall by them of any of those records (M2.84); nullopt if they never recalled one.
    std::optional<Instant> last_recall = std::nullopt;
    /// When the newest of those grants was made (M2.87, see GrantEntry::granted_at); nullopt if
    /// any of their times is unknown, since that one may be the newest.
    std::optional<Instant> granted_at = std::nullopt;
    /// The audit ids of the decisions behind those grants (M2.88a), ascending, each once. A
    /// re-grant changes them even when its decision is no newer than `granted_at`.
    std::vector<core::AuditId> grants{};  // NOLINT(readability-redundant-member-init): keeps shorter inits warning-free
};

/// One record of `MemoryService::recall_stats` (M2.89).
struct RecallStat {
    ClaimId record;
    /// The latest `now` at which the owner recalled it; nullopt if never.
    std::optional<Instant> last_recall;
    Instant recorded_at{0};  ///< When it was recorded (M2.92), to count unused time from.
    /// The records of the space that cite it as evidence (M2.97), ascending: forgetting it
    /// forgets them too, and so on transitively.
    std::vector<ClaimId> cited_by;
};

/// One page of `MemoryService::recall_stats_page` (M2.93).
struct RecallStatsPage {
    std::vector<RecallStat> stats;
    /// Where to resume: the last record id on this page; nullopt on the last page. With limit 0 it
    /// is the `after` the page was asked with, so nullopt then means "from the start": read `more`.
    std::optional<ClaimId> next;
    bool more{false};  ///< Whether records remain after this page.
};

/// One grant on an exported record (M2.63): who it is shared with, and until when.
struct ExportedGrant {
    PrincipalId with;
    std::optional<Instant> until;  ///< nullopt if it lasts until unshare.

    friend bool operator==(const ExportedGrant&, const ExportedGrant&) = default;
};

/// A proposed `memory.unshare` of every grant of a space to one principal (M2.70):
/// `records[i]` are the records whose grant `plan.steps[i]` drops, ascending, one effect each.
struct UnsharePlan {
    core::Plan plan;
    std::vector<std::vector<ClaimId>> records;
};

/// One record of `MemoryService::export_space`: the Claim with its provenance, its kind, when
/// retention would erase it, and the grants it holds (by grantee, ascending).
struct ExportedRecord {
    Claim claim;
    std::string kind;
    std::optional<Instant> expires_at;
    std::vector<ExportedGrant> shares;
};

/// The Memory service: episodes, preferences, conversations and agent histories.
///
/// Each principal has one memory space (an ObjectId). A record belongs to exactly the
/// principal whose space it was recorded into, and only capabilities on that space reach it.
/// Nothing is shared by default; `share` exposes one record to one principal until `unshare`
/// or, for a timed share, until its end time (M2.38).
///
/// Unlike Knowledge, Memory can erase: `forget` (user-approved, because its contract is
/// Irreversible) and retention expiry remove the content, and each erasure appends a tombstone
/// to the audit log with the content hash, the owner and the time, never the content. That keeps
/// both decisions of 12 Dec: the user controls what is remembered, and audit stays complete.
///
/// Erasure fails closed: if the tombstone cannot be written, the record stays.
///
/// The tombstone hash is salted per record, and the salt is erased with the content. Unsalted,
/// a short content ("likes tea") could be confirmed later by hashing guesses; salted, only someone
/// who kept the salt (the owner, through `salt_of`) can link the tombstone to a content. Salts
/// derive from a service secret and a counter, so a replay with the same secret is bit-exact.
/// TODO(roadmap M6): the secret comes from boot entropy (RDRAND or TPM), never from the image.
class MemoryService {
public:
    /// `audit` receives tombstones; `governor` rechecks each write's authority at execution
    /// time; `caps` decides which read capabilities are live; `secret` keys the tombstone salts.
    /// `secret` must be private: anyone who knows it can regenerate every salt. An all-zero secret
    /// is refused with std::invalid_argument.
    MemoryService(core::AuditLog& audit, core::Governor& governor, const core::CapTable& caps,
                  const core::Digest& secret);
    // Authoritative state: a copy restored over the original would bring back erased content or
    // revoked sharing without any authorization or audit.
    MemoryService(const MemoryService&) = delete;
    MemoryService& operator=(const MemoryService&) = delete;
    MemoryService(MemoryService&&) = delete;
    MemoryService& operator=(MemoryService&&) = delete;
    ~MemoryService() = default;

    /// Adds memory.record, memory.recall, memory.list, memory.forget, memory.share, memory.unshare
    /// and memory.export.
    static bool register_contracts(core::ContractRegistry& registry);

    [[nodiscard]] static std::string payload_for(ClaimId id);
    /// The end time is part of the payload, so an authorisation for a timed share cannot be used
    /// for a longer or open-ended one. memory.unshare uses the open-ended form.
    [[nodiscard]] static std::string share_payload(ClaimId id, PrincipalId with,
                                                   std::optional<Instant> until = std::nullopt);
    /// The payload of a memory.export effect: names the one space it exports.
    [[nodiscard]] static std::string export_payload(ObjectId space);
    /// SHA-256 over the salt and a fixed encoding of the record's content (what the tombstone keeps).
    [[nodiscard]] static core::Digest content_hash(const Claim& claim, const core::Digest& salt);
    /// The `effects` digest of a tombstone: which record was erased and whose it was. Both are
    /// low-entropy metadata, never content, so an auditor confirms them by recomputing this.
    /// TODO(roadmap M1.4): structured tombstone fields once AuditRecord carries them.
    [[nodiscard]] static core::Digest tombstone_effects(ClaimId id, PrincipalId owner);

    /// The salt of a record in the caller's own space, while the record exists. The owner may keep
    /// it to prove later which content a tombstone stood for.
    [[nodiscard]] std::optional<core::Digest> salt_of(const core::CapSet& caps, ObjectId space, ClaimId id) const;

    /// Actor recorded on tombstones written by retention expiry rather than by a principal.
    static constexpr PrincipalId kRetentionActor{0};

    /// Creates the memory space `space` owned by `owner`. False if either already has one.
    /// TODO(roadmap M1.6): spaces are created at principal creation, under the boot root.
    /// With `quota_bytes`, memory.record refuses (QuotaExceeded) a record that would take the
    /// space's total `record_bytes` past it (M2.37).
    bool open_space(ObjectId space, PrincipalId owner, std::optional<std::uint64_t> quota_bytes = std::nullopt);

    /// When the space's owner last recalled each record of the space (M2.89), by record id, with
    /// the records citing each (M2.97), so
    /// retention review can keep records still in use. Grantees' recalls are not counted here
    /// (see `shared_with`). Needs Read on the space.
    [[nodiscard]] std::expected<std::vector<RecallStat>, MemoryError> recall_stats(const core::CapSet& caps,
                                                                                   ObjectId space) const;

    /// recall_stats in pages (M2.93): at most `limit` records with ids after `after`, by id. The
    /// cursor names a position, so forgetting or adding records does not shift later pages.
    /// `limit` 0 returns an empty page whose `next` repeats `after` and whose `more` says whether
    /// any records remain.
    [[nodiscard]] std::expected<RecallStatsPage, MemoryError> recall_stats_page(const core::CapSet& caps,
                                                                                ObjectId space, std::size_t limit,
                                                                                std::optional<ClaimId> after) const;

    /// The open spaces some live capability in `caps` can read, ascending (M2.88). Closed spaces
    /// are left out.
    [[nodiscard]] std::vector<ObjectId> open_spaces(const core::CapSet& caps) const;

    /// What one record counts against a quota: a fixed 64 bytes plus its predicate, object and kind.
    [[nodiscard]] static std::uint64_t record_bytes(const Claim& claim, std::string_view kind);

    /// Bytes and records the space's owner holds in it, and its quota. Needs Read on the space.
    [[nodiscard]] std::expected<SpaceUsage, MemoryError> usage(const core::CapSet& caps, ObjectId space) const;

    /// Records of a kind are erased `ttl` after they were recorded. Kinds without one are kept.
    void set_retention(std::string kind, Instant ttl);

    /// The payload of a memory.declare_kind effect: binds the kind's name and its exact rules.
    [[nodiscard]] static std::string kind_payload(std::string_view kind, const MemoryKind& rules);

    /// memory.declare_kind (M2.50, M2.51): declares `kind` in the space the effect targets
    /// (Write on it), replacing earlier rules for it there. Once a space declares any kind,
    /// memory.record refuses its records of undeclared kinds (UndeclaredKind) and records that
    /// break their kind's rules (KindViolation). Records already held are kept.
    std::expected<void, MemoryError> declare_kind(const core::Authorized<core::StepSpec>& auth, std::string kind,
                                                  MemoryKind rules);
    /// The rules of a kind declared in `space`, or nullopt.
    [[nodiscard]] std::optional<MemoryKind> kind(ObjectId space, std::string_view name) const;

    /// memory.record: stores `claim` in the space the authorization targets.
    /// A model inference (e.g. a preference a Judge consolidated from episodes, M2.19) must cite
    /// in its provenance at least one live record of the space's own owner, none merely shared to
    /// it, and is stored with the join of their labels and untrusted, whatever label it carried.
    std::expected<void, MemoryError> record(const core::Authorized<core::StepSpec>& auth, Claim claim,
                                            std::string kind);

    /// memory.recall: the space owner's records plus records shared to the owner, matching
    /// `pattern` and valid at `now`, in record order.
    /// When `only` is non-empty, just those records; when `kinds` is non-empty, just records of
    /// those kinds (M2.52). Both filter before anything is copied. Each shared record returned
    /// counts as a use of its grant at `now` (M2.84; see GrantEntry::last_recall), and each of
    /// the owner's own as a use by the owner (M2.89; see `recall_stats`).
    [[nodiscard]] std::expected<std::vector<Claim>, MemoryError> recall(const core::CapSet& caps, ObjectId space,
                                                                        const Pattern& pattern, Instant now,
                                                                        std::span<const ClaimId> only = {},
                                                                        std::span<const std::string> kinds = {}) const;

    /// memory.recall in pages (M2.44; only the page's shared records count as used, M2.84): the
    /// same records as `recall`, in (record time, id) order,
    /// at most `limit` of them, starting after `after`. The cursor names a position, not a record,
    /// so it stays valid when records are forgotten or added, or when a share into the space ends
    /// (M2.55): the grantee keeps paging and the record just drops out. `kinds` filters as in
    /// `recall`, before paging.
    [[nodiscard]] std::expected<RecallPage, MemoryError> recall_page(const core::CapSet& caps, ObjectId space,
                                                                     const Pattern& pattern, Instant now,
                                                                     std::size_t limit,
                                                                     std::optional<RecallCursor> after,
                                                                     std::span<const std::string> kinds = {}) const;

    /// memory.recall by meaning: the `k` records of the space's own owner (never records shared
    /// into it by another principal) most similar to `text` under `embedder`, valid and recorded at
    /// `now`. Most similar first, ties by id. The records returned count as recalled at `now` in
    /// `recall_stats` (review of #659); the ones only scored do not. Embeddings are computed per
    /// call and never kept, so nothing of a forgotten record lingers in an index.
    /// TODO(roadmap M10.4): a per-space index, purged on erase, once this is too slow.
    [[nodiscard]] std::expected<std::vector<Claim>, MemoryError> recall_by_meaning(const core::CapSet& caps,
                                                                                   ObjectId space,
                                                                                   const Embedder& embedder,
                                                                                   std::string_view text, std::size_t k,
                                                                                   Instant now) const;

    /// One record of the space's own owner (never one merely shared to it): the read-own right.
    [[nodiscard]] std::expected<Claim, MemoryError> read_own(const core::CapSet& caps, ObjectId space,
                                                             ClaimId id) const;

    /// "What is shared with me": the records other principals share into `space`'s owner and
    /// that are visible at `now`, by id, with owner, kind, record time and share end, without
    /// content (M2.58). Needs Read on the space, like recall.
    [[nodiscard]] std::expected<std::vector<SharedEntry>, MemoryError> shared_into(const core::CapSet& caps,
                                                                                   ObjectId space, Instant now) const;

    /// memory.list ("what do you remember about me"): every record in `space` that belongs to its
    /// owner, by id, without content (read one with `read_own`, erase one with `forget`). Records
    /// shared into the space from other principals are not listed.
    [[nodiscard]] std::expected<std::vector<RecordEntry>, MemoryError> list(const core::CapSet& caps,
                                                                            ObjectId space) const;

    /// memory.export: every record of the space's own owner (none shared into it), by id, with
    /// content, provenance, kind and expiry, for portability. Unlike recall it is a Step: the
    /// Governor audits the decision, and each authorisation exports once.
    std::expected<std::vector<ExportedRecord>, MemoryError> export_space(const core::Authorized<core::StepSpec>& auth,
                                                                         ObjectId space);
    /// memory.import: records an exported bundle (M2.33) into `space`. `auth` must hold one
    /// memory.record effect on `space` per record. Everything is checked before anything is
    /// recorded (authorisation, ids, citations); then plain records go in bundle order and
    /// inferences after the evidence they cite, each through `record`, so labels and owner are
    /// set exactly as for memory.record. Each grant a record carries is restored only under its
    /// own memory.share effect (`share_payload` with the same grantee and end); a grant without
    /// one refuses the whole import (NotAuthorized), so a bundle never widens who sees a record
    /// beyond what the importing Step was authorised for. Returns how many were recorded.
    std::expected<std::size_t, MemoryError> import_bundle(const core::Authorized<core::StepSpec>& auth, ObjectId space,
                                                          std::span<const ExportedRecord> bundle);

    /// memory.forget: erases one record and writes its tombstone. Inferences that cite it (and
    /// inferences citing those) are forgotten with it, so nothing derived outlives its evidence.
    std::expected<void, MemoryError> forget(const core::Authorized<core::StepSpec>& auth, ClaimId id);

    /// The payload of a memory.close_space effect: binds the one space it closes.
    [[nodiscard]] static std::string close_payload(ObjectId space);

    /// memory.close_space (M2.41): forgets every record of `space` (the effect's target), each
    /// with its own tombstone, then refuses new records there for good. Irreversible, so the user
    /// approves it. Memory mints no capabilities, so it revokes none. If a tombstone cannot be
    /// written it stops (AuditUnavailable): what was forgotten stays forgotten, and the space
    /// stays open.
    std::expected<void, MemoryError> close_space(const core::Authorized<core::StepSpec>& auth, ObjectId space);

    /// memory.share / memory.unshare: one record, one principal. With `until`, the record is
    /// visible to `with` only at times before it, and `expire` drops the grant once it passes.
    /// Sharing again replaces the end time.
    std::expected<void, MemoryError> share(const core::Authorized<core::StepSpec>& auth, ClaimId id, PrincipalId with,
                                           std::optional<Instant> until = std::nullopt);
    std::expected<void, MemoryError> unshare(const core::Authorized<core::StepSpec>& auth, ClaimId id,
                                             PrincipalId with);

    /// The records of `space` shared with `with` (M2.78), by record id, with each grant's end
    /// time: exactly what `unshare_all_plan` would drop, ended grants that `expire` has not yet
    /// dropped included. Needs Read on the space.
    [[nodiscard]] std::expected<std::vector<GrantEntry>, MemoryError> shared_with(const core::CapSet& caps,
                                                                                  ObjectId space,
                                                                                  PrincipalId with) const;

    /// "Who can see my memory" (M2.85): for each principal that can see records of `space` at
    /// `now`, by principal, how many and until when. Grants past their end count as gone even
    /// before `expire` drops them. Needs Read on the space.
    [[nodiscard]] std::expected<std::vector<Exposure>, MemoryError> exposure(const core::CapSet& caps, ObjectId space,
                                                                             Instant now) const;

    /// memory.unshare for a whole principal (M2.70): a Plan for `goal` whose Steps (ids from
    /// `first`, no edges: they are independent) carry one memory.unshare effect per record of
    /// `space` shared with `with`, EffectSet::kCapacity to a Step, by record id. Each effect is
    /// applied with `unshare`, so the Governor audits each record. It only proposes. Needs Read on
    /// the space; PlanTooLarge past kMaxPlanSteps Steps. No grants gives an empty Plan.
    [[nodiscard]] std::expected<UnsharePlan, MemoryError> unshare_all_plan(const core::CapSet& caps, ObjectId space,
                                                                           PrincipalId with, core::GoalId goal,
                                                                           core::StepId first) const;

    /// memory.share_history (M2.75): the grants on the space's records given or dropped, in the
    /// order it happened, so the owner can see who could read what and when. Grants into the
    /// space from other principals are not listed (they are in the sharer's history). Needs Read
    /// on the space; the space may be closed. Only the newest `keep_share_history` events of each
    /// space are kept (M2.76); the audit log still holds every share, unshare and tombstone.
    [[nodiscard]] std::expected<std::vector<ShareEvent>, MemoryError> share_history(const core::CapSet& caps,
                                                                                    ObjectId space) const;

    /// memory.share_history in pages (M2.77): the same events, oldest first, at most `limit` of
    /// them, with seq after `after`. The cursor names a position, so it stays valid when the
    /// window drops older events; events the window already dropped are skipped. With `limit` 0
    /// a non-empty remainder gives back a cursor that does not move.
    [[nodiscard]] std::expected<ShareHistoryPage, MemoryError> share_history_page(
        const core::CapSet& caps, ObjectId space, std::size_t limit, std::optional<ShareCursor> after) const;

    /// How many share_history events each space keeps (M2.76), dropping the oldest first,
    /// including from histories already longer. Default kShareHistoryWindow. Throws
    /// std::invalid_argument for 0.
    void keep_share_history(std::size_t window);
    static constexpr std::size_t kShareHistoryWindow = 1024;

    /// Erases every record past its kind's retention at `now` and drops every share whose end
    /// time is at or before `now`. Returns how many records were erased.
    std::size_t expire(Instant now);
    /// How many timed grants `expire` has dropped so far (M2.80).
    [[nodiscard]] std::uint64_t expired_grants() const noexcept { return expired_grants_; }

    /// The earliest instant at which `expire` would erase a live record (recorded time plus its
    /// kind's retention, saturating) or drop a timed share, or nullopt when there is neither.
    [[nodiscard]] std::optional<Instant> next_expiry() const;

    [[nodiscard]] std::optional<PrincipalId> owner_of(ClaimId id) const;
    /// True once record `id` was erased (forgotten, expired, or its space closed). Erased ids
    /// are never reused, so this stays true (M2.48).
    [[nodiscard]] bool erased(ClaimId id) const { return retired_.contains(id); }
    /// The audit id of record `id`'s tombstone once it was erased (M2.81); nullopt otherwise.
    [[nodiscard]] std::optional<core::AuditId> tombstone_of(ClaimId id) const;
    [[nodiscard]] std::size_t size() const noexcept { return records_.size(); }

private:
    /// The memory.share behind a grant: the Governor's decision and when it was made (M2.87).
    struct Grant {
        core::AuditId audit;
        std::optional<Instant> at;
    };
    /// The time of audit record `id`, if it is still in the log's window.
    [[nodiscard]] std::optional<Instant> audit_time(core::AuditId id) const;

    struct Record {
        Claim claim;  ///< Its object is empty: the content lives in `content_` (M2.71).
        ObjectId space;
        std::string kind;
        std::map<PrincipalId, std::optional<Instant>> shared_with;  ///< Grantee -> end time.
        core::Digest salt{};
        core::ContentRef content;                 ///< The Claim's object, held once in `content_`.
        std::map<PrincipalId, Grant> granted_by;  ///< Grantee -> the share's decision (M2.83).
    };

    /// share_history per space (M2.75), oldest first.
    struct ShareHistory {
        std::vector<ShareEvent> events;
        std::uint64_t last_seq{0};
    };
    std::map<ObjectId, ShareHistory> share_history_;
    std::size_t share_window_{kShareHistoryWindow};
    std::uint64_t expired_grants_{0};
    /// When each grantee last recalled each shared record (M2.84), keyed by (record, grantee).
    /// Recall is a read, so this is bookkeeping kept from const methods; a grant that ends or
    /// whose record is erased drops its entry.
    mutable std::map<std::pair<ClaimId, PrincipalId>, Instant> last_recall_;
    /// When the owner last recalled each of their own records (M2.89); erasing a record drops it.
    mutable std::map<ClaimId, Instant> owner_recall_;
    /// The records `recall` returns, in its order (M2.84 split it so a page notes only its own).
    [[nodiscard]] std::expected<std::vector<const Record*>, MemoryError> recalled(
        const core::CapSet& caps, ObjectId space, const Pattern& pattern, Instant now, std::span<const ClaimId> only,
        std::span<const std::string> kinds) const;
    /// Notes that `space`'s owner recalled `hits` at `now`, for the ones shared into the space.
    void note_recall(ObjectId space, std::span<const Record* const> hits, Instant now) const;
    /// Appends to `space`'s history, dropping its oldest event first when the window is full.
    /// Does not allocate when the history already has room (see `erase`).
    void note_share(ObjectId space, const ShareEvent& event);
    /// The space's history with room for one more event, so `note_share` after a grant
    /// changes cannot throw (review of #644). May throw std::bad_alloc; then nothing has changed.
    void make_room_for_share(ObjectId space);

    /// The record's Claim with its content filled in from `content_`.
    [[nodiscard]] Claim full(const Record& r) const;
    /// The record's content, in place in `content_` (valid until the record's hold is released).
    [[nodiscard]] std::string_view object_of(const Record& r) const;
    [[nodiscard]] static core::Digest content_hash(const Claim& claim, std::string_view object,
                                                   const core::Digest& salt);
    [[nodiscard]] static std::uint64_t record_bytes(const Claim& claim, std::size_t object_size, std::string_view kind);

    /// Record contents (M2.71): each live record holds its content once; forgetting, expiry and
    /// closing the space release it, and the last release zeroes the bytes the store owns.
    /// Private: a ContentRef is a hash, not read authority, so nothing outside Memory may look
    /// bytes up or probe holds. Tests inspect it through `MemoryContentProbe`.
    friend struct MemoryContentProbe;

    [[nodiscard]] core::Digest next_salt();
    /// When retention erases `r` (recorded time plus its kind's TTL, saturating), if ever.
    [[nodiscard]] std::optional<Instant> deadline(const Record& r) const;

    /// The record named by an authorized effect of `contract`, checked against `need`.
    std::expected<Record*, MemoryError> authorized_record(const core::Authorized<core::StepSpec>& auth,
                                                          const char* contract, ClaimId id, const std::string& payload,
                                                          core::Rights need);
    /// Writes the tombstone, then erases. False (and nothing erased) if the audit write fails.
    bool erase(std::map<ClaimId, Record>::iterator it, PrincipalId actor, core::StepId step);
    /// Erases `id` and then, transitively, every record in the same space that cites an erased
    /// record as evidence (M2.26), each with its own tombstone. False on the first failed
    /// tombstone; what was erased before it stays erased, the rest stays.
    bool erase_with_dependents(ClaimId id, PrincipalId actor, core::StepId step);

    /// The effect authorising `contract` on `payload`, after rechecking authority now.
    std::expected<const core::Effect*, MemoryError> authorized(const core::Authorized<core::StepSpec>& auth,
                                                               const char* contract, const std::string& payload);

    core::AuditLog* audit_;
    core::Governor* governor_;
    const core::CapTable* caps_;
    core::Digest secret_;
    std::uint64_t salts_issued_{0};
    std::map<ObjectId, PrincipalId> owner_of_space_;
    std::map<ObjectId, std::uint64_t> quota_;  ///< Spaces opened with a quota.
    std::map<ObjectId, std::uint64_t> used_;   ///< record_bytes held per space.
    std::set<ObjectId> closed_;                ///< Closed spaces (M2.41).
    std::map<ClaimId, Record> records_;
    core::ContentStore content_;  ///< Record contents, one hold per record (M2.71).
    AppliedEffects applied_;
    /// Erased ids, with their tombstone once written (M2.81): never reused, so stale
    /// authorizations stay dead.
    std::map<ClaimId, std::optional<core::AuditId>> retired_;
    std::map<std::string, Instant, std::less<>> retention_;
    /// Declared kinds per space (M2.50, M2.51).
    std::map<ObjectId, std::map<std::string, MemoryKind, std::less<>>> kinds_;
};

}  // namespace aios::services
