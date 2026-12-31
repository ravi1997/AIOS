#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "aios/core/cap_table.hpp"
#include "aios/core/capability.hpp"
#include "aios/core/claim.hpp"
#include "aios/core/effect.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/plan.hpp"
#include "aios/core/service_contract.hpp"
#include "aios/services/authorization.hpp"
#include "aios/services/claim_log.hpp"
#include "aios/services/vector_index.hpp"

namespace aios::services {

struct KnowledgeError {
    enum class Code : std::uint8_t {
        MissingCapability,      ///< The caller holds no capability with the needed rights on the scope.
        NotAuthorized,          ///< The Authorized Step names no matching effect for this call.
        ModelInferredRejected,  ///< knowledge.assert never accepts a model inference.
        LabelMismatch,          ///< The Claim is more tainted than the label the Governor checked.
        UnknownClaim,
        LogRejected,          ///< The Claim log refused the append; see `log`.
        NoEmbedder,           ///< Semantic query on a service built without an Embedder.
        Contradiction,        ///< A current Claim in the scope gives a single-valued predicate another value.
        ScopeExists,          ///< create_scope named a scope that was already created or already holds Claims.
        CapTableFull,         ///< create_scope found no room to mint the scope's root capability.
        AlreadyApplied,       ///< This effect of this authorisation was already applied (M2.21).
        AuditUnavailable,     ///< The audit log is exhausted, so no write commits (M2.22).
        DependentsLive,       ///< retract: a believed Claim still cites the target as evidence (M2.32).
        ScopeClosed,          ///< The scope was closed (M2.40) and takes no new Claims.
        RetractionsMismatch,  ///< close_scope: the Step does not retract exactly the scope's believed Claims.
        UnknownScope,         ///< close_scope/move_scope: no scope of that id was created here.
        QuotaExceeded,        ///< assert/promote: the scope already holds its Claim limit (M2.43).
        ScopeCycle,           ///< move_scope/create_scope: the parent is the scope or lies under it (M2.49).
        ScopeHasChildren,     ///< close_scope: an open scope still has this one as its parent (M2.57).
        NotRestorable,        ///< restore: not retracted by a user, already restored, or its evidence is gone (M2.69).
        PlanTooLarge,         ///< close_tree_plan: more than kMaxPlanSteps Steps, or a Step over EffectSet's capacity.
    };
    Code code{Code::NotAuthorized};
    std::optional<ClaimLog::Error> log;
    /// The contradicted Claim (Contradiction) or the first still-believed dependent (DependentsLive).
    std::optional<ClaimId> conflict = std::nullopt;
};

/// One retraction of `KnowledgeService::close_scope`: the believed Claim and the id of the
/// Claim that retracts it.
struct ScopeRetraction {
    ClaimId target;
    ClaimId retraction;
};

/// Why a Claim was retracted (M2.65). Built only through the factories, so a forgotten source
/// always names the source and the other reasons never do.
class RetractionReason {
public:
    enum class Kind : std::uint8_t {
        User,             ///< The user (or a Step acting for them) retracted it directly.
        SourceForgotten,  ///< The Memory record it was promoted from was forgotten.
        ScopeClosed,      ///< Its scope was closed (set by close_scope only).
    };
    [[nodiscard]] static constexpr RetractionReason user() noexcept { return RetractionReason{Kind::User, {}}; }
    [[nodiscard]] static constexpr RetractionReason forgotten(ClaimId source) noexcept {
        return RetractionReason{Kind::SourceForgotten, source};
    }
    [[nodiscard]] static constexpr RetractionReason scope_closed() noexcept {
        return RetractionReason{Kind::ScopeClosed, {}};
    }
    [[nodiscard]] constexpr Kind kind() const noexcept { return kind_; }
    /// The forgotten source, for SourceForgotten only.
    [[nodiscard]] constexpr std::optional<ClaimId> source() const noexcept { return source_; }

    friend constexpr bool operator==(const RetractionReason&, const RetractionReason&) = default;

private:
    constexpr RetractionReason(Kind kind, std::optional<ClaimId> source) noexcept : kind_(kind), source_(source) {}
    Kind kind_;
    std::optional<ClaimId> source_;
};

/// The retraction of a Claim: the Claim that retracts it, and why.
struct RetractionNote {
    ClaimId retraction;
    RetractionReason reason;
    /// The audit id the Governor returned for the retracting Step (its last record when the Step
    /// has several effects), so a review can find who decided it and when (M2.81).
    std::optional<core::AuditId> audit = std::nullopt;
};

/// One entry of `KnowledgeService::retractions` (M2.66): the Claim as it was believed, and its
/// retraction with the time it was recorded and why.
struct RetractedClaim {
    Claim claim;
    RetractionNote note;
    Instant at{0};     ///< When the retraction was recorded.
    ObjectId scope{};  ///< The scope the Claim was in (M2.82).
};

/// Where a page of `KnowledgeService::retractions_page` ended (M2.73): the last entry's
/// retraction time and Claim id.
struct RetractionCursor {
    Instant at{0};
    ClaimId id;

    constexpr bool operator==(const RetractionCursor&) const = default;
};

/// One page of retractions (M2.73); `next` is nullopt on the last page.
struct RetractionPage {
    std::vector<RetractedClaim> entries;
    /// Where to resume: the last entry of this page, or the `after` it was asked with when it
    /// holds none (limit 0). Nullopt then means "from the start", so read `more`, not `next`, to
    /// tell whether entries remain.
    std::optional<RetractionCursor> next;
    bool more{false};  ///< Entries remain after this page.
};

/// One link of `KnowledgeService::why`: a Claim on the evidence chain and what it cites.
struct WhyStep {
    ClaimId id;
    /// The Claim, when it is in Knowledge and the caller can read its scope. Otherwise (a Memory
    /// record, a Judgment's output, or a scope the caller cannot read) only the id is shown.
    std::optional<Claim> claim;
    std::vector<ClaimId> cites;  ///< Its evidence, in its own order; empty for a leaf.
    /// When the Claim is shown and has been retracted: by which Claim and why (M2.65).
    std::optional<RetractionNote> retracted = std::nullopt;
};

/// A Claim object that names another object, for path queries: "@<decimal id>".
/// TODO(roadmap M3.6): becomes a typed value once Claim objects have a value type system.
[[nodiscard]] std::string object_ref(ObjectId id);
/// The object a Claim object names, if it is exactly an object_ref.
[[nodiscard]] std::optional<ObjectId> parse_object_ref(std::string_view object);

/// One scope as knowledge.list_scopes shows it.
struct ScopeEntry {
    ObjectId scope;
    ObjectId parent;                   ///< The object it was created under.
    std::size_t claims{0};             ///< Believed Claims in it now (M2.43).
    std::optional<std::size_t> limit;  ///< Its Claim limit; nullopt if unbounded.
};

/// When a scope was last used (`KnowledgeService::scope_activity`, M2.90); nullopt if never.
struct ScopeActivity {
    /// The latest record time of a Claim added to it other than a retraction (assert, promote,
    /// restore, import).
    std::optional<Instant> last_assert;
    std::optional<Instant> last_retraction;  ///< The latest record time of a retraction in it.
    /// The latest read clock time at which a read of it succeeded (see `set_read_clock`).
    std::optional<Instant> last_read;

    friend bool operator==(const ScopeActivity&, const ScopeActivity&) = default;
};

/// One Step of `KnowledgeService::close_tree_plan`: the scope it closes and the believed Claims
/// it retracts (ascending), in the order of the Step's knowledge.retract effects.
struct TreeClosing {
    ObjectId scope;
    std::vector<ClaimId> targets;
};

/// A proposed close of a whole scope tree (M2.64): `closings[i]` says what `plan.steps[i]` does.
struct CloseTreePlan {
    core::Plan plan;
    std::vector<TreeClosing> closings;
};

/// A Claim and the scope it lives in.
struct ScopedClaim {
    Claim claim;
    ObjectId scope;
};

/// A Claim that knowledge.promote created, and the scope it lives in (M2.47).
using Promotion = ScopedClaim;

/// The Knowledge service: what the system holds true about objects and the world.
///
/// Claims live in scopes (an ObjectId each). Reading needs a capability with Read on the scope,
/// so Knowledge is shared by capability. Every write needs an `Authorized<StepSpec>` from the
/// Governor whose effects name this exact operation, scope and Claim; the service re-checks the
/// capability and the label on top of that, so a bypassed Governor still cannot write.
///
/// Status rules (design doc, interface specs v0.2): assert accepts observed, derived and
/// user_asserted Claims; a model_inferred Claim enters only through `promote`, and the promote
/// contract marks its argument as accepting only trusted data, so promoting a model inference
/// (always tainted) needs user approval at the Governor.
/// TODO(roadmap M2.4): promote should take a Memory claim id and fetch it through Memory.
///
/// Scopes are objects (M2.18): knowledge.create_scope, authorised under Create on a parent object,
/// mints the creator's root capability on the new scope. Delegating a scope is ordinary
/// attenuation of that root (Rights::Delegate is the "scope" right), so revoking the root
/// revokes every delegation.
class KnowledgeService {
public:
    /// `governor` rechecks every write's authority at execution time (a capability revoked since
    /// authorization stops it); `caps` decides which read capabilities are live.
    KnowledgeService(core::Governor& governor, const core::CapTable& caps) : governor_(&governor), caps_(&caps) {}
    /// With an Embedder, every Claim is also indexed for `semantic_query`.
    KnowledgeService(core::Governor& governor, const core::CapTable& caps, const Embedder& embedder)
        : governor_(&governor), caps_(&caps), index_(std::in_place, embedder) {}

    /// Adds knowledge.query, knowledge.assert, knowledge.retract, knowledge.promote,
    /// knowledge.create_scope and the other knowledge.* contracts (knowledge.restore since M2.69).
    /// Returns false if any of them is already registered.
    static bool register_contracts(core::ContractRegistry& registry);

    /// The effect payload that binds an authorization to one Claim.
    [[nodiscard]] static std::string payload_for(ClaimId id);
    /// The payload of a knowledge.promote effect: binds the source and the one Claim it creates.
    [[nodiscard]] static std::string promote_payload(ClaimId source, ClaimId new_id);
    /// The payload of a knowledge.create_scope effect: binds the one scope it creates.
    [[nodiscard]] static std::string scope_payload(ObjectId scope);

    /// scope_activity over a scope tree (M2.98): the latest of each kind of activity over `scope`
    /// and every scope created under it that `caps` can read (unreadable ones are skipped, as in
    /// list_scopes). Needs Read on `scope`; UnknownScope unless `scope` was created here.
    [[nodiscard]] std::expected<ScopeActivity, KnowledgeError> scope_activity_tree(const core::CapSet& caps,
                                                                                   ObjectId scope) const;

    /// Read time for `scope_activity` (M2.90): Knowledge reads take no `now` (AsOf is the time
    /// asked about, not the time of asking), so the host gives a clock, as AuditLog's. Without
    /// one, reads are not noted. query (and so subjects_matching, follow and the path reads),
    /// semantic_query and find note a successful read of their scope at the clock's time.
    void set_read_clock(std::function<Instant()> clock) { read_clock_ = std::move(clock); }

    /// When `scope` was last asserted into, retracted from and read (M2.90), for the same
    /// "unused" review as Memory's shares. Needs Read on the scope; asking is not a read.
    [[nodiscard]] std::expected<ScopeActivity, KnowledgeError> scope_activity(const core::CapSet& caps,
                                                                              ObjectId scope) const;

    /// One Claim by id, for a caller holding Read on its scope. A Claim the caller may not read
    /// is reported exactly like one that does not exist.
    [[nodiscard]] std::expected<Claim, KnowledgeError> find(const core::CapSet& caps, ClaimId id) const;

    /// Marks `predicate` single-valued: a subject has at most one value for it at any valid time
    /// within a scope. An assert that contradicts a currently believed Claim is refused with the
    /// conflict's id; the caller retracts the old Claim first. Other predicates stay multi-valued.
    /// This host-wide form binds every scope (for system predicates); a scope's own schema goes
    /// through the authorised overload below.
    void declare_single_valued(std::string predicate) { single_valued_.insert(std::move(predicate)); }

    /// knowledge.declare_single_valued (M2.27): marks `predicate` single-valued in the one scope
    /// the authorization targets. Needs Write on that scope; the payload names the predicate.
    std::expected<void, KnowledgeError> declare_single_valued(const core::Authorized<core::StepSpec>& auth,
                                                              const std::string& predicate);
    /// True when `predicate` is single-valued in `scope` (host-wide or by the scope's schema).
    [[nodiscard]] bool single_valued(ObjectId scope, std::string_view predicate) const;
    /// The payload of a knowledge.declare_single_valued effect.
    [[nodiscard]] static std::string schema_payload(std::string_view predicate);

    /// Gives Knowledge the embedding model for `semantic_query`. A model with a different hash
    /// than the current one replaces the index, which is rebuilt from the Claim log on the next
    /// semantic query: embeddings are derived data, so no Claim is lost. Returns true when the index
    /// is rebuilt, false when the model is the one already in use. `embedder` must outlive the service.
    /// TODO(roadmap M5.7): the model manager swaps models and audits each swap.
    bool use_embedder(const Embedder& embedder);
    /// The model hash of the embedder in use, if any.
    [[nodiscard]] std::optional<core::Digest> embedder_model() const;

    /// How many Claims the log holds (every version, retractions included).
    [[nodiscard]] std::size_t size() const noexcept { return log_.size(); }

    /// knowledge.query: Claims in `scope` matching `pattern` as believed at `t`.
    [[nodiscard]] std::expected<std::vector<Claim>, KnowledgeError> query(const core::CapSet& caps, ObjectId scope,
                                                                          const Pattern& pattern, AsOf t) const;

    /// knowledge.query, conjunctive: the subjects in `scope` that have, as believed at `t`, a Claim
    /// matching each of `patterns` (a pattern's own subject, if set, still applies). Ascending ids.
    /// No patterns match nothing. TODO(roadmap M2.2): variables joined across subject and object.
    [[nodiscard]] std::expected<std::vector<ObjectId>, KnowledgeError> subjects_matching(
        const core::CapSet& caps, ObjectId scope, std::span<const Pattern> patterns, AsOf t) const;

    /// knowledge.query along a path: the objects reached from `start` by following, in order, a
    /// Claim with each predicate of `path` whose object is an object_ref, as believed at `t`, all
    /// in `scope`. Sorted and without duplicates; an empty path returns `start`.
    [[nodiscard]] std::expected<std::vector<ObjectId>, KnowledgeError> follow(const core::CapSet& caps, ObjectId scope,
                                                                              ObjectId start,
                                                                              std::span<const std::string> path,
                                                                              AsOf t) const;

    /// `path_claims`, grouped by hop: element `i` holds the Claims walked for `path[i]`. Stops
    /// (with fewer groups than predicates) where the walk reaches no object.
    [[nodiscard]] std::expected<std::vector<std::vector<Claim>>, KnowledgeError> path_hops(
        const core::CapSet& caps, ObjectId scope, ObjectId start, std::span<const std::string> path, AsOf t) const;

    /// knowledge.query along a path, as Claims: each Claim `follow` walks (one whose object is an
    /// object_ref), hop by hop in path order, each hop in query order. An empty path walks none.
    [[nodiscard]] std::expected<std::vector<Claim>, KnowledgeError> path_claims(const core::CapSet& caps,
                                                                                ObjectId scope, ObjectId start,
                                                                                std::span<const std::string> path,
                                                                                AsOf t) const;

    /// The believed Claims that cite `id` as evidence (directly), ascending, in scopes the caller
    /// can read. Retracting `id` is refused until these are retracted (M2.32).
    [[nodiscard]] std::expected<std::vector<ClaimId>, KnowledgeError> dependents(const core::CapSet& caps,
                                                                                 ClaimId id) const;

    /// `id` and its scope if it is believed now (neither retracted nor superseded) and the caller
    /// can read its scope; nothing otherwise (M2.54).
    [[nodiscard]] std::optional<ScopedClaim> believed(const core::CapSet& caps, ClaimId id) const;
    /// The scope `id` was recorded in, believed or not, when the caller can read that scope;
    /// nothing otherwise (M2.135). Notes no read: it reveals no content.
    [[nodiscard]] std::optional<ObjectId> scope_of(const core::CapSet& caps, ClaimId id) const;

    /// The retraction of `id` and why (M2.65), when it was retracted and the caller can read its
    /// scope; nothing otherwise.
    [[nodiscard]] std::optional<RetractionNote> retraction(const core::CapSet& caps, ClaimId id) const;

    /// knowledge.why: the evidence chain of `id` back to its sources, breadth first from `id`,
    /// each Claim once. Needs Read on `id`'s scope; links in other scopes show content only where
    /// the caller can read them (M2.36).
    [[nodiscard]] std::expected<std::vector<WhyStep>, KnowledgeError> why(const core::CapSet& caps, ClaimId id) const;

    /// knowledge.retractions (M2.66): the Claims of `scope` retracted at or after `since`, each
    /// with its retraction and reason, oldest retraction first (ties by Claim id), so the user
    /// can review what was removed. With `kinds`, only retractions whose reason is one of them
    /// (M2.79), e.g. what the system removed on its own; empty lists every reason. Needs Read on
    /// the scope; the scope may be closed.
    [[nodiscard]] std::expected<std::vector<RetractedClaim>, KnowledgeError> retractions(
        const core::CapSet& caps, ObjectId scope, Instant since,
        std::span<const RetractionReason::Kind> kinds = {}) const;

    /// knowledge.retractions over a scope tree (M2.82): `scope` and every scope created under it,
    /// as one list in `retractions` order. Needs Read on `scope`; descendants the caller cannot
    /// read are skipped, as in list_scopes. A closed scope is listed only under a live Read on it:
    /// close_scope revokes the scope's root and every delegation of it, so a closed descendant is
    /// skipped unless the capability table minted a new Read on it afterwards (as `retractions`
    /// and `query` also need). UnknownScope unless `scope` was created here.
    [[nodiscard]] std::expected<std::vector<RetractedClaim>, KnowledgeError> retractions_tree(
        const core::CapSet& caps, ObjectId scope, Instant since,
        std::span<const RetractionReason::Kind> kinds = {}) const;

    /// knowledge.retractions in pages (M2.73): the same entries as `retractions`, in (retraction
    /// time, Claim id) order, at most `limit` of them, starting after `after`. The cursor names a
    /// position, not an entry, so retractions recorded later land on a later page; one recorded
    /// with the same time at or before the cursor's key is not seen by later pages. With `limit` 0
    /// the page is empty and `next` repeats `after` (there is no synthetic "before first" key, which
    /// could collide with a real (0, ClaimId 0) entry); `more` says whether entries remain.
    /// `kinds` filters before paging.
    [[nodiscard]] std::expected<RetractionPage, KnowledgeError> retractions_page(
        const core::CapSet& caps, ObjectId scope, Instant since, std::size_t limit,
        std::optional<RetractionCursor> after, std::span<const RetractionReason::Kind> kinds = {}) const;

    /// knowledge.query by meaning: the `k` Claims in `scope` most similar to `text`, among those
    /// believed and valid at `t`. Most similar first.
    [[nodiscard]] std::expected<std::vector<Claim>, KnowledgeError> semantic_query(const core::CapSet& caps,
                                                                                   ObjectId scope,
                                                                                   std::string_view text, std::size_t k,
                                                                                   AsOf t) const;

    /// knowledge.assert: records `claim` in the scope the authorization targets. A new Claim only:
    /// one that names a Claim it supersedes is refused (corrections go through retract).
    std::expected<void, KnowledgeError> assert_claim(const core::Authorized<core::StepSpec>& auth, Claim claim);

    /// knowledge.retract: adds a Claim superseding `target` with an empty valid interval. Refused
    /// with DependentsLive while any believed Claim, in any scope, still cites `target` as
    /// evidence, so nothing derived outlives its evidence: a Step retracts inferences first. It
    /// repeats the target's content, so it keeps at least the target's taint. `reason` is kept
    /// for knowledge.why (M2.65); it is the authorised caller's account, and the Step's audit
    /// record says who gave it. ScopeClosed is refused (NotAuthorized): only close_scope sets it.
    std::expected<void, KnowledgeError> retract(const core::Authorized<core::StepSpec>& auth, ClaimId target,
                                                ClaimId retraction_id, Instant now,
                                                RetractionReason reason = RetractionReason::user());

    /// The payload of a knowledge.restore effect: binds the retracted Claim and the new id.
    [[nodiscard]] static std::string restore_payload(ClaimId target, ClaimId new_id);

    /// knowledge.restore (M2.69): undoes a retraction whose reason is User by recording `new_id`,
    /// a copy of `target` that cites the retraction, then the target's own evidence. The contract
    /// is Compensable: under the default policy the user approves it, and only a policy threshold
    /// or standing grant the user set waives that, as for every Compensable contract. Refused with NotRestorable when
    /// the target was retracted for another reason (a closed scope or a forgotten source stays gone), was already
    /// restored, or cites a Knowledge Claim no longer believed; Contradiction and QuotaExceeded apply as for assert.
    /// LabelMismatch when the target is tainted (or model inferred) but the effect's argument label is not, so the
    /// Governor saw the taint and asked. A restored promotion keeps its Memory source; Knowledge does not ask Memory
    /// whether that source is still live, so if it was forgotten the next ForgetPropagation sweep proposes retracting
    /// the restored Claim and the user approves or declines as usual. The retraction itself stays in the log.
    std::expected<void, KnowledgeError> restore(const core::Authorized<core::StepSpec>& auth, ClaimId target,
                                                ClaimId new_id, Instant now);

    /// knowledge.promote: copies `source` (from Memory or a Judgment) into Knowledge as `new_id`,
    /// keeping its status and label and citing it, then its own evidence, as evidence. The
    /// authorization names both ids (promote_payload), so it creates exactly one Claim.
    std::expected<void, KnowledgeError> promote(const core::Authorized<core::StepSpec>& auth, const Claim& source,
                                                ClaimId new_id, Instant now);

    /// The promoted-from index (M2.47): the believed Claims that knowledge.promote created from
    /// `source` (a Memory record or a Judgment's Claim), in id order, from scopes some live
    /// capability in `caps` can read. Claims that merely cite `source` are not listed.
    [[nodiscard]] std::vector<Promotion> promoted_from(const core::CapSet& caps, ClaimId source) const;
    /// The sources that still have a believed promotion in a scope `caps` can read, in id order (M2.48).
    [[nodiscard]] std::vector<ClaimId> promotion_sources(const core::CapSet& caps) const;

    /// knowledge.list_scopes: the created scopes some live capability in `caps` can read, with
    /// the parent each was created under, in scope order. Reveals nothing about other scopes.
    [[nodiscard]] std::vector<ScopeEntry> list_scopes(const core::CapSet& caps) const;
    /// The created scopes below `under` that `caps` can read (M2.53), in tree order: pre-order,
    /// each scope's children by id. A scope the caller cannot read is left out, but readable
    /// scopes below it are still listed. `under` itself is not listed.
    [[nodiscard]] std::vector<ScopeEntry> list_scopes(const core::CapSet& caps, ObjectId under) const;

    /// The payload of the knowledge.move_scope and knowledge.adopt_scope effects of one move.
    [[nodiscard]] static std::string move_payload(ObjectId scope, ObjectId new_parent);

    /// knowledge.move_scope (M2.49): re-parents a created scope. The Step carries
    /// knowledge.move_scope on the scope (Delegate, the right to hand the scope on, plus Write) and
    /// knowledge.adopt_scope on the new parent (Create: the right to put scopes under it), both
    /// with move_payload. Refused when the new parent is the scope or one of its descendants.
    /// Claims and capabilities stay as they are; list_scopes shows the new parent.
    std::expected<void, KnowledgeError> move_scope(const core::Authorized<core::StepSpec>& auth, ObjectId scope,
                                                   ObjectId new_parent);

    /// The payload of a knowledge.export_scope effect: binds the one scope it reads.
    [[nodiscard]] static std::string export_payload(ObjectId scope);

    /// knowledge.export_scope (M2.45): every Claim of `scope` as believed at `t`, with its
    /// provenance, as one audited read for portability. The effect's target and payload must
    /// both name `scope`; the authorisation is single use.
    std::expected<std::vector<Claim>, KnowledgeError> export_scope(const core::Authorized<core::StepSpec>& auth,
                                                                   ObjectId scope, AsOf t);

    /// knowledge.import_scope (M2.45): asserts each Claim of `bundle` into `scope`, in bundle
    /// order. The Step carries one knowledge.assert effect per Claim (so the audit lists each);
    /// every citation must be an earlier Claim of the bundle or already in Knowledge (UnknownClaim
    /// names the first that is not); a model inference is refused, since it needs a new promote
    /// and the user's approval. These checks cover the whole bundle before anything is asserted.
    /// TODO(roadmap M2.20): a contradiction or quota refusal midway leaves the earlier Claims.
    std::expected<void, KnowledgeError> import_scope(const core::Authorized<core::StepSpec>& auth, ObjectId scope,
                                                     std::span<const Claim> bundle);

    /// The payload of a knowledge.close_scope effect: binds the one scope it closes.
    [[nodiscard]] static std::string close_payload(ObjectId scope);

    /// knowledge.close_scope (M2.40): retracts every believed Claim in `scope`, then revokes the
    /// scope's root capability in `table` (the table this service checks), which revokes every
    /// delegation; the scope then takes no new Claims. The Step carries the close_scope effect
    /// (Irreversible, so the user approves it) and one knowledge.retract effect per believed
    /// Claim, so the audit lists each retraction; `retractions` must name exactly those Claims.
    /// Refused with DependentsLive while a believed Claim outside the retracted set cites one of
    /// them, and with ScopeHasChildren while an open scope still has `scope` as its parent
    /// (M2.57; move or close it first). Everything is checked before anything changes.
    std::expected<void, KnowledgeError> close_scope(const core::Authorized<core::StepSpec>& auth, core::CapTable& table,
                                                    ObjectId scope, std::span<const ScopeRetraction> retractions,
                                                    Instant now);

    /// knowledge.close_scope over a tree (M2.64): a Plan for `goal` with one close_scope Step per
    /// open scope in the tree rooted at `scope` (the root included), children before parents
    /// (post-order, children by id), Step ids counting up from `first`, and an edge from each
    /// child's Step to its parent's. Each Step carries the Irreversible close_scope effect and one
    /// knowledge.retract effect per believed Claim, exactly what close_scope checks, so the user
    /// approves each. It only proposes: nothing changes until the Governor authorises the Steps.
    /// Refused with UnknownScope or ScopeClosed for the root; NotAuthorized when `caps` cannot read
    /// some open scope of the tree; DependentsLive (naming the Claim) when a believed Claim would
    /// still be cited when its Step runs by one neither in that scope nor in a scope closed before;
    /// PlanTooLarge above kMaxPlanSteps Steps or when one scope needs more effects than a Step holds.
    [[nodiscard]] std::expected<CloseTreePlan, KnowledgeError> close_tree_plan(const core::CapSet& caps, ObjectId scope,
                                                                               core::GoalId goal,
                                                                               core::StepId first) const;

    /// With `claim_limit` (M2.43), knowledge.assert and knowledge.promote refuse with QuotaExceeded
    /// a new Claim once the scope holds that many believed Claims; retracting frees room, and
    /// retraction itself is never refused.
    /// knowledge.create_scope: creates `scope` under the parent object the authorization targets
    /// and mints, in `table` (which must be the table this service checks), a root capability on
    /// it with every right, held by the principal at the root of the authorising capability.
    /// A scope is created once; one that already holds Claims cannot be claimed this way.
    std::expected<core::Cap, KnowledgeError> create_scope(const core::Authorized<core::StepSpec>& auth,
                                                          core::CapTable& table, ObjectId scope,
                                                          std::optional<std::size_t> claim_limit = std::nullopt);

private:
    std::expected<void, KnowledgeError> append(Claim claim, ObjectId scope);
    /// A believed Claim in `scope` that `claim` contradicts (see declare_single_valued).
    [[nodiscard]] std::optional<ClaimId> contradiction(const Claim& claim, ObjectId scope) const;
    /// Believed Claims with a non-empty valid interval that cite `id` as evidence, in log order.
    [[nodiscard]] std::vector<ClaimId> live_dependents(ClaimId id) const;

    /// The effect authorising `contract` on `payload`, after rechecking authority now.
    std::expected<const core::Effect*, KnowledgeError> authorized(const core::Authorized<core::StepSpec>& auth,
                                                                  const char* contract, const std::string& payload);

    core::Governor* governor_;
    const core::CapTable* caps_;
    ClaimLog log_;
    std::map<ClaimId, ObjectId> scope_of_;
    std::set<std::string, std::less<>> single_valued_;
    std::map<ObjectId, std::set<std::string, std::less<>>> scope_single_valued_;
    std::map<ObjectId, ObjectId> parent_of_;         ///< Created scopes and the object each was created under.
    std::map<ObjectId, core::CapId> root_of_scope_;  ///< The root minted by create_scope.
    std::set<ObjectId> closed_;                      ///< Closed scopes (M2.40).
    std::map<ObjectId, std::size_t> claim_limit_;    ///< Scopes created with a Claim limit (M2.43).
    std::map<ClaimId, std::set<ClaimId>> promoted_;  ///< Source -> Claims promoted from it (M2.47).
    std::map<ClaimId, RetractionNote> retracted_;    ///< Retracted Claim -> its retraction (M2.65).
    std::function<Instant()> read_clock_;            ///< See set_read_clock (M2.90).
    /// When each scope was last read (M2.90). Reads are const, so this is bookkeeping.
    mutable std::map<ObjectId, Instant> last_read_;
    void note_read(ObjectId scope) const;
    std::set<ClaimId> restored_;  ///< Retracted Claims restored once (M2.69).
    /// Believed Claims with a non-empty interval in `scope`.
    [[nodiscard]] std::size_t believed_in(ObjectId scope) const;
    /// The ids of the believed Claims with a non-empty interval in `scope`.
    [[nodiscard]] std::set<ClaimId> believed_ids(ObjectId scope) const;
    /// Believed Claims per scope, counted in one pass over the log.
    [[nodiscard]] std::map<ObjectId, std::size_t> believed_by_scope() const;
    [[nodiscard]] bool at_limit(ObjectId scope) const;
    AppliedEffects applied_;
    /// Derived data. Mutable so a read can rebuild it after a failed add (`index_stale_`).
    mutable std::optional<VectorIndex> index_;
    mutable bool index_stale_{false};
};

}  // namespace aios::services
