#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "aios/core/audit.hpp"
#include "aios/core/capability.hpp"
#include "aios/core/claim.hpp"
#include "aios/core/id.hpp"
#include "aios/core/judge.hpp"
#include "aios/core/service_contract.hpp"
#include "aios/core/sha256.hpp"
#include "aios/nn/tokenizer.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/services/memory.hpp"

namespace aios::services {

using core::GoalId;
using core::ViewId;

/// A walk through Knowledge for a ContextQuery: from `start`, a chain of predicates whose
/// objects are object references (KnowledgeService::path_claims).
struct ContextPath {
    ObjectId start;
    std::vector<std::string> predicates;
};

/// What a Judgment's working set should contain.
struct ContextQuery {
    std::vector<ObjectId> knowledge_scopes;  ///< Knowledge scopes to read (Read capability needed).
    std::vector<ObjectId> memory_spaces;     ///< Memory spaces to recall from (Read capability needed).
    Pattern pattern;                         ///< Applied to both sources.
    Instant now{0};                          ///< Knowledge as believed now, both as valid now.
    core::Budget budget;                     ///< memory_bytes and tokens bound the view.
    /// Explicit relevance tags: Claims with these predicates rank first.
    std::vector<std::string> relevant_predicates;
    /// When set (and the service has an Embedder), rank by similarity to this text next.
    std::optional<std::string> semantic_text;
    /// When non-empty, only these Claims (still read under the requester's capabilities), for a
    /// Step that must judge exactly the records it names, such as the intent a user just typed.
    std::vector<ClaimId> only;
    /// When set, each Knowledge scope gives only the Claims on this path (still filtered by
    /// `pattern`), as believed now, and nearer hops rank first after relevance tags. Memory
    /// spaces are unaffected (their Claims count as hop 0).
    std::optional<ContextPath> path;
    /// When set, each Memory space contributes at most this many records before ranking: those
    /// most similar to `semantic_text` (with an Embedder), then newest, then lowest id, the same
    /// order the ranker falls back to. Knowledge scopes are not capped.
    std::optional<std::size_t> memory_top_k;
    /// When non-empty, Memory spaces contribute only records of these kinds (M2.52), filtered
    /// inside Memory before ranking and before memory_top_k. Knowledge scopes are unaffected.
    std::vector<std::string> memory_kinds;
};

/// What one Claim costs inside a view. Deterministic, so a replay charges the same.
struct ContextCost {
    std::uint64_t bytes{0};
    std::uint64_t tokens{0};

    constexpr bool operator==(const ContextCost&) const = default;
};

/// What a view was built from (`ContextService::sources`, M2.95): its Goal and Step, and the
/// Knowledge scopes and Memory spaces `assemble` read for it, each once, ascending.
struct ViewSources {
    GoalId goal;
    core::StepId step;
    std::vector<ObjectId> knowledge_scopes;
    std::vector<ObjectId> memory_spaces;
};

/// Why one candidate Claim is in a view, or was left out: the ranking keys `assemble` used and
/// whether it fit the budget. Ids and ranking keys only, never content.
struct ContextReason {
    ClaimId id;
    std::size_t rank{0};     ///< Position in the ranking, 0 first.
    bool relevant{false};    ///< Its predicate is one of the query's relevance tags.
    std::size_t hop{0};      ///< Along a ContextPath, the hop that reached it (0 first); else 0.
    float similarity{0.0F};  ///< To the query text; 0 without an Embedder or text.
    Instant recorded_at{0};  ///< The recency key.
    ContextCost cost;
    bool included{false};  ///< False when it was cut for budget.
};

/// One stale source of a view (M2.67) and why it went, so a refresh can tell the Goal what changed.
struct StaleSource {
    enum class Why : std::uint8_t {
        Forgotten,    ///< A Memory record that was erased (forgotten, expired, or its space closed).
        Retracted,    ///< A Knowledge Claim that was retracted; `reason` says why.
        Unavailable,  ///< A Knowledge Claim no longer believed for a reason `caps` cannot see (e.g. lost Read).
    };
    ClaimId id;
    Why why{Why::Unavailable};
    std::optional<RetractionReason> reason = std::nullopt;  ///< Retracted only.
    /// The audit record that made it stale (M2.81): the tombstone (Forgotten) or the retracting
    /// Step's decision (Retracted). Nullopt for Unavailable.
    std::optional<core::AuditId> audit = std::nullopt;
};

enum class ContextError : std::uint8_t {
    MissingCapability,
    UnknownSource,
    AuditUnavailable,  ///< record_to's audit log refused the view's record, so no view was made (M2.42).
    NotAViewRecord,    ///< verify was given a record that is not a Committed context.assemble record (M2.46).
    UnknownView,       ///< refresh named a view that does not exist (released) (M2.61).
};

/// One view of `ContextService::refresh_goal` (M2.74): the view it was, and the view that
/// replaces it (the same id when it was current) or why it could not be rebuilt.
struct ViewRefresh {
    ViewId from;
    std::expected<ViewId, ContextError> to;
};

/// The Context service: budgeted, short-lived working sets for one Step of one Goal.
///
/// `assemble` pulls copies of Claims from Knowledge and Memory under the requester's own
/// capabilities, ranks them deterministically (relevance tags, then path hop, then similarity to the
/// query text when an Embedder is present, then recency, then id), and keeps
/// the ranked Claims that fit the byte and token budget. The bytes and tokens are charged to the
/// Goal like CPU time. A view lives until `release` or until its Step ends.
///
/// Only this service holds a core::AssemblyKey, so only `assemble` makes views that
/// sim::run_goal accepts: it is the only path from storage into a Judge whose output is acted on.
/// TODO(roadmap M5.8): the ranker becomes a Tunable.
class ContextService {
public:
    ContextService(const KnowledgeService& knowledge, const MemoryService& memory)
        : knowledge_(&knowledge), memory_(&memory) {}
    ContextService(const KnowledgeService& knowledge, const MemoryService& memory, const Embedder& embedder)
        : knowledge_(&knowledge), memory_(&memory), embedder_(&embedder) {}

    /// Adds context.assemble and context.release.
    static bool register_contracts(core::ContractRegistry& registry);

    /// The estimate: bytes of the Claim, and one token per four bytes of its text plus one.
    [[nodiscard]] static ContextCost cost(const Claim& claim);
    /// What `assemble` charges for `claim`: `cost`, with tokens counted by the model's tokenizer
    /// (plus one per Claim for its framing) once `use_tokenizer` gave one.
    [[nodiscard]] ContextCost charge(const Claim& claim) const;
    /// Counts tokens with the tokenizer of the model that will read the views. Must outlive the service.
    /// TODO(roadmap M5.7): taken from the model manager with the Judge's model.
    void use_tokenizer(const nn::BpeTokenizer& tokenizer) { tokenizer_ = &tokenizer; }

    /// Records every assembled view in `audit` (M2.42): a Committed context.assemble record for
    /// the Goal and Step whose `args` is the view's digest, so a replay can check that it rebuilt
    /// the same view. If the append fails, `assemble` makes no view. Must outlive the service.
    void record_to(core::AuditLog& audit) { audit_ = &audit; }

    /// The digest of a view's contents: SHA-256 over each chosen Claim's id, record time and
    /// cost, in view order. Independent of view ids, so equal selections have equal digests.
    [[nodiscard]] static core::Digest digest_of(std::span<const Claim> claims, std::span<const ContextCost> costs);
    /// The digest of a live view; nullopt once it is released.
    [[nodiscard]] std::optional<core::Digest> digest(ViewId id) const;

    /// context.assemble.
    std::expected<ViewId, ContextError> assemble(const core::CapSet& caps, GoalId goal, core::StepId step,
                                                 const ContextQuery& query);

    /// The replay check (M2.46): selects what `assemble` would for `query` under `caps` and
    /// reports whether its digest equals the one `record` audited. Makes no view, charges no Goal
    /// and appends nothing. The query, including `now`, must be the one the view was built from.
    [[nodiscard]] std::expected<bool, ContextError> verify(const core::CapSet& caps, const core::AuditRecord& record,
                                                           const ContextQuery& query) const;

    [[nodiscard]] const core::ContextView* view(ViewId id) const;

    /// Refreshes a live view (M2.61): when `stale(caps, id)` is empty it returns `id` and changes
    /// nothing; otherwise it assembles `query` for the view's Goal and Step (charged and audited
    /// like any assemble), then releases the old view and returns the new one. If assembling
    /// fails, the old view stays.
    std::expected<ViewId, ContextError> refresh(const core::CapSet& caps, ViewId id, const ContextQuery& query);

    /// Refreshes every live view of `goal` (M2.74) with `query`, each for its own Step and
    /// exactly as `refresh` does, in view id order. A view whose rebuild fails stays as it was and
    /// its entry carries the error; the other views are still refreshed. Empty when the Goal has
    /// no live view.
    std::vector<ViewRefresh> refresh_goal(const core::CapSet& caps, GoalId goal, const ContextQuery& query);

    /// The Claims of a live view that are no longer current for `caps` (M2.59), by id: Memory
    /// records that were erased (forgotten, expired, or their space closed), and Knowledge Claims
    /// that are no longer believed or that `caps` can no longer read. The view itself is a
    /// snapshot and keeps them; a caller rebuilds it when this is not empty. Nullopt once the
    /// view is released.
    [[nodiscard]] std::optional<std::vector<ClaimId>> stale(const core::CapSet& caps, ViewId id) const;
    /// The same stale sources as `stale`, in the same order, each with why it went (M2.67).
    [[nodiscard]] std::optional<std::vector<StaleSource>> stale_sources(const core::CapSet& caps, ViewId id) const;
    /// What a live view was built from (M2.95), so a scope's or space's reads can be traced to
    /// the Goal that caused them; nullopt once the view is released.
    [[nodiscard]] std::optional<ViewSources> sources(ViewId id) const;
    /// The live views that read `source` (a Knowledge scope or a Memory space), by view id (M2.95).
    [[nodiscard]] std::vector<ViewId> readers(ObjectId source) const;

    /// Every candidate the requester could read, in rank order, with why it was kept or cut.
    /// Nullptr once the view is released.
    [[nodiscard]] const std::vector<ContextReason>* explain(ViewId id) const;

    /// Runs `judge` over a live view. The Context service, not the Judge, sets the Proposal's
    /// label: it is at least as tainted as the whole view, whatever the Judge claims. A Proposal
    /// that cites a Claim outside the view is refused.
    template <core::Judge J>
    std::expected<core::Proposal<typename J::output_type>, core::JudgeError> run(ViewId id, J& judge,
                                                                                 core::Budget budget) const {
        const core::ContextView* live = view(id);
        if (live == nullptr) {
            return std::unexpected(core::JudgeError{core::JudgeErrorCode::Internal, "no such context view"});
        }
        // The Judge sees an owned snapshot: it may hold this service and release the view
        // mid-judgment, and nothing here may then read the freed view.
        const core::ContextView snapshot = *live;
        auto proposal = judge.judge(snapshot, budget);
        if (!proposal) {
            return proposal;
        }
        if (view(id) == nullptr) {
            return std::unexpected(
                core::JudgeError{core::JudgeErrorCode::Internal, "context view released during judgment"});
        }
        for (const ClaimId cited : proposal->justification) {
            if (!std::ranges::any_of(snapshot.claims(), [&](const Claim& c) { return c.id == cited; })) {
                return std::unexpected(
                    core::JudgeError{core::JudgeErrorCode::Internal, "justification cites a claim outside the view"});
            }
        }
        proposal->label = proposal->label.join(snapshot.label());
        return proposal;
    }

    /// context.release. False if the view does not exist (already released).
    bool release(ViewId id);

    /// Releases every view of a Step; called when the Step ends.
    void end_step(core::StepId step);

    /// Releases every view assembled for `goal`; called when the Goal ends (M2.34). Returns how many.
    std::size_t end_goal(GoalId goal);

    [[nodiscard]] ContextCost charged(GoalId goal) const;
    [[nodiscard]] std::size_t live_views() const noexcept { return views_.size(); }

private:
    /// What `assemble` chose for a query, before anything is recorded or charged.
    struct Selection {
        std::vector<Claim> chosen;
        std::vector<ContextCost> costs;
        std::vector<ContextReason> reasons;
        ContextCost used;
    };
    [[nodiscard]] std::expected<Selection, ContextError> select(const core::CapSet& caps,
                                                                const ContextQuery& query) const;

    struct Entry {
        GoalId goal;
        core::StepId step;
        core::ContextView view;
        std::vector<ContextReason> reasons;
        core::Digest digest{};
        ViewSources sources;  ///< M2.95.
    };

    const KnowledgeService* knowledge_;
    const MemoryService* memory_;
    const Embedder* embedder_{nullptr};
    const nn::BpeTokenizer* tokenizer_{nullptr};
    core::AuditLog* audit_{nullptr};
    std::uint64_t next_view_{1};
    std::map<ViewId, Entry> views_;
    std::map<GoalId, ContextCost> charged_;
};

}  // namespace aios::services
