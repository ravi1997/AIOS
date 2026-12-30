#include "aios/services/knowledge.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "aios/services/authorization.hpp"

namespace aios::services {

using core::Authorized;
using core::EffectClass;
using core::Rights;
using core::StepSpec;
using Code = KnowledgeError::Code;

namespace {

constexpr core::Instant kEndOfTime = std::numeric_limits<core::Instant>::max();
constexpr const char* kQuery = "knowledge.query";
constexpr const char* kAssert = "knowledge.assert";
constexpr const char* kRetract = "knowledge.retract";
constexpr const char* kPromote = "knowledge.promote";
constexpr const char* kCreateScope = "knowledge.create_scope";
constexpr const char* kCloseScope = "knowledge.close_scope";
constexpr const char* kMoveScope = "knowledge.move_scope";
constexpr const char* kAdoptScope = "knowledge.adopt_scope";
constexpr const char* kRestore = "knowledge.restore";
constexpr const char* kExportScope = "knowledge.export_scope";
constexpr const char* kDeclare = "knowledge.declare_single_valued";
constexpr Rights kAllRights =
    Rights::Read | Rights::Write | Rights::Create | Rights::Delete | Rights::Send | Rights::Export | Rights::Delegate;

core::ServiceContract contract(const char* id, EffectClass effect, core::Reversibility floor, Rights required) {
    core::ServiceContract c;
    c.id = id;
    c.version = core::SemVer{0, 1, 0};
    // Only trusted data enters without approval; a tainted Claim argument makes the Governor ask.
    c.args = {core::ArgSpec{"claim", false, core::kTrusted}};
    c.effect = effect;
    c.floor = floor;
    c.required = required;
    c.cost_bound = core::Budget{1, 0, 0};
    return c;
}

std::unexpected<KnowledgeError> fail(Code code) {
    return std::unexpected(KnowledgeError{code, std::nullopt});
}

}  // namespace

std::string object_ref(ObjectId id) {
    return "@" + std::to_string(id.v);
}

std::optional<ObjectId> parse_object_ref(std::string_view object) {
    if (object.size() < 2 || object.front() != '@') {
        return std::nullopt;
    }
    std::uint64_t v = 0;
    const char* first = object.data() + 1;
    const char* last = object.data() + object.size();
    const auto [ptr, ec] = std::from_chars(first, last, v);
    if (ec != std::errc{} || ptr != last) {
        return std::nullopt;
    }
    return ObjectId{v};
}

bool KnowledgeService::register_contracts(core::ContractRegistry& registry) {
    using core::Reversibility;
    for (const char* id : {kQuery, kAssert, kRetract, kPromote, kCreateScope, kDeclare, kCloseScope, kExportScope,
                           kMoveScope, kAdoptScope, kRestore}) {
        if (registry.find(id) != nullptr) {
            return false;
        }
    }
    registry.add(contract(kQuery, EffectClass::ReadLocal, Reversibility::Pure, Rights::Read));
    registry.add(contract(kAssert, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Create));
    registry.add(contract(kRetract, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Write));
    registry.add(contract(kPromote, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Create));
    core::ServiceContract create =
        contract(kCreateScope, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Create);
    create.args = {core::ArgSpec{"scope", false, core::kTrusted}};
    registry.add(std::move(create));
    core::ServiceContract declare =
        contract(kDeclare, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Write);
    declare.args = {core::ArgSpec{"predicate", false, core::kTrusted}};
    registry.add(std::move(declare));
    core::ServiceContract close =
        contract(kCloseScope, EffectClass::WriteLocal, Reversibility::Irreversible, Rights::Delegate);
    close.args = {core::ArgSpec{"scope", false, core::kTrusted}};
    registry.add(std::move(close));
    core::ServiceContract exporter = contract(kExportScope, EffectClass::ReadLocal, Reversibility::Pure, Rights::Read);
    exporter.args = {core::ArgSpec{"scope", false, core::kTrusted}};
    registry.add(std::move(exporter));
    core::ServiceContract move =
        contract(kMoveScope, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Delegate);
    move.args = {core::ArgSpec{"scope", false, core::kTrusted}};
    registry.add(std::move(move));
    core::ServiceContract adopt =
        contract(kAdoptScope, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Create);
    adopt.args = {core::ArgSpec{"scope", false, core::kTrusted}};
    registry.add(std::move(adopt));
    // Restoring undoes a user's retraction others may have acted on: the user approves it (M2.69).
    registry.add(contract(kRestore, EffectClass::WriteLocal, Reversibility::Compensable, Rights::Write));
    return true;
}

std::string KnowledgeService::payload_for(ClaimId id) {
    return claim_payload(id);
}

std::string KnowledgeService::promote_payload(ClaimId source, ClaimId new_id) {
    return claim_payload(source) + "->" + claim_payload(new_id);
}

std::string KnowledgeService::restore_payload(ClaimId target, ClaimId new_id) {
    return "restore:" + claim_payload(target) + "->" + claim_payload(new_id);
}

std::expected<void, KnowledgeError> KnowledgeService::restore(const Authorized<StepSpec>& auth, ClaimId target,
                                                              ClaimId new_id, Instant now) {
    // Check everything before marking the effect applied.
    const core::Effect* named = find_effect(auth, kRestore, restore_payload(target, new_id));
    if (named == nullptr) {
        return fail(Code::NotAuthorized);
    }
    const Claim* old = log_.find(target);
    if (old == nullptr || scope_of_.at(target) != named->target) {
        return fail(Code::UnknownClaim);
    }
    const auto note = retracted_.find(target);
    if (note == retracted_.end() || note->second.reason.kind() != RetractionReason::Kind::User ||
        restored_.contains(target)) {
        return fail(Code::NotRestorable);
    }
    // Restoring reintroduces the Claim as believed, so the Governor must have seen its taint
    // (and therefore asked the user), exactly as assert and promote require.
    const bool tainted = old->label.tainted() || old->status == core::EpistemicStatus::ModelInferred;
    if (tainted && !named->argument_label.tainted()) {
        return fail(Code::LabelMismatch);
    }
    // Its Knowledge evidence must still be believed, or the restored Claim would outlive it.
    for (const ClaimId cited : old->provenance.evidence_claims) {
        if (scope_of_.contains(cited) && !log_.believed(cited, kEndOfTime)) {
            return fail(Code::NotRestorable);
        }
    }
    Claim r = *old;
    r.id = new_id;
    r.recorded_at = now;
    r.supersedes.reset();
    if (const auto conflict = contradiction(r, named->target)) {
        return std::unexpected(KnowledgeError{Code::Contradiction, std::nullopt, conflict});
    }
    if (at_limit(named->target)) {
        return fail(Code::QuotaExceeded);
    }
    auto found = authorized(auth, kRestore, restore_payload(target, new_id));
    if (!found) {
        return std::unexpected(found.error());
    }
    // It cites the retraction it undoes, then the original's own evidence.
    r.provenance.step = auth.value().id;
    r.provenance.evidence_claims.insert(r.provenance.evidence_claims.begin(), note->second.retraction);
    r.label = old->label.join((*found)->argument_label);
    // A restored promotion retains the original Memory source, not the retraction's ID.
    // Each promoted Claim ID is unique in the log, so it has at most one promotion source.
    const auto origin =
        std::ranges::find_if(promoted_, [target](const auto& entry) { return entry.second.contains(target); });
    // Allocate the new index nodes before committing the Claim. A rejected append leaves
    // both indexes untouched; a committed Claim cannot lose its lineage through allocation.
    std::set<ClaimId> restored_entry{target};
    std::set<ClaimId> promoted_entry;
    if (origin != promoted_.end()) {
        promoted_entry.insert(new_id);
    }
    if (auto appended = append(std::move(r), named->target); !appended) {
        return appended;
    }
    if (origin != promoted_.end()) {
        origin->second.merge(promoted_entry);
    }
    restored_.merge(restored_entry);
    return {};
}

std::expected<Claim, KnowledgeError> KnowledgeService::find(const core::CapSet& caps, ClaimId id) const {
    const Claim* c = log_.find(id);
    if (c == nullptr || !grants_live(*caps_, caps, scope_of_.at(id), Rights::Read)) {
        return fail(Code::UnknownClaim);
    }
    note_read(scope_of_.at(id));
    return *c;
}

void KnowledgeService::note_read(ObjectId scope) const {
    if (!read_clock_) {
        return;
    }
    const Instant now = read_clock_();
    auto [at, fresh] = last_read_.try_emplace(scope, now);
    if (!fresh) {
        at->second = std::max(at->second, now);
    }
}

std::expected<ScopeActivity, KnowledgeError> KnowledgeService::scope_activity_tree(const core::CapSet& caps,
                                                                                   ObjectId scope) const {
    if (!root_of_scope_.contains(scope)) {
        return fail(Code::UnknownScope);
    }
    auto out = scope_activity(caps, scope);
    if (!out) {
        return out;
    }
    const auto later = [](std::optional<Instant>& slot, const std::optional<Instant>& t) {
        if (t) {
            slot = std::max(slot.value_or(*t), *t);
        }
    };
    for (const ScopeEntry& under : list_scopes(caps, scope)) {
        if (const auto a = scope_activity(caps, under.scope); a) {
            later(out->last_assert, a->last_assert);
            later(out->last_retraction, a->last_retraction);
            later(out->last_read, a->last_read);
        }
    }
    return out;
}

std::expected<ScopeActivity, KnowledgeError> KnowledgeService::scope_activity(const core::CapSet& caps,
                                                                              ObjectId scope) const {
    if (!grants_live(*caps_, caps, scope, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    std::set<ClaimId> retractions;
    for (const auto& [target, note] : retracted_) {
        retractions.insert(note.retraction);
    }
    ScopeActivity out;
    const auto later = [](std::optional<Instant>& slot, Instant t) { slot = std::max(slot.value_or(t), t); };
    for (const auto& [id, in] : scope_of_) {
        if (in != scope) {
            continue;
        }
        const Instant at = log_.find(id)->recorded_at;
        later(retractions.contains(id) ? out.last_retraction : out.last_assert, at);
    }
    if (const auto read = last_read_.find(scope); read != last_read_.end()) {
        out.last_read = read->second;
    }
    return out;
}

std::expected<const core::Effect*, KnowledgeError> KnowledgeService::authorized(const Authorized<StepSpec>& auth,
                                                                                const char* contract,
                                                                                const std::string& payload) {
    const core::Effect* e = find_effect(auth, contract, payload);
    if (e == nullptr) {
        return fail(Code::NotAuthorized);
    }
    // Authority is checked again now, not trusted from decision time; a failure is audited.
    if (!governor_->revalidate(auth)) {
        // Audit integrity outranks everything: say so when that, not authority, stopped it.
        return fail(governor_->audit_exhausted() ? Code::AuditUnavailable : Code::MissingCapability);
    }
    if (!applied_.mark(auth, e)) {
        return fail(Code::AlreadyApplied);
    }
    return e;
}

std::expected<std::vector<Claim>, KnowledgeError> KnowledgeService::query(const core::CapSet& caps, ObjectId scope,
                                                                          const Pattern& pattern, AsOf t) const {
    if (!grants_live(*caps_, caps, scope, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    std::vector<Claim> out = log_.query(pattern, t);
    std::erase_if(out, [&](const Claim& c) { return scope_of_.at(c.id) != scope; });
    note_read(scope);
    return out;
}

std::expected<std::vector<ObjectId>, KnowledgeError> KnowledgeService::subjects_matching(
    const core::CapSet& caps, ObjectId scope, std::span<const Pattern> patterns, AsOf t) const {
    if (!grants_live(*caps_, caps, scope, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    std::set<ObjectId> result;
    bool first = true;
    for (const Pattern& p : patterns) {
        auto got = query(caps, scope, p, t);
        if (!got) {
            return std::unexpected(got.error());
        }
        std::set<ObjectId> these;
        for (const Claim& c : *got) {
            if (first || result.contains(c.subject)) {
                these.insert(c.subject);
            }
        }
        result = std::move(these);
        first = false;
        if (result.empty()) {
            break;
        }
    }
    return std::vector<ObjectId>(result.begin(), result.end());
}

bool KnowledgeService::use_embedder(const Embedder& embedder) {
    if (index_ && index_->embedder().model_hash() == embedder.model_hash()) {
        return false;
    }
    index_.emplace(embedder);
    index_stale_ = true;  // rebuilt from the log on the next semantic query
    return true;
}

std::optional<core::Digest> KnowledgeService::embedder_model() const {
    return index_ ? std::optional{index_->embedder().model_hash()} : std::nullopt;
}

std::expected<std::vector<Claim>, KnowledgeError> KnowledgeService::semantic_query(const core::CapSet& caps,
                                                                                   ObjectId scope,
                                                                                   std::string_view text, std::size_t k,
                                                                                   AsOf t) const {
    if (!grants_live(*caps_, caps, scope, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    if (!index_) {
        return fail(Code::NoEmbedder);
    }
    if (index_stale_) {
        index_->sync(log_);  // idempotent; throws (and stays stale) if the embedder still fails
        index_stale_ = false;
    }
    const auto visible = [&](ClaimId id) {
        const Claim* c = log_.find(id);
        return scope_of_.at(id) == scope && log_.believed(id, t.known_at) && c->valid_from <= t.valid_at &&
               (!c->valid_to || t.valid_at < *c->valid_to);
    };
    std::vector<Claim> out;
    for (const VectorHit& hit : index_->search(text, k, visible)) {
        out.push_back(*log_.find(hit.id));
    }
    note_read(scope);
    return out;
}

std::expected<void, KnowledgeError> KnowledgeService::assert_claim(const Authorized<StepSpec>& auth, Claim claim) {
    auto found = authorized(auth, kAssert, payload_for(claim.id));
    if (!found) {
        return std::unexpected(found.error());
    }
    const core::Effect* e = *found;
    if (claim.status == core::EpistemicStatus::ModelInferred) {
        return fail(Code::ModelInferredRejected);
    }
    if (claim.label.tainted() && !e->argument_label.tainted()) {
        return fail(Code::LabelMismatch);
    }
    if (claim.supersedes) {
        return fail(Code::NotAuthorized);  // superseding needs knowledge.retract (Write), not Create
    }
    if (const auto conflict = contradiction(claim, e->target)) {
        return std::unexpected(KnowledgeError{Code::Contradiction, std::nullopt, conflict});
    }
    if (at_limit(e->target)) {
        return fail(Code::QuotaExceeded);
    }
    return append(std::move(claim), e->target);
}

std::optional<ClaimId> KnowledgeService::contradiction(const Claim& claim, ObjectId scope) const {
    if (!single_valued(scope, claim.predicate)) {
        return std::nullopt;
    }
    constexpr Instant kOpen = UINT64_MAX;
    const Instant from = claim.valid_from;
    const Instant to = claim.valid_to.value_or(kOpen);
    for (const Claim& old : log_.history(claim.subject)) {
        if (old.predicate != claim.predicate || old.object == claim.object || scope_of_.at(old.id) != scope ||
            !log_.believed(old.id, kOpen)) {
            continue;
        }
        const Instant old_to = old.valid_to.value_or(kOpen);
        if (old.valid_from < to && from < old_to) {  // half-open intervals overlap
            return old.id;
        }
    }
    return std::nullopt;
}

std::expected<void, KnowledgeError> KnowledgeService::retract(const Authorized<StepSpec>& auth, ClaimId target,
                                                              ClaimId retraction_id, Instant now,
                                                              RetractionReason reason) {
    if (reason.kind() == RetractionReason::Kind::ScopeClosed) {
        return fail(Code::NotAuthorized);
    }
    auto found = authorized(auth, kRetract, payload_for(target));
    if (!found) {
        return std::unexpected(found.error());
    }
    const core::Effect* e = *found;
    const Claim* old = log_.find(target);
    if (old == nullptr || scope_of_.at(target) != e->target) {
        return fail(Code::UnknownClaim);
    }
    if (const auto live = live_dependents(target); !live.empty()) {
        return std::unexpected(KnowledgeError{Code::DependentsLive, std::nullopt, live.front()});
    }
    Claim r = *old;
    r.id = retraction_id;
    r.valid_to = r.valid_from;  // empty interval: never valid
    r.recorded_at = now;
    r.status = core::EpistemicStatus::UserAsserted;
    r.confidence.reset();
    r.provenance = core::Provenance{auth.value().id, {target}, {}};
    r.label = old->label.join(e->argument_label);  // it repeats the target's content
    r.supersedes = target;
    if (auto appended = append(std::move(r), e->target); !appended) {
        return appended;
    }
    retracted_.insert_or_assign(target, RetractionNote{retraction_id, reason, auth.audit()});
    return {};
}

std::expected<void, KnowledgeError> KnowledgeService::promote(const Authorized<StepSpec>& auth, const Claim& source,
                                                              ClaimId new_id, Instant now) {
    auto found = authorized(auth, kPromote, promote_payload(source.id, new_id));
    if (!found) {
        return std::unexpected(found.error());
    }
    const core::Effect* e = *found;
    // A model inference is untrusted data however it is labelled, so the Governor must have seen
    // a tainted argument (and therefore required approval).
    const bool tainted = source.label.tainted() || source.status == core::EpistemicStatus::ModelInferred;
    if (tainted && !e->argument_label.tainted()) {
        return fail(Code::LabelMismatch);
    }
    Claim p = source;
    p.id = new_id;
    p.recorded_at = now;
    p.provenance = core::Provenance{auth.value().id, {source.id}, {}};
    for (const ClaimId cited : source.provenance.evidence_claims) {
        if (!std::ranges::contains(p.provenance.evidence_claims, cited)) {
            p.provenance.evidence_claims.push_back(cited);
        }
    }
    p.label = tainted ? core::kUntrusted : source.label;
    p.supersedes.reset();
    if (const auto conflict = contradiction(p, e->target)) {
        return std::unexpected(KnowledgeError{Code::Contradiction, std::nullopt, conflict});
    }
    if (at_limit(e->target)) {
        return fail(Code::QuotaExceeded);
    }
    auto added = append(std::move(p), e->target);
    if (added) {
        promoted_[source.id].insert(new_id);
    }
    return added;
}

std::vector<ClaimId> KnowledgeService::promotion_sources(const core::CapSet& caps) const {
    std::vector<ClaimId> out;
    for (const auto& entry : promoted_) {
        if (!promoted_from(caps, entry.first).empty()) {
            out.push_back(entry.first);
        }
    }
    return out;
}

std::vector<Promotion> KnowledgeService::promoted_from(const core::CapSet& caps, ClaimId source) const {
    std::vector<Promotion> out;
    const auto it = promoted_.find(source);
    if (it == promoted_.end()) {
        return out;
    }
    for (const ClaimId id : it->second) {
        const Claim* c = log_.find(id);
        const bool empty_interval = c->valid_to && *c->valid_to == c->valid_from;
        const ObjectId scope = scope_of_.at(id);
        if (!empty_interval && !log_.superseded_by(id, kEndOfTime) && grants_live(*caps_, caps, scope, Rights::Read)) {
            out.push_back(Promotion{*c, scope});
        }
    }
    return out;
}

std::expected<std::vector<ObjectId>, KnowledgeError> KnowledgeService::follow(const core::CapSet& caps, ObjectId scope,
                                                                              ObjectId start,
                                                                              std::span<const std::string> path,
                                                                              AsOf t) const {
    if (!grants_live(*caps_, caps, scope, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    std::set<ObjectId> frontier{start};
    for (const std::string& predicate : path) {
        std::set<ObjectId> next;
        for (const ObjectId subject : frontier) {
            auto got = query(caps, scope, Pattern{subject, predicate, std::nullopt}, t);
            if (!got) {
                return std::unexpected(got.error());
            }
            for (const Claim& c : *got) {
                if (const auto target = parse_object_ref(c.object)) {
                    next.insert(*target);
                }
            }
        }
        frontier = std::move(next);
        if (frontier.empty()) {
            break;
        }
    }
    return std::vector<ObjectId>(frontier.begin(), frontier.end());
}

std::expected<std::vector<std::vector<Claim>>, KnowledgeError> KnowledgeService::path_hops(
    const core::CapSet& caps, ObjectId scope, ObjectId start, std::span<const std::string> path, AsOf t) const {
    if (!grants_live(*caps_, caps, scope, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    std::vector<std::vector<Claim>> hops;
    std::set<ClaimId> seen;
    std::set<ObjectId> frontier{start};
    for (const std::string& predicate : path) {
        std::vector<Claim>& walked = hops.emplace_back();
        std::set<ObjectId> next;
        for (const ObjectId subject : frontier) {
            auto got = query(caps, scope, Pattern{subject, predicate, std::nullopt}, t);
            if (!got) {
                return std::unexpected(got.error());
            }
            for (Claim& c : *got) {
                const auto target = parse_object_ref(c.object);
                if (!target) {
                    continue;
                }
                next.insert(*target);
                if (seen.insert(c.id).second) {
                    walked.push_back(std::move(c));
                }
            }
        }
        frontier = std::move(next);
        if (frontier.empty()) {
            break;
        }
    }
    return hops;
}

std::expected<std::vector<Claim>, KnowledgeError> KnowledgeService::path_claims(const core::CapSet& caps,
                                                                                ObjectId scope, ObjectId start,
                                                                                std::span<const std::string> path,
                                                                                AsOf t) const {
    auto hops = path_hops(caps, scope, start, path, t);
    if (!hops) {
        return std::unexpected(hops.error());
    }
    std::vector<Claim> walked;
    for (std::vector<Claim>& hop : *hops) {
        std::ranges::move(hop, std::back_inserter(walked));
    }
    return walked;
}

std::vector<ClaimId> KnowledgeService::live_dependents(ClaimId id) const {
    std::vector<ClaimId> out;
    for (const Claim& c : log_.claims()) {
        const bool empty_interval = c.valid_to && *c.valid_to == c.valid_from;
        if (c.id != id && !empty_interval && !log_.superseded_by(c.id, kEndOfTime) &&
            std::ranges::contains(c.provenance.evidence_claims, id)) {
            out.push_back(c.id);
        }
    }
    return out;
}

std::expected<std::vector<ClaimId>, KnowledgeError> KnowledgeService::dependents(const core::CapSet& caps,
                                                                                 ClaimId id) const {
    const auto scope = scope_of_.find(id);
    if (scope == scope_of_.end()) {
        return fail(Code::UnknownClaim);
    }
    if (!grants_live(*caps_, caps, scope->second, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    std::vector<ClaimId> out;
    for (const ClaimId d : live_dependents(id)) {
        if (grants_live(*caps_, caps, scope_of_.at(d), Rights::Read)) {
            out.push_back(d);
        }
    }
    std::ranges::sort(out);
    return out;
}

std::optional<ObjectId> KnowledgeService::scope_of(const core::CapSet& caps, ClaimId id) const {
    const auto scope = scope_of_.find(id);
    if (scope == scope_of_.end() || !grants_live(*caps_, caps, scope->second, Rights::Read)) {
        return std::nullopt;
    }
    return scope->second;
}

std::optional<ScopedClaim> KnowledgeService::believed(const core::CapSet& caps, ClaimId id) const {
    const auto scope = scope_of_.find(id);
    if (scope == scope_of_.end() || !grants_live(*caps_, caps, scope->second, Rights::Read)) {
        return std::nullopt;
    }
    const Claim* c = log_.find(id);
    const bool empty_interval = c->valid_to && *c->valid_to == c->valid_from;
    if (empty_interval || log_.superseded_by(id, kEndOfTime)) {
        return std::nullopt;
    }
    return ScopedClaim{*c, scope->second};
}

std::expected<std::vector<WhyStep>, KnowledgeError> KnowledgeService::why(const core::CapSet& caps, ClaimId id) const {
    const auto scope = scope_of_.find(id);
    if (scope == scope_of_.end()) {
        return fail(Code::UnknownClaim);
    }
    if (!grants_live(*caps_, caps, scope->second, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    std::vector<WhyStep> chain;
    std::set<ClaimId> seen{id};
    std::deque<ClaimId> next{id};
    while (!next.empty()) {
        const ClaimId at = next.front();
        next.pop_front();
        WhyStep step{at, std::nullopt, {}};
        const auto in = scope_of_.find(at);
        if (in != scope_of_.end() && grants_live(*caps_, caps, in->second, Rights::Read)) {
            step.claim = *log_.find(at);
            step.cites = step.claim->provenance.evidence_claims;
            if (const auto note = retracted_.find(at); note != retracted_.end()) {
                step.retracted = note->second;
            }
            for (const ClaimId cited : step.cites) {
                if (seen.insert(cited).second) {
                    next.push_back(cited);
                }
            }
        }
        chain.push_back(std::move(step));
    }
    return chain;
}

std::optional<RetractionNote> KnowledgeService::retraction(const core::CapSet& caps, ClaimId id) const {
    const auto note = retracted_.find(id);
    if (note == retracted_.end() || !grants_live(*caps_, caps, scope_of_.at(id), Rights::Read)) {
        return std::nullopt;
    }
    return note->second;
}

std::expected<std::vector<RetractedClaim>, KnowledgeError> KnowledgeService::retractions(
    const core::CapSet& caps, ObjectId scope, Instant since, std::span<const RetractionReason::Kind> kinds) const {
    if (!grants_live(*caps_, caps, scope, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    std::vector<RetractedClaim> out;
    for (const auto& [target, note] : retracted_) {
        const Claim* by = log_.find(note.retraction);
        const bool wanted = kinds.empty() || std::ranges::find(kinds, note.reason.kind()) != kinds.end();
        if (scope_of_.at(target) == scope && by->recorded_at >= since && wanted) {
            out.push_back(RetractedClaim{*log_.find(target), note, by->recorded_at, scope});
        }
    }
    std::ranges::sort(out, [](const RetractedClaim& a, const RetractedClaim& b) {
        return a.at != b.at ? a.at < b.at : a.claim.id < b.claim.id;
    });
    return out;
}

std::expected<std::vector<RetractedClaim>, KnowledgeError> KnowledgeService::retractions_tree(
    const core::CapSet& caps, ObjectId scope, Instant since, std::span<const RetractionReason::Kind> kinds) const {
    if (!root_of_scope_.contains(scope)) {
        return fail(Code::UnknownScope);
    }
    if (!grants_live(*caps_, caps, scope, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    std::map<ObjectId, std::vector<ObjectId>> children;
    for (const auto& [child, parent] : parent_of_) {
        children[parent].push_back(child);
    }
    std::vector<RetractedClaim> out;
    std::vector<ObjectId> pending{scope};
    while (!pending.empty()) {
        const ObjectId at = pending.back();
        pending.pop_back();
        if (const auto it = children.find(at); it != children.end()) {
            pending.insert(pending.end(), it->second.begin(), it->second.end());
        }
        if (auto listed = retractions(caps, at, since, kinds); listed) {
            out.insert(out.end(), std::make_move_iterator(listed->begin()), std::make_move_iterator(listed->end()));
        }  // otherwise no Read on it: skipped
    }
    std::ranges::sort(out, [](const RetractedClaim& a, const RetractedClaim& b) {
        return a.at != b.at ? a.at < b.at : a.claim.id < b.claim.id;
    });
    return out;
}

std::expected<RetractionPage, KnowledgeError> KnowledgeService::retractions_page(
    const core::CapSet& caps, ObjectId scope, Instant since, std::size_t limit, std::optional<RetractionCursor> after,
    std::span<const RetractionReason::Kind> kinds) const {
    auto all = retractions(caps, scope, since, kinds);
    if (!all) {
        return std::unexpected(all.error());
    }
    // retractions already orders by (retraction time, Claim id), so a page is a contiguous run.
    auto first = all->begin();
    if (after) {
        first = std::ranges::find_if(*all, [&](const RetractedClaim& r) {
            return std::pair{r.at, r.claim.id} > std::pair{after->at, after->id};
        });
    }
    RetractionPage page;
    const auto remaining = static_cast<std::size_t>(std::distance(first, all->end()));
    const std::size_t take = std::min(limit, remaining);
    page.entries.assign(std::make_move_iterator(first),
                        std::make_move_iterator(first + static_cast<std::ptrdiff_t>(take)));
    page.more = take < remaining;
    if (limit == 0) {
        page.next = after;  // asked for nothing: resume where this page was asked to start
    } else if (page.more) {
        page.next = RetractionCursor{page.entries.back().at, page.entries.back().claim.id};
    }
    return page;
}

std::vector<ScopeEntry> KnowledgeService::list_scopes(const core::CapSet& caps, ObjectId under) const {
    std::map<ObjectId, std::vector<ObjectId>> children;  // parent_of_ is ordered, so each list is by id
    for (const auto& [scope, parent] : parent_of_) {
        children[parent].push_back(scope);
    }
    const auto counts = believed_by_scope();
    std::vector<ScopeEntry> out;
    // Pre-order walk with an explicit stack; children are pushed in reverse so the lowest id comes first.
    std::vector<ObjectId> stack;
    const auto push_children = [&](ObjectId parent) {
        if (const auto it = children.find(parent); it != children.end()) {
            stack.insert(stack.end(), it->second.rbegin(), it->second.rend());
        }
    };
    push_children(under);
    std::set<ObjectId> seen;  // parent_of_ has no cycles; this keeps the walk finite regardless
    while (!stack.empty()) {
        const ObjectId scope = stack.back();
        stack.pop_back();
        if (!seen.insert(scope).second) {
            continue;
        }
        if (grants_live(*caps_, caps, scope, Rights::Read)) {
            const auto limit = claim_limit_.find(scope);
            const auto count = counts.find(scope);
            out.push_back(ScopeEntry{scope, parent_of_.at(scope), count == counts.end() ? 0U : count->second,
                                     limit == claim_limit_.end() ? std::nullopt : std::optional{limit->second}});
        }
        push_children(scope);
    }
    return out;
}

std::vector<ScopeEntry> KnowledgeService::list_scopes(const core::CapSet& caps) const {
    std::vector<ScopeEntry> out;
    const auto counts = believed_by_scope();
    for (const auto& [scope, parent] : parent_of_) {
        if (grants_live(*caps_, caps, scope, Rights::Read)) {
            const auto limit = claim_limit_.find(scope);
            const auto count = counts.find(scope);
            out.push_back(ScopeEntry{scope, parent, count == counts.end() ? 0U : count->second,
                                     limit == claim_limit_.end() ? std::nullopt : std::optional{limit->second}});
        }
    }
    return out;
}

std::map<ObjectId, std::size_t> KnowledgeService::believed_by_scope() const {
    std::map<ObjectId, std::size_t> counts;
    for (const auto& [id, in] : scope_of_) {
        const Claim* c = log_.find(id);
        const bool empty_interval = c->valid_to && *c->valid_to == c->valid_from;
        if (!empty_interval && !log_.superseded_by(id, kEndOfTime)) {
            ++counts[in];
        }
    }
    return counts;
}

std::size_t KnowledgeService::believed_in(ObjectId scope) const {
    std::size_t n = 0;
    for (const auto& [id, in] : scope_of_) {
        const Claim* c = log_.find(id);
        const bool empty_interval = c->valid_to && *c->valid_to == c->valid_from;
        n += (in == scope && !empty_interval && !log_.superseded_by(id, kEndOfTime)) ? 1U : 0U;
    }
    return n;
}

bool KnowledgeService::at_limit(ObjectId scope) const {
    const auto limit = claim_limit_.find(scope);
    return limit != claim_limit_.end() && believed_in(scope) >= limit->second;
}

bool KnowledgeService::single_valued(ObjectId scope, std::string_view predicate) const {
    if (single_valued_.contains(predicate)) {
        return true;
    }
    const auto it = scope_single_valued_.find(scope);
    return it != scope_single_valued_.end() && it->second.contains(predicate);
}

std::string KnowledgeService::schema_payload(std::string_view predicate) {
    return "single_valued:" + std::string(predicate);
}

std::expected<void, KnowledgeError> KnowledgeService::declare_single_valued(const Authorized<StepSpec>& auth,
                                                                            const std::string& predicate) {
    auto found = authorized(auth, kDeclare, schema_payload(predicate));
    if (!found) {
        return std::unexpected(found.error());
    }
    // TODO(roadmap M2.27): record the declaration as a schema Claim so it is bitemporal and
    // checked against Claims already in the scope.
    scope_single_valued_[(*found)->target].insert(predicate);
    return {};
}

std::string KnowledgeService::scope_payload(ObjectId scope) {
    return "scope:" + std::to_string(scope.v);
}

std::expected<core::Cap, KnowledgeError> KnowledgeService::create_scope(const Authorized<StepSpec>& auth,
                                                                        core::CapTable& table, ObjectId scope,
                                                                        std::optional<std::size_t> claim_limit) {
    if (&table != caps_) {
        return fail(Code::NotAuthorized);
    }
    auto found = authorized(auth, kCreateScope, scope_payload(scope));
    if (!found) {
        return std::unexpected(found.error());
    }
    const core::Effect* e = *found;
    if (scope == e->target || parent_of_.contains(scope) ||
        std::ranges::any_of(scope_of_, [&](const auto& entry) { return entry.second == scope; })) {
        return fail(Code::ScopeExists);
    }
    // The new scope may already be some scope's parent (an outside object): it must not end up
    // under its own descendant. With this and move_scope's check, parent_of_ has no cycles.
    for (ObjectId at = e->target;;) {
        if (at == scope) {
            return fail(Code::ScopeCycle);
        }
        const auto up = parent_of_.find(at);
        if (up == parent_of_.end()) {
            break;
        }
        at = up->second;
    }
    // The creator is the principal the authorising capability is rooted in, so a user's agent
    // creates scopes the user owns and can revoke.
    std::optional<core::PrincipalId> creator;
    for (const core::Cap& c : auth.caps().caps()) {
        if (c.target == e->target && core::includes(c.rights, Rights::Create) && table.live(c)) {
            creator = table.root_of(c);
            break;
        }
    }
    if (!creator) {
        return fail(Code::MissingCapability);
    }
    const auto root = table.mint_root(*creator, scope, kAllRights);
    if (!root) {
        return fail(Code::CapTableFull);
    }
    parent_of_.emplace(scope, e->target);
    root_of_scope_.emplace(scope, root->id);
    if (claim_limit) {
        claim_limit_.emplace(scope, *claim_limit);
    }
    return *root;
}

std::string KnowledgeService::move_payload(ObjectId scope, ObjectId new_parent) {
    return "move:" + std::to_string(scope.v) + ":" + std::to_string(new_parent.v);
}

std::expected<void, KnowledgeError> KnowledgeService::move_scope(const Authorized<StepSpec>& auth, ObjectId scope,
                                                                 ObjectId new_parent) {
    const std::string payload = move_payload(scope, new_parent);
    const core::Effect* move = find_effect(auth, kMoveScope, payload);
    const core::Effect* adopt = find_effect(auth, kAdoptScope, payload);
    if (move == nullptr || adopt == nullptr || move->target != scope || adopt->target != new_parent) {
        return fail(Code::NotAuthorized);
    }
    const auto current = parent_of_.find(scope);
    if (current == parent_of_.end()) {
        return fail(Code::UnknownScope);
    }
    // Walk up from the new parent: meeting the scope means the move would make a cycle.
    for (ObjectId at = new_parent;;) {
        if (at == scope) {
            return fail(Code::ScopeCycle);
        }
        const auto up = parent_of_.find(at);
        if (up == parent_of_.end()) {
            break;
        }
        at = up->second;
    }
    if (auto ok = authorized(auth, kMoveScope, payload); !ok) {
        return std::unexpected(ok.error());
    }
    if (!applied_.mark(auth, adopt)) {
        return fail(Code::AlreadyApplied);
    }
    current->second = new_parent;
    return {};
}

std::string KnowledgeService::export_payload(ObjectId scope) {
    return "export:" + std::to_string(scope.v);
}

std::expected<std::vector<Claim>, KnowledgeError> KnowledgeService::export_scope(const Authorized<StepSpec>& auth,
                                                                                 ObjectId scope, AsOf t) {
    const core::Effect* named = find_effect(auth, kExportScope, export_payload(scope));
    if (named == nullptr || named->target != scope) {
        return fail(Code::NotAuthorized);
    }
    if (auto ok = authorized(auth, kExportScope, export_payload(scope)); !ok) {
        return std::unexpected(ok.error());
    }
    std::vector<Claim> out = log_.query(Pattern{}, t);
    std::erase_if(out, [&](const Claim& c) { return scope_of_.at(c.id) != scope; });
    return out;
}

std::expected<void, KnowledgeError> KnowledgeService::import_scope(const Authorized<StepSpec>& auth, ObjectId scope,
                                                                   std::span<const Claim> bundle) {
    std::set<ClaimId> earlier;
    for (const Claim& c : bundle) {
        const core::Effect* e = find_effect(auth, kAssert, payload_for(c.id));
        if (e == nullptr || e->target != scope) {
            return fail(Code::NotAuthorized);
        }
        if (c.status == core::EpistemicStatus::ModelInferred) {
            return fail(Code::ModelInferredRejected);
        }
        if (scope_of_.contains(c.id) || earlier.contains(c.id)) {
            return std::unexpected(KnowledgeError{Code::LogRejected, ClaimLog::Error::DuplicateId});
        }
        for (const ClaimId cited : c.provenance.evidence_claims) {
            if (!earlier.contains(cited) && !scope_of_.contains(cited)) {
                return std::unexpected(KnowledgeError{Code::UnknownClaim, std::nullopt, cited});
            }
        }
        earlier.insert(c.id);
    }
    for (const Claim& c : bundle) {
        if (auto ok = assert_claim(auth, c); !ok) {
            return ok;
        }
    }
    return {};
}

std::string KnowledgeService::close_payload(ObjectId scope) {
    return "close:" + std::to_string(scope.v);
}

std::expected<void, KnowledgeError> KnowledgeService::close_scope(const Authorized<StepSpec>& auth,
                                                                  core::CapTable& table, ObjectId scope,
                                                                  std::span<const ScopeRetraction> retractions,
                                                                  Instant now) {
    if (&table != caps_) {
        return fail(Code::NotAuthorized);
    }
    const auto root = root_of_scope_.find(scope);
    if (root == root_of_scope_.end()) {
        return fail(Code::UnknownScope);
    }
    if (closed_.contains(scope)) {
        return fail(Code::ScopeClosed);
    }
    // An open child would be left under a closed parent: move or close it first (M2.57).
    if (std::ranges::any_of(
            parent_of_, [&](const auto& entry) { return entry.second == scope && !closed_.contains(entry.first); })) {
        return fail(Code::ScopeHasChildren);
    }
    // Check everything before marking or changing anything.
    const core::Effect* close = find_effect(auth, kCloseScope, close_payload(scope));
    if (close == nullptr || close->target != scope) {
        return fail(Code::NotAuthorized);
    }
    const std::set<ClaimId> believed = believed_ids(scope);
    std::set<ClaimId> targets;
    std::set<ClaimId> new_ids;
    std::vector<const core::Effect*> effects;
    for (const ScopeRetraction& r : retractions) {
        const core::Effect* e = find_effect(auth, kRetract, payload_for(r.target));
        if (e == nullptr || e->target != scope) {
            return fail(Code::NotAuthorized);
        }
        if (!targets.insert(r.target).second || !new_ids.insert(r.retraction).second ||
            scope_of_.contains(r.retraction)) {
            return fail(Code::RetractionsMismatch);
        }
        effects.push_back(e);
    }
    if (targets != believed) {
        return fail(Code::RetractionsMismatch);
    }
    for (const ClaimId t : targets) {
        for (const ClaimId d : live_dependents(t)) {
            if (!targets.contains(d)) {
                return std::unexpected(KnowledgeError{Code::DependentsLive, std::nullopt, d});
            }
        }
    }
    if (auto ok = authorized(auth, kCloseScope, close_payload(scope)); !ok) {
        return std::unexpected(ok.error());
    }
    for (const core::Effect* e : effects) {
        if (!applied_.mark(auth, e)) {
            return fail(Code::AlreadyApplied);
        }
    }
    for (std::size_t i = 0; i < retractions.size(); ++i) {
        const Claim* old = log_.find(retractions[i].target);
        Claim r = *old;
        r.id = retractions[i].retraction;
        r.valid_to = r.valid_from;  // empty interval: never valid
        r.recorded_at = now;
        r.status = core::EpistemicStatus::UserAsserted;
        r.confidence.reset();
        r.provenance = core::Provenance{auth.value().id, {old->id}, {}};
        r.label = old->label.join(effects[i]->argument_label);
        r.supersedes = old->id;
        if (auto appended = append(std::move(r), scope); !appended) {
            return appended;  // fail closed: the scope stays open, its root live
        }
        retracted_.insert_or_assign(
            retractions[i].target,
            RetractionNote{retractions[i].retraction, RetractionReason::scope_closed(), auth.audit()});
    }
    closed_.insert(scope);
    table.revoke(root->second);
    return {};
}

std::set<ClaimId> KnowledgeService::believed_ids(ObjectId scope) const {
    std::set<ClaimId> believed;
    for (const auto& [id, in] : scope_of_) {
        const Claim* c = log_.find(id);
        const bool empty_interval = c->valid_to && *c->valid_to == c->valid_from;
        if (in == scope && !empty_interval && !log_.superseded_by(id, kEndOfTime)) {
            believed.insert(id);
        }
    }
    return believed;
}

std::expected<CloseTreePlan, KnowledgeError> KnowledgeService::close_tree_plan(const core::CapSet& caps, ObjectId scope,
                                                                               core::GoalId goal,
                                                                               core::StepId first) const {
    if (!root_of_scope_.contains(scope)) {
        return fail(Code::UnknownScope);
    }
    if (closed_.contains(scope)) {
        return fail(Code::ScopeClosed);
    }
    std::map<ObjectId, std::vector<ObjectId>> children;  // parent_of_ is ordered, so each list is by id
    for (const auto& [child, parent] : parent_of_) {
        children[parent].push_back(child);
    }
    // Post-order with an explicit stack: a scope is emitted once all its children are.
    std::vector<ObjectId> order;
    std::vector<std::pair<ObjectId, bool>> stack{{scope, false}};
    while (!stack.empty()) {
        auto [at, expanded] = stack.back();
        stack.pop_back();
        if (expanded) {
            order.push_back(at);
            continue;
        }
        stack.emplace_back(at, true);
        if (const auto it = children.find(at); it != children.end()) {
            for (const ObjectId c : std::views::reverse(it->second)) {
                stack.emplace_back(c, false);
            }
        }
    }
    std::erase_if(order, [&](ObjectId s) { return closed_.contains(s); });
    if (order.size() > core::kMaxPlanSteps) {
        return fail(Code::PlanTooLarge);
    }
    CloseTreePlan out;
    out.plan.goal = goal;
    std::map<ObjectId, std::size_t> step_of;
    std::set<ClaimId> retracted;  // by Steps before the current one, or by it
    for (const ObjectId at : order) {
        if (!grants_live(*caps_, caps, at, Rights::Read)) {
            return fail(Code::NotAuthorized);
        }
        const std::set<ClaimId> targets = believed_ids(at);
        if (targets.size() + 1 > core::EffectSet::kCapacity) {
            return fail(Code::PlanTooLarge);
        }
        retracted.insert(targets.begin(), targets.end());
        for (const ClaimId t : targets) {
            for (const ClaimId d : live_dependents(t)) {
                if (!retracted.contains(d)) {
                    return std::unexpected(KnowledgeError{Code::DependentsLive, std::nullopt, d});
                }
            }
        }
        core::EffectSet effects{core::Effect{core::Operation::Write, at, core::ContentRef::of(close_payload(at)),
                                             core::Reversibility::Irreversible, core::kTrusted, kCloseScope}};
        for (const ClaimId t : targets) {
            effects.push_back(core::Effect{core::Operation::Write, at, core::ContentRef::of(payload_for(t)),
                                           core::Reversibility::Reversible, core::kTrusted, kRetract});
        }
        const std::size_t index = out.plan.steps.size();
        out.plan.steps.push_back(
            core::StepSpec{core::StepId{first.v + index}, core::StepName{kCloseScope}, effects, core::Budget{1, 0, 0}});
        out.closings.push_back(TreeClosing{at, {targets.begin(), targets.end()}});
        step_of.emplace(at, index);
        if (const auto it = children.find(at); it != children.end()) {
            for (const ObjectId c : it->second) {
                if (const auto child = step_of.find(c); child != step_of.end()) {
                    out.plan.edges.push_back(core::PlanEdge{child->second, index});
                }
            }
        }
    }
    return out;
}

std::expected<void, KnowledgeError> KnowledgeService::append(Claim claim, ObjectId scope) {
    if (closed_.contains(scope)) {
        return fail(Code::ScopeClosed);
    }
    // Record the scope first and undo it on any failure, so the log never holds a Claim
    // without a scope (queries rely on every logged Claim having one).
    const ClaimId id = claim.id;
    if (scope_of_.contains(id)) {
        return std::unexpected(KnowledgeError{Code::LogRejected, ClaimLog::Error::DuplicateId});
    }
    scope_of_.emplace(id, scope);
    std::expected<void, ClaimLog::Error> r;
    try {
        r = log_.append(std::move(claim));
    } catch (...) {
        scope_of_.erase(id);
        throw;
    }
    if (!r) {
        scope_of_.erase(id);
        return std::unexpected(KnowledgeError{Code::LogRejected, r.error()});
    }
    if (index_) {
        // The Claim is committed; the index is derived data. If indexing fails, the next
        // semantic query rebuilds it from the log instead of losing this Claim forever.
        try {
            index_->add(*log_.find(id));
        } catch (...) {
            index_stale_ = true;
        }
    }
    return {};
}

}  // namespace aios::services
