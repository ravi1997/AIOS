#include "aios/services/knowledge.hpp"

#include <algorithm>
#include <utility>

#include "aios/services/authorization.hpp"

namespace aios::services {

using core::Authorized;
using core::EffectClass;
using core::Rights;
using core::StepSpec;
using Code = KnowledgeError::Code;

namespace {

constexpr const char* kQuery = "knowledge.query";
constexpr const char* kAssert = "knowledge.assert";
constexpr const char* kRetract = "knowledge.retract";
constexpr const char* kPromote = "knowledge.promote";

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

bool KnowledgeService::register_contracts(core::ContractRegistry& registry) {
    using core::Reversibility;
    for (const char* id : {kQuery, kAssert, kRetract, kPromote}) {
        if (registry.find(id) != nullptr) {
            return false;
        }
    }
    registry.add(contract(kQuery, EffectClass::ReadLocal, Reversibility::Pure, Rights::Read));
    registry.add(contract(kAssert, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Create));
    registry.add(contract(kRetract, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Write));
    registry.add(contract(kPromote, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Create));
    return true;
}

std::string KnowledgeService::payload_for(ClaimId id) {
    return claim_payload(id);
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
        return fail(Code::MissingCapability);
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
    return out;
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
    const auto visible = [&](ClaimId id) {
        const Claim* c = log_.find(id);
        return scope_of_.at(id) == scope && log_.believed(id, t.known_at) && c->valid_from <= t.valid_at &&
               (!c->valid_to || t.valid_at < *c->valid_to);
    };
    std::vector<Claim> out;
    for (const VectorHit& hit : index_->search(text, k, visible)) {
        out.push_back(*log_.find(hit.id));
    }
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
    return append(std::move(claim), e->target);
}

std::expected<void, KnowledgeError> KnowledgeService::retract(const Authorized<StepSpec>& auth, ClaimId target,
                                                              ClaimId retraction_id, Instant now) {
    auto found = authorized(auth, kRetract, payload_for(target));
    if (!found) {
        return std::unexpected(found.error());
    }
    const core::Effect* e = *found;
    const Claim* old = log_.find(target);
    if (old == nullptr || scope_of_.at(target) != e->target) {
        return fail(Code::UnknownClaim);
    }
    Claim r = *old;
    r.id = retraction_id;
    r.valid_to = r.valid_from;  // empty interval: never valid
    r.recorded_at = now;
    r.status = core::EpistemicStatus::UserAsserted;
    r.confidence.reset();
    r.provenance = core::Provenance{auth.value().id, {target}, {}};
    r.label = e->argument_label;
    r.supersedes = target;
    return append(std::move(r), e->target);
}

std::expected<void, KnowledgeError> KnowledgeService::promote(const Authorized<StepSpec>& auth, const Claim& source,
                                                              ClaimId new_id, Instant now) {
    auto found = authorized(auth, kPromote, payload_for(source.id));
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
    p.label = tainted ? core::kUntrusted : source.label;
    p.supersedes.reset();
    return append(std::move(p), e->target);
}

std::expected<void, KnowledgeError> KnowledgeService::append(Claim claim, ObjectId scope) {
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
        index_->add(*log_.find(id));  // derived data: rebuildable from the log if this throws
    }
    return {};
}

}  // namespace aios::services
