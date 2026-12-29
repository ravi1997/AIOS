#include "aios/services/memory.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "aios/core/sha256.hpp"
#include "aios/services/authorization.hpp"

namespace aios::services {

using core::Authorized;
using core::EffectClass;
using core::Reversibility;
using core::Rights;
using core::StepSpec;
using Code = MemoryError::Code;

namespace {

constexpr const char* kRecord = "memory.record";
constexpr const char* kDeclareKind = "memory.declare_kind";
constexpr const char* kRecall = "memory.recall";
constexpr const char* kList = "memory.list";
constexpr const char* kForget = "memory.forget";
constexpr const char* kCloseSpace = "memory.close_space";
constexpr const char* kShare = "memory.share";
constexpr const char* kExport = "memory.export";
constexpr const char* kUnshare = "memory.unshare";

core::ServiceContract contract(const char* id, EffectClass effect, Reversibility floor, Rights required) {
    core::ServiceContract c;
    c.id = id;
    c.version = core::SemVer{0, 1, 0};
    c.args = {core::ArgSpec{"record", false, core::kUntrusted}};  // memory holds tainted data too
    c.effect = effect;
    c.floor = floor;
    c.required = required;
    c.cost_bound = core::Budget{1, 0, 0};
    return c;
}

bool valid_at(const Claim& c, Instant t) {
    return c.valid_from <= t && (!c.valid_to || t < *c.valid_to);
}

std::unexpected<MemoryError> fail(Code code) {
    return std::unexpected(MemoryError{code});
}

}  // namespace

bool MemoryService::register_contracts(core::ContractRegistry& registry) {
    for (const char* id : {kRecord, kRecall, kList, kForget, kShare, kUnshare, kExport, kCloseSpace, kDeclareKind}) {
        if (registry.find(id) != nullptr) {
            return false;
        }
    }
    registry.add(contract(kRecord, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Create));
    registry.add(contract(kRecall, EffectClass::ReadLocal, Reversibility::Pure, Rights::Read));
    registry.add(contract(kList, EffectClass::ReadLocal, Reversibility::Pure, Rights::Read));
    registry.add(contract(kForget, EffectClass::WriteLocal, Reversibility::Irreversible, Rights::Delete));
    auto share = contract(kShare, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Delegate);
    share.inverse = kUnshare;
    registry.add(std::move(share));
    registry.add(contract(kUnshare, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Delegate));
    registry.add(contract(kExport, EffectClass::ReadLocal, Reversibility::Pure, Rights::Read));
    registry.add(contract(kCloseSpace, EffectClass::WriteLocal, Reversibility::Irreversible, Rights::Delete));
    registry.add(contract(kDeclareKind, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Write));
    return true;
}

std::string MemoryService::payload_for(ClaimId id) {
    return claim_payload(id);
}

std::string MemoryService::share_payload(ClaimId id, PrincipalId with, std::optional<Instant> until) {
    std::string p = claim_payload(id) + ";with:" + std::to_string(with.v);
    if (until) {
        p += ";until:" + std::to_string(*until);
    }
    return p;
}

core::Digest MemoryService::content_hash(const Claim& claim, const core::Digest& salt) {
    return content_hash(claim, claim.object, salt);
}

core::Digest MemoryService::content_hash(const Claim& claim, std::string_view object, const core::Digest& salt) {
    // Salt first, then length-prefixed fields, so ("ab", "c") and ("a", "bc") hash differently.
    core::Sha256 h;
    h.update(std::span<const std::uint8_t>{salt});
    auto field = [&h](std::string_view text) {
        h.update(std::to_string(text.size()));
        h.update(":");
        h.update(text);
    };
    field(std::to_string(claim.id.v));
    field(std::to_string(claim.subject.v));
    field(claim.predicate);
    field(object);
    return h.finish();
}

MemoryService::MemoryService(core::AuditLog& audit, core::Governor& governor, const core::CapTable& caps,
                             const core::Digest& secret)
    : audit_(&audit), governor_(&governor), caps_(&caps), secret_(secret) {
    if (std::ranges::all_of(secret, [](std::uint8_t b) { return b == 0; })) {
        throw std::invalid_argument("MemoryService needs a private, non-zero secret");
    }
}

core::Digest MemoryService::next_salt() {
    core::Sha256 h;
    h.update("aios.memory.salt/v1");
    h.update(std::span<const std::uint8_t>{secret_});
    h.update(std::to_string(salts_issued_++));
    return h.finish();
}

std::optional<core::Digest> MemoryService::salt_of(const core::CapSet& caps, ObjectId space, ClaimId id) const {
    if (!owner_of_space_.contains(space) || !grants_live(*caps_, caps, space, Rights::Read)) {
        return std::nullopt;
    }
    const auto it = records_.find(id);
    if (it == records_.end() || it->second.space != space) {
        return std::nullopt;
    }
    return it->second.salt;
}

bool MemoryService::open_space(ObjectId space, PrincipalId owner, std::optional<std::uint64_t> quota_bytes) {
    const bool owner_has_space =
        std::ranges::any_of(owner_of_space_, [&](const auto& entry) { return entry.second == owner; });
    if (owner_has_space || owner_of_space_.contains(space)) {
        return false;
    }
    owner_of_space_.emplace(space, owner);
    if (quota_bytes) {
        quota_.emplace(space, *quota_bytes);
    }
    return true;
}

std::string_view MemoryService::object_of(const Record& r) const {
    return content_.get(r.content).value();  // a live record always holds its content
}

Claim MemoryService::full(const Record& r) const {
    Claim c = r.claim;
    c.object = std::string{object_of(r)};
    return c;
}

std::uint64_t MemoryService::record_bytes(const Claim& claim, std::string_view kind) {
    return record_bytes(claim, claim.object.size(), kind);
}

std::uint64_t MemoryService::record_bytes(const Claim& claim, std::size_t object_size, std::string_view kind) {
    constexpr std::uint64_t kRecordOverhead = 64;
    return kRecordOverhead + claim.predicate.size() + object_size + kind.size();
}

std::expected<SpaceUsage, MemoryError> MemoryService::usage(const core::CapSet& caps, ObjectId space) const {
    if (!owner_of_space_.contains(space)) {
        return fail(Code::UnknownSpace);
    }
    if (!grants_live(*caps_, caps, space, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    SpaceUsage u;
    if (const auto used = used_.find(space); used != used_.end()) {
        u.bytes = used->second;
    }
    if (const auto quota = quota_.find(space); quota != quota_.end()) {
        u.quota = quota->second;
    }
    u.records = static_cast<std::size_t>(
        std::ranges::count_if(records_, [&](const auto& entry) { return entry.second.space == space; }));
    return u;
}

std::string MemoryService::kind_payload(std::string_view kind, const MemoryKind& rules) {
    std::string p = "kind:" + std::to_string(kind.size()) + ":" + std::string{kind};
    if (rules.max_bytes) {
        p += ";max:" + std::to_string(*rules.max_bytes);
    }
    for (const std::string& predicate : rules.predicates) {
        p += ";p:" + std::to_string(predicate.size()) + ":" + predicate;  // length-prefixed, so unambiguous
    }
    return p;
}

std::expected<void, MemoryError> MemoryService::declare_kind(const Authorized<StepSpec>& auth, std::string kind,
                                                             MemoryKind rules) {
    auto found = authorized(auth, kDeclareKind, kind_payload(kind, rules));
    if (!found) {
        return std::unexpected(found.error());
    }
    const ObjectId space = (*found)->target;
    if (!owner_of_space_.contains(space)) {
        return fail(Code::UnknownSpace);
    }
    kinds_[space].insert_or_assign(std::move(kind), std::move(rules));
    return {};
}

std::optional<MemoryKind> MemoryService::kind(ObjectId space, std::string_view name) const {
    const auto declared = kinds_.find(space);
    if (declared == kinds_.end()) {
        return std::nullopt;
    }
    const auto it = declared->second.find(name);
    if (it == declared->second.end()) {
        return std::nullopt;
    }
    return it->second;
}

void MemoryService::set_retention(std::string kind, Instant ttl) {
    retention_[std::move(kind)] = ttl;
}

std::expected<void, MemoryError> MemoryService::record(const Authorized<StepSpec>& auth, Claim claim,
                                                       std::string kind) {
    auto found = authorized(auth, kRecord, payload_for(claim.id));
    if (!found) {
        return std::unexpected(found.error());
    }
    const core::Effect* e = *found;
    const auto space = owner_of_space_.find(e->target);
    if (space == owner_of_space_.end()) {
        return fail(Code::UnknownSpace);
    }
    if (closed_.contains(e->target)) {
        return fail(Code::SpaceClosed);
    }
    if (records_.contains(claim.id) || retired_.contains(claim.id)) {
        return fail(Code::DuplicateId);
    }
    if (claim.status == core::EpistemicStatus::ModelInferred) {
        const auto& cited = claim.provenance.evidence_claims;
        if (cited.empty()) {
            return fail(Code::UncitedInference);
        }
        core::Label label = claim.label.join(core::kUntrusted);
        for (const ClaimId id : cited) {
            const auto ev = records_.find(id);
            if (ev == records_.end() || ev->second.space != e->target) {
                return fail(Code::UnknownEvidence);
            }
            label = label.join(ev->second.claim.label);
        }
        claim.label = label;
    }
    const std::uint64_t bytes = record_bytes(claim, kind);
    if (const auto declared = kinds_.find(e->target); declared != kinds_.end()) {
        const auto rules = declared->second.find(kind);
        if (rules == declared->second.end()) {
            return fail(Code::UndeclaredKind);
        }
        const MemoryKind& k = rules->second;
        const bool too_big = k.max_bytes && bytes > *k.max_bytes;
        const bool predicate_ok = k.predicates.empty() || std::ranges::contains(k.predicates, claim.predicate);
        if (too_big || !predicate_ok) {
            return fail(Code::KindViolation);
        }
    }
    std::uint64_t& used = used_[e->target];
    if (const auto quota = quota_.find(e->target);
        quota != quota_.end() && bytes > quota->second - std::min(used, quota->second)) {
        return fail(Code::QuotaExceeded);
    }
    claim.owner = space->second;  // owner = the space's principal, whatever the caller wrote
    const ClaimId id = claim.id;
    const core::ContentRef content = content_.put(claim.object);
    claim.object = std::string{};  // the content lives in content_ only
    try {
        records_.emplace(id, Record{std::move(claim), e->target, std::move(kind), {}, next_salt(), content, {}});
    } catch (...) {
        // No record owns the hold put just took: give it back so the bytes cannot outlive it.
        [[maybe_unused]] const auto released = content_.release(content);
        throw;
    }
    used += bytes;
    return {};
}

std::expected<std::vector<const MemoryService::Record*>, MemoryError> MemoryService::recalled(
    const core::CapSet& caps, ObjectId space, const Pattern& pattern, Instant now, std::span<const ClaimId> only,
    std::span<const std::string> kinds) const {
    const auto it = owner_of_space_.find(space);
    if (it == owner_of_space_.end()) {
        return fail(Code::UnknownSpace);
    }
    if (!grants_live(*caps_, caps, space, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    const PrincipalId who = it->second;
    std::vector<const Record*> hits;
    for (const auto& [id, r] : records_) {
        if (!only.empty() && !std::ranges::contains(only, id)) {
            continue;
        }
        if (!kinds.empty() && !std::ranges::contains(kinds, r.kind)) {
            continue;
        }
        bool visible = r.space == space;
        if (const auto grant = r.shared_with.find(who); !visible && grant != r.shared_with.end()) {
            const std::optional<Instant>& until = grant->second;
            visible = !until || now < *until;
        }
        if (visible && valid_at(r.claim, now) && r.claim.recorded_at <= now && pattern.matches(full(r))) {
            hits.push_back(&r);
        }
    }
    // Deterministic order: by record time, then id.
    std::ranges::sort(hits, [](const Record* a, const Record* b) {
        return std::pair{a->claim.recorded_at, a->claim.id} < std::pair{b->claim.recorded_at, b->claim.id};
    });
    return hits;
}

void MemoryService::note_recall(ObjectId space, std::span<const Record* const> hits, Instant now) const {
    // All or nothing (review of #655): new entries are inserted first, and taken out again if
    // one insert throws; only then do existing entries move forward, which cannot throw. The
    // owner's own records go to owner_recall_ (M2.89), shared ones to last_recall_ (M2.84).
    const PrincipalId who = owner_of_space_.at(space);
    std::vector<decltype(last_recall_)::iterator> added;
    std::vector<decltype(owner_recall_)::iterator> added_own;
    added.reserve(hits.size());
    added_own.reserve(hits.size());
    try {
        for (const Record* r : hits) {
            if (r->space == space) {
                if (auto [at, fresh] = owner_recall_.try_emplace(r->claim.id, now); fresh) {
                    added_own.push_back(at);
                }
            } else if (auto [at, fresh] = last_recall_.try_emplace({r->claim.id, who}, now); fresh) {
                added.push_back(at);
            }
        }
    } catch (...) {
        for (const auto at : added) {
            last_recall_.erase(at);
        }
        for (const auto at : added_own) {
            owner_recall_.erase(at);
        }
        throw;
    }
    for (const Record* r : hits) {
        Instant& at =
            r->space == space ? owner_recall_.find(r->claim.id)->second : last_recall_.find({r->claim.id, who})->second;
        at = std::max(at, now);
    }
}

std::expected<std::vector<Claim>, MemoryError> MemoryService::recall(const core::CapSet& caps, ObjectId space,
                                                                     const Pattern& pattern, Instant now,
                                                                     std::span<const ClaimId> only,
                                                                     std::span<const std::string> kinds) const {
    auto hits = recalled(caps, space, pattern, now, only, kinds);
    if (!hits) {
        return std::unexpected(hits.error());
    }
    std::vector<Claim> out;
    out.reserve(hits->size());
    for (const Record* r : *hits) {
        out.push_back(full(*r));
    }
    note_recall(space, *hits, now);
    return out;
}

std::expected<std::vector<Claim>, MemoryError> MemoryService::recall_by_meaning(const core::CapSet& caps,
                                                                                ObjectId space,
                                                                                const Embedder& embedder,
                                                                                std::string_view text, std::size_t k,
                                                                                Instant now) const {
    if (!owner_of_space_.contains(space)) {
        return fail(Code::UnknownSpace);
    }
    if (!grants_live(*caps_, caps, space, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    const Embedding q = embedder.embed(text);
    std::vector<std::pair<float, std::pair<Claim, const Record*>>> scored;
    for (const auto& [id, r] : records_) {
        if (r.space == space && valid_at(r.claim, now) && r.claim.recorded_at <= now) {
            Claim c = full(r);
            const float score = cosine(q, embedder.embed(claim_text(c)));
            scored.emplace_back(score, std::pair{std::move(c), &r});
        }
    }
    // Most similar first, then lowest id: a total, deterministic order.
    std::ranges::sort(scored, [](const auto& a, const auto& b) {
        return std::pair{b.first, a.second.first.id} < std::pair{a.first, b.second.first.id};
    });
    std::vector<Claim> out;
    std::vector<const Record*> returned;
    out.reserve(std::min(k, scored.size()));
    returned.reserve(std::min(k, scored.size()));
    for (auto& [score, hit] : scored) {
        if (out.size() == k) {
            break;
        }
        out.push_back(std::move(hit.first));
        returned.push_back(hit.second);
    }
    // Only the records returned count as used (review of #659), as with `recall`.
    note_recall(space, returned, now);
    return out;
}

std::expected<Claim, MemoryError> MemoryService::read_own(const core::CapSet& caps, ObjectId space, ClaimId id) const {
    if (!owner_of_space_.contains(space)) {
        return fail(Code::UnknownSpace);
    }
    if (!grants_live(*caps_, caps, space, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    const auto it = records_.find(id);
    if (it == records_.end() || it->second.space != space) {
        return fail(Code::UnknownRecord);
    }
    return full(it->second);
}

std::expected<MemoryService::Record*, MemoryError> MemoryService::authorized_record(const Authorized<StepSpec>& auth,
                                                                                    const char* contract, ClaimId id,
                                                                                    const std::string& payload,
                                                                                    Rights need) {
    auto found = authorized(auth, contract, payload);
    if (!found) {
        return std::unexpected(found.error());
    }
    const auto it = records_.find(id);
    if (it == records_.end() || it->second.space != (*found)->target) {
        return fail(Code::UnknownRecord);
    }
    if (!auth.caps().grants((*found)->target, need)) {
        return fail(Code::MissingCapability);
    }
    return &it->second;
}

std::expected<const core::Effect*, MemoryError> MemoryService::authorized(const Authorized<StepSpec>& auth,
                                                                          const char* contract,
                                                                          const std::string& payload) {
    const core::Effect* e = find_effect(auth, contract, payload);
    if (e == nullptr) {
        return fail(Code::NotAuthorized);
    }
    // Audit integrity outranks everything: once the log is exhausted, Memory changes nothing.
    if (audit_->exhausted()) {
        return fail(Code::AuditUnavailable);
    }
    // Authority is checked again now, not trusted from decision time; a failure is audited.
    if (!governor_->revalidate(auth)) {
        return fail(Code::MissingCapability);
    }
    if (!applied_.mark(auth, e)) {
        return fail(Code::AlreadyApplied);
    }
    return e;
}

std::string MemoryService::export_payload(ObjectId space) {
    return "export:" + std::to_string(space.v);
}

std::expected<std::vector<ExportedRecord>, MemoryError> MemoryService::export_space(const Authorized<StepSpec>& auth,
                                                                                    ObjectId space) {
    if (!owner_of_space_.contains(space)) {
        return fail(Code::UnknownSpace);
    }
    const core::Effect* named = find_effect(auth, kExport, export_payload(space));
    if (named == nullptr || named->target != space) {
        return fail(Code::NotAuthorized);
    }
    auto found = authorized(auth, kExport, export_payload(space));
    if (!found) {
        return std::unexpected(found.error());
    }
    std::vector<ExportedRecord> out;
    for (const auto& [id, r] : records_) {
        if (r.space == space) {
            ExportedRecord e{full(r), r.kind, deadline(r), {}};
            for (const auto& [with, until] : r.shared_with) {
                e.shares.push_back(ExportedGrant{with, until});
            }
            out.push_back(std::move(e));
        }
    }
    return out;
}

std::expected<std::size_t, MemoryError> MemoryService::import_bundle(const Authorized<StepSpec>& auth, ObjectId space,
                                                                     std::span<const ExportedRecord> bundle) {
    if (!owner_of_space_.contains(space)) {
        return fail(Code::UnknownSpace);
    }
    // Check everything first, so a bad bundle records nothing.
    std::set<ClaimId> incoming;
    for (const ExportedRecord& r : bundle) {
        const core::Effect* e = find_effect(auth, kRecord, payload_for(r.claim.id));
        if (e == nullptr || e->target != space) {
            return fail(Code::NotAuthorized);
        }
        if (records_.contains(r.claim.id) || retired_.contains(r.claim.id) || !incoming.insert(r.claim.id).second) {
            return fail(Code::DuplicateId);
        }
        for (const ExportedGrant& g : r.shares) {
            const core::Effect* s = find_effect(auth, kShare, share_payload(r.claim.id, g.with, g.until));
            if (s == nullptr || s->target != space) {
                return fail(Code::NotAuthorized);
            }
        }
    }
    for (const ExportedRecord& r : bundle) {
        if (r.claim.status != core::EpistemicStatus::ModelInferred) {
            continue;
        }
        if (r.claim.provenance.evidence_claims.empty()) {
            return fail(Code::UncitedInference);
        }
        for (const ClaimId cited : r.claim.provenance.evidence_claims) {
            const auto held = records_.find(cited);
            if (!incoming.contains(cited) && (held == records_.end() || held->second.space != space)) {
                return fail(Code::UnknownEvidence);
            }
        }
    }
    // Plain records in bundle order, then inferences once everything they cite is in.
    std::vector<const ExportedRecord*> pending;
    for (const ExportedRecord& r : bundle) {
        pending.push_back(&r);
    }
    std::size_t recorded = 0;
    while (!pending.empty()) {
        const auto ready = std::ranges::find_if(pending, [&](const ExportedRecord* r) {
            return r->claim.status != core::EpistemicStatus::ModelInferred ||
                   std::ranges::all_of(r->claim.provenance.evidence_claims,
                                       [&](ClaimId c) { return records_.contains(c); });
        });
        if (ready == pending.end()) {
            return fail(Code::UnknownEvidence);  // a citation cycle: nothing left can go in
        }
        // TODO(roadmap M2.20): an import that fails here (audit exhausted, authority revoked
        // mid-way) keeps what it already recorded; make it atomic with durable snapshots.
        if (auto done = record(auth, (*ready)->claim, (*ready)->kind); !done) {
            return std::unexpected(done.error());
        }
        for (const ExportedGrant& g : (*ready)->shares) {
            if (auto shared = share(auth, (*ready)->claim.id, g.with, g.until); !shared) {
                return std::unexpected(shared.error());
            }
        }
        ++recorded;
        pending.erase(ready);
    }
    return recorded;
}

std::expected<void, MemoryError> MemoryService::forget(const Authorized<StepSpec>& auth, ClaimId id) {
    auto r = authorized_record(auth, kForget, id, payload_for(id), Rights::Delete);
    if (!r) {
        return std::unexpected(r.error());
    }
    // The tombstone names the same actor as the Governor's decision; the owner goes in effects.
    if (!erase_with_dependents(id, auth.actor(), auth.value().id)) {
        return fail(Code::AuditUnavailable);
    }
    return {};
}

std::string MemoryService::close_payload(ObjectId space) {
    return "close:" + std::to_string(space.v);
}

std::expected<void, MemoryError> MemoryService::close_space(const Authorized<StepSpec>& auth, ObjectId space) {
    if (!owner_of_space_.contains(space)) {
        return fail(Code::UnknownSpace);
    }
    const core::Effect* named = find_effect(auth, kCloseSpace, close_payload(space));
    if (named == nullptr || named->target != space) {
        return fail(Code::NotAuthorized);
    }
    if (closed_.contains(space)) {
        return fail(Code::SpaceClosed);
    }
    auto found = authorized(auth, kCloseSpace, close_payload(space));
    if (!found) {
        return std::unexpected(found.error());
    }
    std::vector<ClaimId> ids;
    for (const auto& [id, r] : records_) {
        if (r.space == space) {
            ids.push_back(id);
        }
    }
    for (const ClaimId id : ids) {
        if (records_.contains(id) && !erase_with_dependents(id, auth.actor(), auth.value().id)) {
            return fail(Code::AuditUnavailable);
        }
    }
    closed_.insert(space);
    return {};
}

std::expected<void, MemoryError> MemoryService::share(const Authorized<StepSpec>& auth, ClaimId id, PrincipalId with,
                                                      std::optional<Instant> until) {
    auto r = authorized_record(auth, kShare, id, share_payload(id, with, until), Rights::Delegate);
    if (!r) {
        return std::unexpected(r.error());
    }
    // Room for the event first (review of #644): once the grant changes, listing it cannot fail.
    make_room_for_share((*r)->space);
    // A grant that had already ended when this share was decided is replaced by a new one, not
    // renewed: the grantee's recalls under the old grant are dropped, whether or not the expiry
    // sweep ran in between (review of #655). The decision's audit time stands in for `now`.
    const core::AuditId decision = effect_audit(auth, *find_effect(auth, kShare, share_payload(id, with, until)));
    bool lapsed = false;
    if (const auto old = (*r)->shared_with.find(with); old != (*r)->shared_with.end()) {
        const std::optional<Instant>& ended = old->second;
        const std::optional<Instant> decided = audit_time(decision);
        lapsed = ended.has_value() && decided.has_value() && *ended <= *decided;
    }
    // Both grant maps change or neither does: a node the second insert fails after is undone.
    auto [granted, fresh] = (*r)->granted_by.try_emplace(with);
    try {
        (*r)->shared_with.insert_or_assign(with, until);
    } catch (...) {
        if (fresh) {
            (*r)->granted_by.erase(granted);
        }
        throw;
    }
    // This effect's own audit record, not the Step's last: one Step may share with several
    // principals (review of #653).
    granted->second = Grant{decision, audit_time(decision)};
    if (lapsed) {
        last_recall_.erase({id, with});  // only once the new grant is in place
    }
    note_share((*r)->space, ShareEvent{ShareEvent::Kind::Granted, id, with, until, decision, {}});
    return {};
}

std::expected<std::vector<RecallStat>, MemoryError> MemoryService::recall_stats(const core::CapSet& caps,
                                                                                ObjectId space) const {
    if (!owner_of_space_.contains(space)) {
        return fail(Code::UnknownSpace);
    }
    if (!grants_live(*caps_, caps, space, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    std::map<ClaimId, std::vector<ClaimId>> cited_by;
    for (const auto& [id, r] : records_) {
        if (r.space == space) {
            for (const ClaimId cited : r.claim.provenance.evidence_claims) {
                cited_by[cited].push_back(id);  // records_ is ordered, so each list is ascending
            }
        }
    }
    std::vector<RecallStat> out;
    for (const auto& [id, r] : records_) {
        if (r.space != space) {
            continue;
        }
        const auto used = owner_recall_.find(id);
        out.push_back(RecallStat{id, used == owner_recall_.end() ? std::nullopt : std::optional<Instant>{used->second},
                                 r.claim.recorded_at, std::move(cited_by[id])});
    }
    return out;
}

std::expected<RecallStatsPage, MemoryError> MemoryService::recall_stats_page(const core::CapSet& caps, ObjectId space,
                                                                             std::size_t limit,
                                                                             std::optional<ClaimId> after) const {
    auto all = recall_stats(caps, space);
    if (!all) {
        return std::unexpected(all.error());
    }
    // recall_stats is in id order, so a page is a contiguous run.
    auto first = all->begin();
    if (after) {
        first = std::ranges::find_if(*all, [&](const RecallStat& s) { return *after < s.record; });
    }
    RecallStatsPage page;
    const auto remaining = static_cast<std::size_t>(std::distance(first, all->end()));
    const std::size_t take = std::min(limit, remaining);
    page.stats.assign(first, first + static_cast<std::ptrdiff_t>(take));
    page.more = take < remaining;
    if (limit == 0) {
        page.next = after;  // nothing read: resume where this page was asked to start
    } else if (page.more) {
        page.next = page.stats.back().record;
    }
    return page;
}

std::vector<ObjectId> MemoryService::open_spaces(const core::CapSet& caps) const {
    std::vector<ObjectId> out;
    for (const auto& [space, owner] : owner_of_space_) {
        if (!closed_.contains(space) && grants_live(*caps_, caps, space, Rights::Read)) {
            out.push_back(space);
        }
    }
    return out;
}

std::optional<Instant> MemoryService::audit_time(core::AuditId id) const {
    const auto& entries = audit_->entries();
    // The share's decision is among the newest records, so look from the end.
    for (const core::AuditRecord& rec : std::views::reverse(entries)) {
        if (rec.seq == id.v) {
            return rec.at;
        }
        if (rec.seq < id.v) {
            break;
        }
    }
    return std::nullopt;
}

std::expected<void, MemoryError> MemoryService::unshare(const Authorized<StepSpec>& auth, ClaimId id,
                                                        PrincipalId with) {
    auto r = authorized_record(auth, kUnshare, id, share_payload(id, with), Rights::Delegate);
    if (!r) {
        return std::unexpected(r.error());
    }
    if (!(*r)->shared_with.contains(with)) {
        (*r)->granted_by.erase(with);
        last_recall_.erase({id, with});
        return {};
    }
    make_room_for_share((*r)->space);
    (*r)->granted_by.erase(with);
    last_recall_.erase({id, with});
    (*r)->shared_with.erase(with);
    note_share((*r)->space, ShareEvent{ShareEvent::Kind::Unshared,
                                       id,
                                       with,
                                       {},
                                       effect_audit(auth, *find_effect(auth, kUnshare, share_payload(id, with))),
                                       {}});
    return {};
}

void MemoryService::make_room_for_share(ObjectId space) {
    std::vector<ShareEvent>& history = share_history_[space].events;
    // A full window drops its oldest event in note_share, so it needs no more room.
    history.reserve(std::min(history.size() + 1, share_window_));
}

std::expected<std::vector<ShareEvent>, MemoryError> MemoryService::share_history(const core::CapSet& caps,
                                                                                 ObjectId space) const {
    if (!owner_of_space_.contains(space)) {
        return fail(Code::UnknownSpace);
    }
    if (!grants_live(*caps_, caps, space, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    const auto it = share_history_.find(space);
    return it == share_history_.end() ? std::vector<ShareEvent>{} : it->second.events;
}

std::expected<ShareHistoryPage, MemoryError> MemoryService::share_history_page(const core::CapSet& caps, ObjectId space,
                                                                               std::size_t limit,
                                                                               std::optional<ShareCursor> after) const {
    auto all = share_history(caps, space);
    if (!all) {
        return std::unexpected(all.error());
    }
    // Events are kept in seq order, so a page is a contiguous run.
    auto first = all->begin();
    if (after) {
        first = std::ranges::find_if(*all, [&](const ShareEvent& e) { return e.seq > after->seq; });
    }
    ShareHistoryPage page;
    const auto remaining = static_cast<std::size_t>(std::distance(first, all->end()));
    const std::size_t take = std::min(limit, remaining);
    page.events.assign(first, first + static_cast<std::ptrdiff_t>(take));
    page.more = take < remaining;
    if (page.more) {
        // Seqs start at 1, so ShareCursor{0} is "before the first event", never a real one.
        page.next = take > 0 ? ShareCursor{page.events.back().seq} : after.value_or(ShareCursor{0});
    }
    return page;
}

void MemoryService::keep_share_history(std::size_t window) {
    if (window == 0) {
        throw std::invalid_argument("share history must keep at least one event");
    }
    share_window_ = window;
    for (auto& [space, history] : share_history_) {
        auto& events = history.events;
        if (events.size() > window) {
            events.erase(events.begin(), events.end() - static_cast<std::ptrdiff_t>(window));
        }
    }
}

void MemoryService::note_share(ObjectId space, const ShareEvent& event) {
    auto& history = share_history_[space];
    auto& events = history.events;
    if (events.size() >= share_window_) {
        events.erase(events.begin(), events.end() - static_cast<std::ptrdiff_t>(share_window_ - 1));
    }
    events.push_back(event);
    events.back().seq = ++history.last_seq;
}

std::optional<core::AuditId> MemoryService::tombstone_of(ClaimId id) const {
    const auto it = retired_.find(id);
    return it == retired_.end() ? std::nullopt : it->second;
}

std::size_t MemoryService::expire(Instant now) {
    // Ended shares first (M2.38): dropping a grant erases nothing, so it needs no tombstone.
    for (auto& [id, r] : records_) {
        for (auto grant = r.shared_with.begin(); grant != r.shared_with.end();) {
            const std::optional<Instant> until = grant->second;
            if (until && *until <= now) {
                note_share(r.space, ShareEvent{ShareEvent::Kind::Expired, id, grant->first, {}, {}, until});
                r.granted_by.erase(grant->first);
                last_recall_.erase({id, grant->first});
                grant = r.shared_with.erase(grant);
                ++expired_grants_;
            } else {
                ++grant;
            }
        }
    }
    // Collect first: erasing a record also erases the inferences citing it (M2.26).
    std::vector<ClaimId> due;
    for (const auto& [id, r] : records_) {
        const auto ttl = retention_.find(r.kind);
        const Instant at = r.claim.recorded_at;
        if (ttl != retention_.end() && now >= at && now - at >= ttl->second) {
            due.push_back(id);
        }
    }
    std::size_t n = 0;
    for (const ClaimId id : due) {
        if (!records_.contains(id)) {
            continue;  // already erased as a dependent
        }
        if (!erase_with_dependents(id, kRetentionActor, core::StepId{0})) {
            return n;  // fail closed: keep everything we could not tombstone
        }
        ++n;
    }
    return n;
}

std::optional<Instant> MemoryService::deadline(const Record& r) const {
    const auto ttl = retention_.find(r.kind);
    if (ttl == retention_.end()) {
        return std::nullopt;
    }
    const Instant at = r.claim.recorded_at;
    return ttl->second > UINT64_MAX - at ? UINT64_MAX : at + ttl->second;
}

std::optional<Instant> MemoryService::next_expiry() const {
    std::optional<Instant> earliest;
    for (const auto& [id, r] : records_) {
        const auto due = deadline(r);
        if (due && (!earliest || *due < *earliest)) {
            earliest = due;
        }
        for (const auto& [with, until] : r.shared_with) {
            if (until && (!earliest || *until < *earliest)) {
                earliest = until;
            }
        }
    }
    return earliest;
}

std::expected<RecallPage, MemoryError> MemoryService::recall_page(const core::CapSet& caps, ObjectId space,
                                                                  const Pattern& pattern, Instant now,
                                                                  std::size_t limit, std::optional<RecallCursor> after,
                                                                  std::span<const std::string> kinds) const {
    auto all = recalled(caps, space, pattern, now, {}, kinds);
    if (!all) {
        return std::unexpected(all.error());
    }
    // recalled already orders by (record time, id), so a page is a contiguous run.
    auto first = all->begin();
    if (after) {
        first = std::ranges::find_if(*all, [&](const Record* r) {
            return std::pair{r->claim.recorded_at, r->claim.id} > std::pair{after->recorded_at, after->id};
        });
    }
    RecallPage page;
    const auto remaining = static_cast<std::size_t>(std::distance(first, all->end()));
    const std::size_t take = std::min(limit, remaining);
    const std::span<const Record* const> taken{first, take};
    page.claims.reserve(take);
    for (const Record* r : taken) {
        page.claims.push_back(full(*r));
    }
    if (take < remaining) {
        if (take > 0) {
            page.next = RecallCursor{page.claims.back().recorded_at, page.claims.back().id};
        } else if (after) {
            page.next = after;
        } else {
            page.next = RecallCursor{0, ClaimId{0}};  // before every record
        }
    }
    note_recall(space, taken, now);  // only the page counts as used
    return page;
}

std::expected<std::vector<SharedEntry>, MemoryError> MemoryService::shared_into(const core::CapSet& caps,
                                                                                ObjectId space, Instant now) const {
    const auto it = owner_of_space_.find(space);
    if (it == owner_of_space_.end()) {
        return fail(Code::UnknownSpace);
    }
    if (!grants_live(*caps_, caps, space, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    const PrincipalId who = it->second;
    std::vector<SharedEntry> out;
    for (const auto& [id, r] : records_) {
        const auto grant = r.shared_with.find(who);
        if (r.space == space || grant == r.shared_with.end()) {
            continue;
        }
        const std::optional<Instant>& until = grant->second;
        if (until && now >= *until) {
            continue;
        }
        const auto granted = r.granted_by.find(who);
        out.push_back(SharedEntry{
            id, owner_of_space_.at(r.space), r.kind, r.claim.recorded_at, until,
            granted == r.granted_by.end() ? std::nullopt : std::optional<core::AuditId>{granted->second.audit}});
    }
    return out;
}

std::expected<std::vector<GrantEntry>, MemoryError> MemoryService::shared_with(const core::CapSet& caps, ObjectId space,
                                                                               PrincipalId with) const {
    if (!owner_of_space_.contains(space)) {
        return fail(Code::UnknownSpace);
    }
    if (!grants_live(*caps_, caps, space, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    std::vector<GrantEntry> out;
    for (const auto& [id, r] : records_) {
        if (r.space != space) {
            continue;
        }
        if (const auto grant = r.shared_with.find(with); grant != r.shared_with.end()) {
            const std::optional<Instant> until = grant->second;
            const auto used = last_recall_.find({id, with});
            const auto granted = r.granted_by.find(with);
            out.push_back(GrantEntry{id, until,
                                     used == last_recall_.end() ? std::nullopt : std::optional<Instant>{used->second},
                                     granted == r.granted_by.end() ? std::nullopt : granted->second.at});
        }
    }
    return out;
}

std::expected<std::vector<Exposure>, MemoryError> MemoryService::exposure(const core::CapSet& caps, ObjectId space,
                                                                          Instant now) const {
    if (!owner_of_space_.contains(space)) {
        return fail(Code::UnknownSpace);
    }
    if (!grants_live(*caps_, caps, space, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    std::map<PrincipalId, Exposure> by;
    std::set<PrincipalId> undated;
    for (const auto& [id, r] : records_) {
        if (r.space != space) {
            continue;
        }
        for (const auto& [with, until] : r.shared_with) {
            if (until && *until <= now) {
                continue;  // ended: invisible already
            }
            auto [it, fresh] = by.try_emplace(with, Exposure{with, 0, until});
            Exposure& e = it->second;
            ++e.records;
            if (const auto used = last_recall_.find({id, with}); used != last_recall_.end()) {
                e.last_recall = std::max(e.last_recall.value_or(used->second), used->second);
            }
            // One grant of unknown time makes theirs unknown: it may be the newest (review of #657).
            const auto granted = r.granted_by.find(with);
            const std::optional<Instant> made = granted == r.granted_by.end() ? std::nullopt : granted->second.at;
            if (granted != r.granted_by.end()) {
                e.grants.push_back(granted->second.audit);
            }
            if (!made) {
                undated.insert(with);
            } else {
                e.granted_at = std::max(e.granted_at.value_or(*made), *made);
            }
            if (!fresh && e.until) {
                e.until = until ? std::optional<Instant>{std::max(*e.until, *until)} : std::nullopt;
            }
        }
    }
    std::vector<Exposure> out;
    out.reserve(by.size());
    for (auto& [with, e] : by) {
        std::ranges::sort(e.grants);
        const auto dup = std::ranges::unique(e.grants);
        e.grants.erase(dup.begin(), dup.end());
        out.push_back(std::move(e));
        if (undated.contains(with)) {
            out.back().granted_at = std::nullopt;
        }
    }
    return out;
}

std::expected<UnsharePlan, MemoryError> MemoryService::unshare_all_plan(const core::CapSet& caps, ObjectId space,
                                                                        PrincipalId with, core::GoalId goal,
                                                                        core::StepId first) const {
    const auto grants = shared_with(caps, space, with);
    if (!grants) {
        return std::unexpected(grants.error());
    }
    std::vector<ClaimId> shared;
    shared.reserve(grants->size());
    for (const GrantEntry& g : *grants) {
        shared.push_back(g.record);
    }
    constexpr std::size_t kPerStep = core::EffectSet::kCapacity;
    if (shared.size() > core::kMaxPlanSteps * kPerStep) {
        return fail(Code::PlanTooLarge);
    }
    UnsharePlan out;
    out.plan.goal = goal;
    for (std::size_t at = 0; at < shared.size(); at += kPerStep) {
        const std::size_t index = out.plan.steps.size();
        core::StepSpec step{core::StepId{first.v + index}, core::StepName{kUnshare}, {}, core::Budget{1, 0, 0}};
        std::vector<ClaimId> ids;
        for (std::size_t i = at; i < std::min(at + kPerStep, shared.size()); ++i) {
            step.effects.push_back(core::Effect{core::Operation::Write, space,
                                                core::ContentRef::of(share_payload(shared[i], with)),
                                                core::Reversibility::Reversible, core::kTrusted, kUnshare});
            ids.push_back(shared[i]);
        }
        out.plan.steps.push_back(step);
        out.records.push_back(std::move(ids));
    }
    return out;
}

std::expected<std::vector<RecordEntry>, MemoryError> MemoryService::list(const core::CapSet& caps,
                                                                         ObjectId space) const {
    if (!owner_of_space_.contains(space)) {
        return fail(Code::UnknownSpace);
    }
    if (!grants_live(*caps_, caps, space, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    std::vector<RecordEntry> out;
    for (const auto& [id, r] : records_) {
        if (r.space == space) {
            RecordEntry e{id,          r.kind, r.claim.recorded_at,
                          deadline(r), {},     record_bytes(r.claim, object_of(r).size(), r.kind),
                          {}};
            for (const auto& [with, until] : r.shared_with) {
                e.shared_with.push_back(with);
                e.shared_until.push_back(until);
            }
            out.push_back(std::move(e));
        }
    }
    return out;
}

bool MemoryService::erase(std::map<ClaimId, Record>::iterator it, PrincipalId actor, core::StepId step) {
    const Record& r = it->second;
    // Hash and count the content in place: no copy of it outlives the release below.
    const std::string_view object = object_of(r);
    core::AuditRecord tombstone;
    tombstone.actor = actor;
    tombstone.step = step;
    tombstone.contract = kForget;
    tombstone.contract_version = core::SemVer{0, 1, 0};
    tombstone.args = content_hash(r.claim, object, r.salt);
    tombstone.args_label = r.claim.label;
    tombstone.verdict = core::Verdict::Committed;
    tombstone.effective = Reversibility::Irreversible;
    tombstone.effects = tombstone_effects(r.claim.id, r.claim.owner);
    // Room for the grants this drops (M2.76), before the tombstone: nothing after it may throw.
    auto& history = share_history_[r.space].events;
    history.reserve(std::min(history.size() + r.shared_with.size(), share_window_));
    // First, so nothing after the tombstone can throw; the id is filled in once it is written.
    auto& retired = retired_[it->first];
    const auto written = audit_->append(tombstone);
    if (!written) {
        return false;
    }
    retired = *written;
    owner_recall_.erase(it->first);
    for (const auto& [with, until] : r.shared_with) {
        last_recall_.erase({it->first, with});
        note_share(r.space, ShareEvent{ShareEvent::Kind::Erased, it->first, with, {}, *written, {}});
    }
    used_[r.space] -= record_bytes(r.claim, object.size(), r.kind);
    // The last hold zeroes the bytes; content another live record holds stays (M2.71). Every
    // live record holds its content once, so this release cannot fail.
    [[maybe_unused]] const auto released = content_.release(r.content);
    records_.erase(it);
    return true;
}

bool MemoryService::erase_with_dependents(ClaimId id, PrincipalId actor, core::StepId step) {
    std::vector<ClaimId> pending{id};
    while (!pending.empty()) {
        const ClaimId next = pending.back();
        pending.pop_back();
        const auto it = records_.find(next);
        if (it == records_.end()) {
            continue;
        }
        const ObjectId space = it->second.space;
        if (!erase(it, actor, step)) {
            return false;
        }
        for (const auto& [other, r] : records_) {
            if (r.space == space && std::ranges::contains(r.claim.provenance.evidence_claims, next)) {
                pending.push_back(other);
            }
        }
    }
    return true;
}

core::Digest MemoryService::tombstone_effects(ClaimId id, PrincipalId owner) {
    return core::Sha256::hash("erase " + claim_payload(id) + " owner:" + std::to_string(owner.v));
}

std::optional<PrincipalId> MemoryService::owner_of(ClaimId id) const {
    const auto it = records_.find(id);
    return it == records_.end() ? std::nullopt : std::optional{it->second.claim.owner};
}

}  // namespace aios::services
