#include "aios/services/memory.hpp"

#include <algorithm>
#include <string_view>
#include <utility>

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
constexpr const char* kRecall = "memory.recall";
constexpr const char* kForget = "memory.forget";
constexpr const char* kShare = "memory.share";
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

std::uint64_t fnv1a(std::uint64_t h, std::string_view bytes) {
    for (const char ch : bytes) {
        h ^= static_cast<std::uint8_t>(ch);
        h *= 1099511628211ULL;
    }
    return h ^ 0xFFU;  // field separator
}

bool valid_at(const Claim& c, Instant t) {
    return c.valid_from <= t && (!c.valid_to || t < *c.valid_to);
}

std::unexpected<MemoryError> fail(Code code) {
    return std::unexpected(MemoryError{code});
}

}  // namespace

bool MemoryService::register_contracts(core::ContractRegistry& registry) {
    for (const char* id : {kRecord, kRecall, kForget, kShare, kUnshare}) {
        if (registry.find(id) != nullptr) {
            return false;
        }
    }
    registry.add(contract(kRecord, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Create));
    registry.add(contract(kRecall, EffectClass::ReadLocal, Reversibility::Pure, Rights::Read));
    registry.add(contract(kForget, EffectClass::WriteLocal, Reversibility::Irreversible, Rights::Delete));
    auto share = contract(kShare, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Delegate);
    share.inverse = kUnshare;
    registry.add(std::move(share));
    registry.add(contract(kUnshare, EffectClass::WriteLocal, Reversibility::Reversible, Rights::Delegate));
    return true;
}

std::string MemoryService::payload_for(ClaimId id) {
    return claim_payload(id);
}

std::string MemoryService::share_payload(ClaimId id, PrincipalId with) {
    return claim_payload(id) + ";with:" + std::to_string(with.v);
}

std::uint64_t MemoryService::content_hash(const Claim& claim) {
    std::uint64_t h = 14695981039346656037ULL;
    h = fnv1a(h, std::to_string(claim.id.v));
    h = fnv1a(h, std::to_string(claim.subject.v));
    h = fnv1a(h, claim.predicate);
    return fnv1a(h, claim.object);
}

bool MemoryService::open_space(ObjectId space, PrincipalId owner) {
    const bool owner_has_space =
        std::ranges::any_of(owner_of_space_, [&](const auto& entry) { return entry.second == owner; });
    if (owner_has_space || owner_of_space_.contains(space)) {
        return false;
    }
    owner_of_space_.emplace(space, owner);
    return true;
}

void MemoryService::set_retention(std::string kind, Instant ttl) {
    retention_[std::move(kind)] = ttl;
}

std::expected<void, MemoryError> MemoryService::record(const Authorized<StepSpec>& auth, Claim claim,
                                                       std::string kind) {
    const core::Effect* e = find_effect(auth, kRecord, payload_for(claim.id));
    if (e == nullptr) {
        return fail(Code::NotAuthorized);
    }
    const auto space = owner_of_space_.find(e->target);
    if (space == owner_of_space_.end()) {
        return fail(Code::UnknownSpace);
    }
    if (!auth.caps().grants(e->target, Rights::Create)) {
        return fail(Code::MissingCapability);
    }
    if (records_.contains(claim.id)) {
        return fail(Code::DuplicateId);
    }
    claim.owner = space->second;  // owner = the space's principal, whatever the caller wrote
    const ClaimId id = claim.id;
    records_.emplace(id, Record{std::move(claim), e->target, std::move(kind), {}});
    return {};
}

std::expected<std::vector<Claim>, MemoryError> MemoryService::recall(const core::CapSet& caps, ObjectId space,
                                                                     const Pattern& pattern, Instant now) const {
    const auto it = owner_of_space_.find(space);
    if (it == owner_of_space_.end()) {
        return fail(Code::UnknownSpace);
    }
    if (!caps.grants(space, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    const PrincipalId who = it->second;
    std::vector<const Record*> hits;
    for (const auto& [id, r] : records_) {
        const bool visible = r.space == space || r.shared_with.contains(who);
        if (visible && pattern.matches(r.claim) && valid_at(r.claim, now) && r.claim.recorded_at <= now) {
            hits.push_back(&r);
        }
    }
    // Deterministic order: by record time, then id.
    std::ranges::sort(hits, [](const Record* a, const Record* b) {
        return std::pair{a->claim.recorded_at, a->claim.id} < std::pair{b->claim.recorded_at, b->claim.id};
    });
    std::vector<Claim> out;
    out.reserve(hits.size());
    for (const Record* r : hits) {
        out.push_back(r->claim);
    }
    return out;
}

std::expected<Claim, MemoryError> MemoryService::read_own(const core::CapSet& caps, ObjectId space, ClaimId id) const {
    if (!owner_of_space_.contains(space)) {
        return fail(Code::UnknownSpace);
    }
    if (!caps.grants(space, Rights::Read)) {
        return fail(Code::MissingCapability);
    }
    const auto it = records_.find(id);
    if (it == records_.end() || it->second.space != space) {
        return fail(Code::UnknownRecord);
    }
    return it->second.claim;
}

std::expected<MemoryService::Record*, MemoryError> MemoryService::authorized_record(const Authorized<StepSpec>& auth,
                                                                                    const char* contract, ClaimId id,
                                                                                    const std::string& payload,
                                                                                    Rights need) {
    const core::Effect* e = find_effect(auth, contract, payload);
    if (e == nullptr) {
        return fail(Code::NotAuthorized);
    }
    const auto it = records_.find(id);
    if (it == records_.end() || it->second.space != e->target) {
        return fail(Code::UnknownRecord);
    }
    if (!auth.caps().grants(e->target, need)) {
        return fail(Code::MissingCapability);
    }
    return &it->second;
}

std::expected<void, MemoryError> MemoryService::forget(const Authorized<StepSpec>& auth, ClaimId id, Instant now) {
    auto r = authorized_record(auth, kForget, id, payload_for(id), Rights::Delete);
    if (!r) {
        return std::unexpected(r.error());
    }
    erase(records_.find(id), "step:" + std::to_string(auth.value().id.v), now);
    return {};
}

std::expected<void, MemoryError> MemoryService::share(const Authorized<StepSpec>& auth, ClaimId id, PrincipalId with) {
    auto r = authorized_record(auth, kShare, id, share_payload(id, with), Rights::Delegate);
    if (!r) {
        return std::unexpected(r.error());
    }
    (*r)->shared_with.insert(with);
    return {};
}

std::expected<void, MemoryError> MemoryService::unshare(const Authorized<StepSpec>& auth, ClaimId id,
                                                        PrincipalId with) {
    auto r = authorized_record(auth, kUnshare, id, share_payload(id, with), Rights::Delegate);
    if (!r) {
        return std::unexpected(r.error());
    }
    (*r)->shared_with.erase(with);
    return {};
}

std::size_t MemoryService::expire(Instant now) {
    std::size_t n = 0;
    for (auto it = records_.begin(); it != records_.end();) {
        const auto ttl = retention_.find(it->second.kind);
        const auto next = std::next(it);
        if (ttl != retention_.end() && now - std::min(now, it->second.claim.recorded_at) >= ttl->second) {
            erase(it, "retention:" + it->second.kind, now);
            ++n;
        }
        it = next;
    }
    return n;
}

void MemoryService::erase(std::map<ClaimId, Record>::iterator it, const std::string& reason, Instant now) {
    const Record& r = it->second;
    audit_->append("memory.forget claim=" + std::to_string(r.claim.id.v) + " owner=" + std::to_string(r.claim.owner.v) +
                   " hash=" + std::to_string(content_hash(r.claim)) + " at=" + std::to_string(now) + " by=" + reason);
    records_.erase(it);
}

std::optional<PrincipalId> MemoryService::owner_of(ClaimId id) const {
    const auto it = records_.find(id);
    return it == records_.end() ? std::nullopt : std::optional{it->second.claim.owner};
}

}  // namespace aios::services
