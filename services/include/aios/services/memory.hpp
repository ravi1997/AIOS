#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "aios/core/audit.hpp"
#include "aios/core/cap_table.hpp"
#include "aios/core/capability.hpp"
#include "aios/core/claim.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/service_contract.hpp"
#include "aios/services/claim_log.hpp"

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
    };
    Code code{Code::NotAuthorized};
};

/// The Memory service: episodes, preferences, conversations and agent histories.
///
/// Each principal has one memory space (an ObjectId). A record belongs to exactly the
/// principal whose space it was recorded into, and only capabilities on that space reach it.
/// Nothing is shared by default; `share` exposes one record to one principal until `unshare`.
///
/// Unlike Knowledge, Memory can erase: `forget` (user-approved, because its contract is
/// Irreversible) and retention expiry remove the content, and each erasure appends a tombstone
/// to the audit log with the content hash, the owner and the time, never the content. That keeps
/// both decisions of 12 Dec: the user controls what is remembered, and audit stays complete.
///
/// Erasure fails closed: if the tombstone cannot be written, the record stays.
/// TODO(roadmap M2.3): a short content can be guessed from its hash, so tombstones need a
/// per-record salt that is itself erased with the content.
class MemoryService {
public:
    /// `audit` receives tombstones; `governor` rechecks each write's authority at execution
    /// time; `caps` decides which read capabilities are live.
    MemoryService(core::AuditLog& audit, core::Governor& governor, const core::CapTable& caps)
        : audit_(&audit), governor_(&governor), caps_(&caps) {}

    /// Adds memory.record, memory.recall, memory.forget, memory.share and memory.unshare.
    static bool register_contracts(core::ContractRegistry& registry);

    [[nodiscard]] static std::string payload_for(ClaimId id);
    [[nodiscard]] static std::string share_payload(ClaimId id, PrincipalId with);
    /// SHA-256 over a fixed encoding of the record's content (what the tombstone keeps).
    [[nodiscard]] static core::Digest content_hash(const Claim& claim);

    /// Actor recorded on tombstones written by retention expiry rather than by a principal.
    static constexpr PrincipalId kRetentionActor{0};

    /// Creates the memory space `space` owned by `owner`. False if either already has one.
    /// TODO(roadmap M1.6): spaces are created at principal creation, under the boot root.
    bool open_space(ObjectId space, PrincipalId owner);

    /// Records of a kind are erased `ttl` after they were recorded. Kinds without one are kept.
    void set_retention(std::string kind, Instant ttl);

    /// memory.record: stores `claim` in the space the authorization targets.
    std::expected<void, MemoryError> record(const core::Authorized<core::StepSpec>& auth, Claim claim,
                                            std::string kind);

    /// memory.recall: the space owner's records plus records shared to the owner, matching
    /// `pattern` and valid at `now`, in record order.
    [[nodiscard]] std::expected<std::vector<Claim>, MemoryError> recall(const core::CapSet& caps, ObjectId space,
                                                                        const Pattern& pattern, Instant now) const;

    /// One record of the space's own owner (never one merely shared to it): the read-own right.
    [[nodiscard]] std::expected<Claim, MemoryError> read_own(const core::CapSet& caps, ObjectId space,
                                                             ClaimId id) const;

    /// memory.forget: erases one record and writes its tombstone.
    std::expected<void, MemoryError> forget(const core::Authorized<core::StepSpec>& auth, ClaimId id);

    /// memory.share / memory.unshare: one record, one principal.
    std::expected<void, MemoryError> share(const core::Authorized<core::StepSpec>& auth, ClaimId id, PrincipalId with);
    std::expected<void, MemoryError> unshare(const core::Authorized<core::StepSpec>& auth, ClaimId id,
                                             PrincipalId with);

    /// Erases every record past its kind's retention at `now`. Returns how many.
    std::size_t expire(Instant now);

    [[nodiscard]] std::optional<PrincipalId> owner_of(ClaimId id) const;
    [[nodiscard]] std::size_t size() const noexcept { return records_.size(); }

private:
    struct Record {
        Claim claim;
        ObjectId space;
        std::string kind;
        std::set<PrincipalId> shared_with;
    };

    /// The record named by an authorized effect of `contract`, checked against `need`.
    std::expected<Record*, MemoryError> authorized_record(const core::Authorized<core::StepSpec>& auth,
                                                          const char* contract, ClaimId id, const std::string& payload,
                                                          core::Rights need);
    /// Writes the tombstone, then erases. False (and nothing erased) if the audit write fails.
    bool erase(std::map<ClaimId, Record>::iterator it, PrincipalId actor, core::StepId step);

    /// The effect authorising `contract` on `payload`, after rechecking authority now.
    std::expected<const core::Effect*, MemoryError> authorized(const core::Authorized<core::StepSpec>& auth,
                                                               const char* contract, const std::string& payload);

    core::AuditLog* audit_;
    core::Governor* governor_;
    const core::CapTable* caps_;
    std::map<ObjectId, PrincipalId> owner_of_space_;
    std::map<ClaimId, Record> records_;
    std::map<std::string, Instant, std::less<>> retention_;
};

}  // namespace aios::services
