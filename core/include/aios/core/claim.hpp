#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "aios/core/id.hpp"
#include "aios/core/label.hpp"

namespace aios::core {

/// Simulated time in nanoseconds since the start of a run.
using Instant = std::uint64_t;

/// How the system came to hold a Claim. The type system can refuse to treat one as another.
enum class EpistemicStatus : std::uint8_t {
    Observed,       ///< Recorded directly from a sensor or event.
    Derived,        ///< Computed deterministically from other Claims.
    ModelInferred,  ///< Produced by a Judgment; carries a confidence.
    UserAsserted,   ///< Stated by a user principal.
};

/// Where a Claim came from: the Step that produced it and the evidence it relied on.
struct Provenance {
    StepId step;
    std::vector<ClaimId> evidence_claims;
    std::vector<ObjectId> evidence_objects;
};

/// The smallest unit of knowledge: one immutable, bitemporal assertion about one subject.
///
/// A correction is a new Claim that supersedes the old one.
/// Decided 2026-12-12: Knowledge, Memory and Context are three separate services that share
/// this one record format (roadmap M2).
/// TODO(phase-zero): `object` is a string for now; the value type system is undesigned.
struct Claim {
    ClaimId id;
    ObjectId subject;
    std::string predicate;
    std::string object;

    Instant valid_from{0};            ///< When it became true in the world.
    std::optional<Instant> valid_to;  ///< When it stopped being true, if known.
    Instant recorded_at{0};           ///< When the system learned it.

    EpistemicStatus status{EpistemicStatus::Observed};
    std::optional<float> confidence;  ///< Only meaningful for ModelInferred.
    Provenance provenance;
    PrincipalId owner;
    Label label;
    std::optional<ClaimId> supersedes;
};

}  // namespace aios::core
