#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "aios/core/id.hpp"
#include "aios/core/sha256.hpp"

namespace aios::core {

struct AuditEntry {
    AuditId id;
    Digest prev_hash{};
    Digest hash{};  ///< SHA-256(prev_hash || id (little-endian u64) || event)
    std::string event;
};

/// Append-only, hash-chained log. Tampering with any entry breaks every later hash.
///
/// Audit integrity ranks above user control (decided 2026-12-12): there is deliberately no
/// way to disable, clear, truncate or rewrite the log, for any principal.
/// Entries are chained with SHA-256.
/// TODO(roadmap M1.4): AuditRecord schema (argument/effect hashes, not content) and fail-closed
/// behaviour when the log cannot be written.
/// TODO(roadmap M1.7): sign the head with the system key so truncation of a copy is detectable.
class AuditLog {
public:
    AuditId append(std::string event);

    [[nodiscard]] const std::vector<AuditEntry>& entries() const noexcept { return entries_; }
    /// Hash of the newest entry; all zeros for an empty log.
    [[nodiscard]] Digest head() const noexcept { return entries_.empty() ? Digest{} : entries_.back().hash; }

    /// Recompute the chain and report whether it is intact.
    [[nodiscard]] bool verify() const { return verify(entries_); }

    /// Verify any sequence of entries, e.g. a copy read back from storage.
    [[nodiscard]] static bool verify(std::span<const AuditEntry> entries);

private:
    std::vector<AuditEntry> entries_;
};

}  // namespace aios::core
