#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "aios/core/id.hpp"

namespace aios::core {

struct AuditEntry {
    AuditId id;
    std::uint64_t prev_hash{0};
    std::uint64_t hash{0};
    std::string event;
};

/// Append-only, hash-chained log. Tampering with any entry breaks every later hash.
///
/// Audit integrity ranks above user control (decided 2026-12-12): there is deliberately no
/// way to disable, clear, truncate or rewrite the log, for any principal.
/// TODO(roadmap M1): AuditRecord schema (argument/effect hashes, not content) and fail-closed
/// behaviour when the log cannot be written.
///
/// TODO(phase-zero): FNV-1a is a placeholder; a cryptographic hash (and signing) is required
/// before the log can be called tamper-evident.
class AuditLog {
public:
    AuditId append(std::string event);

    [[nodiscard]] const std::vector<AuditEntry>& entries() const noexcept { return entries_; }
    [[nodiscard]] std::uint64_t head() const noexcept { return entries_.empty() ? 0 : entries_.back().hash; }

    /// Recompute the chain and report whether it is intact.
    [[nodiscard]] bool verify() const { return verify(entries_); }

    /// Verify any sequence of entries, e.g. a copy read back from storage.
    [[nodiscard]] static bool verify(std::span<const AuditEntry> entries);

private:
    std::vector<AuditEntry> entries_;
};

}  // namespace aios::core
