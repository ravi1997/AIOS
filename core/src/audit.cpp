#include "aios/core/audit.hpp"

#include <cstdint>
#include <string_view>

namespace aios::core {
namespace {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

std::uint64_t fnv1a(std::uint64_t seed, std::string_view bytes) noexcept {
    std::uint64_t h = seed;
    for (const char c : bytes) {
        h ^= static_cast<std::uint8_t>(c);
        h *= kFnvPrime;
    }
    return h;
}

std::uint64_t chain(std::uint64_t prev, std::uint64_t id, std::string_view event) noexcept {
    std::uint64_t h = kFnvOffset;
    for (int shift = 0; shift < 64; shift += 8) {
        h ^= (prev >> static_cast<unsigned>(shift)) & 0xFFU;
        h *= kFnvPrime;
    }
    for (int shift = 0; shift < 64; shift += 8) {
        h ^= (id >> static_cast<unsigned>(shift)) & 0xFFU;
        h *= kFnvPrime;
    }
    return fnv1a(h, event);
}

}  // namespace

AuditId AuditLog::append(std::string event) {
    const AuditId id{entries_.size() + 1};
    const std::uint64_t prev = head();
    const std::uint64_t hash = chain(prev, id.v, event);
    entries_.push_back(AuditEntry{id, prev, hash, std::move(event)});
    return id;
}

bool AuditLog::verify(std::span<const AuditEntry> entries) {
    std::uint64_t prev = 0;
    for (const auto& e : entries) {
        if (e.prev_hash != prev || e.hash != chain(prev, e.id.v, e.event)) {
            return false;
        }
        prev = e.hash;
    }
    return true;
}

}  // namespace aios::core
