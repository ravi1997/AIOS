#include "aios/core/audit.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace aios::core {
namespace {

Digest chain(const Digest& prev, std::uint64_t id, std::string_view event) noexcept {
    Sha256 h;
    h.update(prev);
    std::array<std::uint8_t, 8> id_bytes{};
    for (std::size_t i = 0; i < id_bytes.size(); ++i) {
        id_bytes[i] = static_cast<std::uint8_t>(id >> (8U * i));
    }
    h.update(id_bytes);
    h.update(event);
    return h.finish();
}

}  // namespace

AuditId AuditLog::append(std::string event) {
    const AuditId id{entries_.size() + 1};
    const Digest prev = head();
    const Digest hash = chain(prev, id.v, event);
    entries_.push_back(AuditEntry{id, prev, hash, std::move(event)});
    return id;
}

bool AuditLog::verify(std::span<const AuditEntry> entries) {
    Digest prev{};
    for (const auto& e : entries) {
        if (e.prev_hash != prev || e.hash != chain(prev, e.id.v, e.event)) {
            return false;
        }
        prev = e.hash;
    }
    return true;
}

}  // namespace aios::core
