#include "aios/core/audit.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace aios::core {
namespace {

class Encoder {
public:
    void u64(std::uint64_t v) noexcept {
        std::array<std::uint8_t, 8> b{};
        for (std::size_t i = 0; i < b.size(); ++i) {
            b[i] = static_cast<std::uint8_t>(v >> (8U * i));
        }
        h_.update(b);
    }
    void u8(std::uint8_t v) noexcept { h_.update(std::span<const std::uint8_t>(&v, 1)); }
    void digest(const Digest& d) noexcept { h_.update(d); }
    void text(std::string_view s) noexcept {
        u64(s.size());
        h_.update(s);
    }
    [[nodiscard]] Digest finish() noexcept { return h_.finish(); }

private:
    Sha256 h_;
};

}  // namespace

Digest record_digest(const AuditRecord& r) {
    Encoder e;
    e.u64(r.seq);
    e.u64(r.at);
    e.digest(r.prev);
    e.u64(r.actor.v);
    e.u64(r.goal.v);
    e.u64(r.step.v);
    e.text(r.contract);
    e.u64(r.contract_version.major);
    e.u64(r.contract_version.minor);
    e.u64(r.contract_version.patch);
    e.digest(r.args);
    e.u8(static_cast<std::uint8_t>(r.args_label.integrity));
    e.u8(r.proposed_by.has_value() ? 1 : 0);
    e.u64(r.proposed_by.value_or(JudgeId{}).v);
    e.u8(static_cast<std::uint8_t>(r.verdict));
    e.u8(static_cast<std::uint8_t>(r.reason));
    e.u8(r.approved_by.has_value() ? 1 : 0);
    e.u64(r.approved_by.value_or(PrincipalId{}).v);
    e.u8(static_cast<std::uint8_t>(r.effective));
    e.digest(r.effects);
    return e.finish();
}

std::expected<AuditId, AuditError> AuditLog::append(AuditRecord draft) {
    if (exhausted_) {
        return std::unexpected(AuditError::Exhausted);
    }
    draft.seq = entries_.size() + 1;
    draft.at = clock_ ? clock_() : Instant{0};
    draft.prev = head();
    draft.self = record_digest(draft);
    if (sink_ != nullptr && !sink_->write(draft)) {
        exhausted_ = true;  // fail closed: nothing more is appended, so nothing is silently lost
        return std::unexpected(AuditError::Exhausted);
    }
    const AuditId id{draft.seq};
    entries_.push_back(std::move(draft));
    return id;
}

bool AuditLog::verify(std::span<const AuditRecord> records) {
    Digest prev{};
    std::uint64_t seq = 0;
    for (const auto& r : records) {
        if (r.seq != ++seq || r.prev != prev || r.self != record_digest(r)) {
            return false;
        }
        prev = r.self;
    }
    return true;
}

}  // namespace aios::core
