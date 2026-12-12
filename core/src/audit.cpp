#include "aios/core/audit.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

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
    std::vector<AuditRecord> one;
    one.push_back(draft);
    return append_batch(std::move(one));
}

std::expected<AuditId, AuditError> AuditLog::append_batch(std::vector<AuditRecord> drafts) {
    return append_each(drafts.size(), [&](std::size_t i) { return drafts[i]; });
}

void AuditLog::make_room(std::size_t n) {
    if (window_ == 0) {
        return;
    }
    const std::size_t room = 2 * window_;
    std::size_t keep = std::min(entries_.size(), window_);
    if (keep + n > room) {
        keep = n < room ? room - n : 0;
    }
    // Everything in memory before a batch is already durable in the sink, so dropping it from
    // memory loses nothing. Erasing from the front moves records but never allocates.
    entries_.erase(entries_.begin(), entries_.end() - static_cast<std::ptrdiff_t>(keep));
}

void AuditLog::rollback(std::size_t first) noexcept {
    if (first < entries_.size()) {
        count_ = entries_[first].seq - 1;
        head_ = entries_[first].prev;
        entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(first), entries_.end());
    }
}

void AuditLog::seal(AuditRecord draft) {
    // Sealed and inserted before the sink write, so the in-memory chain never lags the sink.
    draft.seq = count_ + 1;
    draft.at = clock_ ? clock_() : Instant{0};
    draft.prev = head_;
    draft.self = record_digest(draft);
    entries_.push_back(draft);
    count_ = draft.seq;
    head_ = draft.self;
}

std::expected<AuditId, AuditError> AuditLog::commit(std::size_t first) {
    if (sink_ != nullptr && !sink_->write(std::span<const AuditRecord>(entries_).subspan(first))) {
        rollback(first);    // drop only the batch that never became durable
        exhausted_ = true;  // fail closed: nothing more is appended
        return std::unexpected(AuditError::Exhausted);
    }
    return AuditId{entries_.back().seq};
}

namespace {

/// Checks that `records` continue a chain whose last record had `seq` and `self == prev`,
/// and advances both past them.
bool chain_continues(std::span<const AuditRecord> records, std::uint64_t& seq, Digest& prev) {
    for (const auto& r : records) {
        if (r.seq != ++seq || r.prev != prev || r.self != record_digest(r)) {
            return false;
        }
        prev = r.self;
    }
    return true;
}

}  // namespace

bool AuditLog::verify() const {
    if (entries_.size() == count_) {  // the whole chain is in memory
        return verify(entries_) && head_ == (entries_.empty() ? Digest{} : entries_.back().self);
    }
    // Read the chain back from the sink in fixed-size chunks, so verifying allocates nothing.
    std::array<AuditRecord, 16> chunk{};
    std::uint64_t seq = 0;
    Digest prev{};
    while (seq < count_) {
        const std::size_t want = static_cast<std::size_t>(std::min<std::uint64_t>(chunk.size(), count_ - seq));
        const std::size_t got = sink_->read(seq + 1, std::span<AuditRecord>(chunk).first(want));
        if (got == 0 || got > want || !chain_continues(std::span<const AuditRecord>(chunk).first(got), seq, prev)) {
            return false;
        }
    }
    if (prev != head_) {
        return false;
    }
    // The window in memory must be the sink's newest records, unchanged.
    std::uint64_t wseq = entries_.front().seq - 1;
    Digest wprev = entries_.front().prev;
    return chain_continues(entries_, wseq, wprev) && wprev == head_;
}

bool AuditLog::verify(std::span<const AuditRecord> records) {
    std::uint64_t seq = 0;
    Digest prev{};
    return chain_continues(records, seq, prev);
}

}  // namespace aios::core
