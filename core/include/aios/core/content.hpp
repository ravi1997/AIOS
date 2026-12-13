#pragma once

#include <cstdint>
#include <expected>
#include <map>
#include <string>
#include <string_view>

#include "aios/core/sha256.hpp"

namespace aios::core {

/// Names a byte string by its SHA-256 and length (M1.5c2b, decided 2026-12-12).
///
/// Effects carry this fixed-size reference instead of their content, so a Step stays
/// fixed-size and heap-free however large an object write is. The audit log already records
/// payloads by hash, so a reference is exactly what it needs; the content lives in a
/// ContentStore and can be forgotten without breaking the chain.
struct ContentRef {
    Digest digest{};
    std::uint64_t size{0};

    // Not an aggregate, on purpose: with brace elision a string literal would silently
    // initialise `digest` byte by byte (`Effect{op, id, "text", ...}` compiled to a bogus
    // reference). Build one with of(), or from a digest and size.
    constexpr ContentRef() noexcept = default;
    constexpr ContentRef(const Digest& d, std::uint64_t n) noexcept : digest(d), size(n) {}

    [[nodiscard]] static ContentRef of(std::string_view bytes) noexcept {
        return ContentRef{Sha256::hash(bytes), bytes.size()};
    }

    friend bool operator==(const ContentRef&, const ContentRef&) = default;
};

enum class ContentError : std::uint8_t {
    NotFound,  ///< no content with this digest and size is stored
};

/// Content-addressed, deduplicated byte storage behind ContentRefs.
///
/// Holding content confers no authority: putting bytes changes no object, and an Effect that
/// references them still needs an Authorized Step. Content is hashed on the way in, so a
/// reference always names exactly the bytes get() returns.
///
/// Every put() is one hold on the content (M1.5c2b3a). Content is deduplicated, so two holders
/// of identical bytes share one copy; release() gives up one hold, and the bytes are dropped
/// (zeroed, then freed) only when the last hold goes, so one holder forgetting its content
/// never breaks another holder's reference.
/// TODO(roadmap M1.5c2b3b): services put content before proposing and release it on forget.
/// TODO(roadmap M1.5c2b3c): per-principal quotas. Persistence comes with the object store (M7.4).
class ContentStore {
public:
    enum class Released : std::uint8_t {
        Kept,     ///< other holds remain, the content stays
        Dropped,  ///< that was the last hold, the content is gone
    };

    ContentStore() = default;
    ContentStore(const ContentStore&) = delete;  // holds are counted per store; a copy would double them
    ContentStore& operator=(const ContentStore&) = delete;
    ContentStore(ContentStore&&) noexcept = default;
    ContentStore& operator=(ContentStore&&) noexcept = default;
    ~ContentStore() {
        for (auto& [key, blob] : blobs_) {
            wipe(blob.bytes);
        }
    }

    /// Stores `bytes` (once, however often they are put), takes one hold on them and returns
    /// their reference.
    ContentRef put(std::string_view bytes) {
        const auto ref = ContentRef::of(bytes);
        auto [it, inserted] = blobs_.try_emplace(Key{ref.digest, ref.size}, Blob{std::string{bytes}, 0});
        ++it->second.holds;
        if (inserted) {
            bytes_ += ref.size;
        }
        return ref;
    }

    /// Gives up one hold. NotFound if the content is not held (never a negative count).
    std::expected<Released, ContentError> release(const ContentRef& ref) {
        const auto it = blobs_.find(Key{ref.digest, ref.size});
        if (it == blobs_.end()) {
            return std::unexpected(ContentError::NotFound);
        }
        if (--it->second.holds > 0) {
            return Released::Kept;
        }
        bytes_ -= ref.size;
        wipe(it->second.bytes);
        blobs_.erase(it);
        return Released::Dropped;
    }

    /// How many holds the content has (0 if it is not stored).
    [[nodiscard]] std::uint64_t holds(const ContentRef& ref) const {
        const auto it = blobs_.find(Key{ref.digest, ref.size});
        return it == blobs_.end() ? 0 : it->second.holds;
    }

    [[nodiscard]] std::expected<std::string_view, ContentError> get(const ContentRef& ref) const {
        const auto it = blobs_.find(Key{ref.digest, ref.size});
        if (it == blobs_.end()) {
            return std::unexpected(ContentError::NotFound);
        }
        return std::string_view{it->second.bytes};
    }

    [[nodiscard]] bool contains(const ContentRef& ref) const { return blobs_.contains(Key{ref.digest, ref.size}); }
    /// Distinct contents held.
    [[nodiscard]] std::size_t size() const noexcept { return blobs_.size(); }
    /// Bytes of distinct content held, each content counted once however many holds it has.
    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }

private:
    struct Key {
        Digest digest;
        std::uint64_t size;
        friend auto operator<=>(const Key&, const Key&) = default;
    };
    struct Blob {
        std::string bytes;
        std::uint64_t holds;
    };
    // Forgotten content must not linger in freed memory; the volatile writes cannot be elided.
    static void wipe(std::string& s) noexcept {
        volatile char* p = s.data();
        for (std::size_t i = 0; i < s.size(); ++i) {
            p[i] = '\0';
        }
    }
    // Ordered, so iteration (e.g. a future snapshot) is deterministic for bit-exact replay.
    std::map<Key, Blob> blobs_;
    std::uint64_t bytes_{0};
};

}  // namespace aios::core
