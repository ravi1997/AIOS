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
/// TODO(roadmap M1.5c2b3): reference counts and forgetting (Memory's forget drops content),
/// per-principal quotas, and persistence with the object store (M7.4).
class ContentStore {
public:
    /// Stores `bytes` (once, however often they are put) and returns their reference.
    ContentRef put(std::string_view bytes) {
        const auto ref = ContentRef::of(bytes);
        blobs_.try_emplace(Key{ref.digest, ref.size}, bytes);
        return ref;
    }

    [[nodiscard]] std::expected<std::string_view, ContentError> get(const ContentRef& ref) const {
        const auto it = blobs_.find(Key{ref.digest, ref.size});
        if (it == blobs_.end()) {
            return std::unexpected(ContentError::NotFound);
        }
        return std::string_view{it->second};
    }

    [[nodiscard]] bool contains(const ContentRef& ref) const { return blobs_.contains(Key{ref.digest, ref.size}); }
    /// Distinct contents held.
    [[nodiscard]] std::size_t size() const noexcept { return blobs_.size(); }

private:
    struct Key {
        Digest digest;
        std::uint64_t size;
        friend auto operator<=>(const Key&, const Key&) = default;
    };
    // Ordered, so iteration (e.g. a future snapshot) is deterministic for bit-exact replay.
    std::map<Key, std::string> blobs_;
};

}  // namespace aios::core
