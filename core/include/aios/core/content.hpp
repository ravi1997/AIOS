#pragma once

#include <cstdint>
#include <expected>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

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

namespace detail {

struct ContentStoreState {
    struct Key {
        Digest digest;
        std::uint64_t size;
        friend auto operator<=>(const Key&, const Key&) = default;
    };
    struct Blob {
        std::string bytes;
        std::uint64_t holds;
    };

    ContentStoreState() = default;
    ContentStoreState(const ContentStoreState&) = delete;
    ContentStoreState& operator=(const ContentStoreState&) = delete;
    ContentStoreState(ContentStoreState&&) = delete;
    ContentStoreState& operator=(ContentStoreState&&) = delete;

    ~ContentStoreState() {
        for (auto& [key, blob] : blobs) {
            wipe(blob.bytes);
        }
    }

    static void wipe(std::string& s) noexcept {
        volatile char* p = s.data();
        for (std::size_t i = 0; i < s.size(); ++i) {
            p[i] = '\0';
        }
    }

    // Ordered, so iteration (e.g. a future snapshot) is deterministic for bit-exact replay.
    std::map<Key, Blob> blobs;
    std::uint64_t bytes{0};
};

}  // namespace detail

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
/// Proposers take their hold with hold() (M1.5c2b3b1), so it goes away with the proposal.
/// TODO(roadmap M1.5c2b3b2): the model registry, tunables and services hold what they propose.
/// TODO(roadmap M1.5c2b3c): per-principal quotas. Persistence comes with the object store (M7.4).
class ContentHold;

class ContentStore {
public:
    enum class Released : std::uint8_t {
        Kept,     ///< other holds remain, the content stays
        Dropped,  ///< that was the last hold, the content is gone
    };

    ContentStore() : state_(std::make_shared<detail::ContentStoreState>()) {}
    ContentStore(const ContentStore&) = delete;  // holds are counted per store; a copy would double them
    ContentStore& operator=(const ContentStore&) = delete;
    ContentStore(ContentStore&&) noexcept = default;
    ContentStore& operator=(ContentStore&&) noexcept = default;
    ~ContentStore() = default;

    /// Stores `bytes` (once, however often they are put), takes one hold on them and returns
    /// their reference.
    ContentRef put(std::string_view bytes) {
        const auto ref = ContentRef::of(bytes);
        auto [it, inserted] = state_->blobs.try_emplace(detail::ContentStoreState::Key{ref.digest, ref.size},
                                                        detail::ContentStoreState::Blob{std::string{bytes}, 0});
        ++it->second.holds;
        if (inserted) {
            state_->bytes += ref.size;
        }
        return ref;
    }

    /// Stores `bytes` like put(), but the hold is owned by the returned ContentHold, which gives
    /// it up when it goes away. Proposers use this, so a refused or finished proposal leaks
    /// nothing.
    [[nodiscard]] ContentHold hold(std::string_view bytes);

    /// Takes one more hold on content that is already stored; never creates content. Whoever
    /// keeps a reference past its proposer (the Outbox, for what it sent) retains it.
    std::expected<void, ContentError> retain(const ContentRef& ref) {
        const auto it = state_->blobs.find(detail::ContentStoreState::Key{ref.digest, ref.size});
        if (it == state_->blobs.end()) {
            return std::unexpected(ContentError::NotFound);
        }
        ++it->second.holds;
        return {};
    }

    /// Retains existing content with a move-only owner; never creates content.
    [[nodiscard]] std::expected<ContentHold, ContentError> retain_hold(const ContentRef& ref);

    /// Gives up one hold. NotFound if the content is not held (never a negative count).
    std::expected<Released, ContentError> release(const ContentRef& ref) { return release(state_, ref); }

    /// How many holds the content has (0 if it is not stored).
    [[nodiscard]] std::uint64_t holds(const ContentRef& ref) const {
        const auto it = state_->blobs.find(detail::ContentStoreState::Key{ref.digest, ref.size});
        return it == state_->blobs.end() ? 0 : it->second.holds;
    }

    [[nodiscard]] std::expected<std::string_view, ContentError> get(const ContentRef& ref) const {
        const auto it = state_->blobs.find(detail::ContentStoreState::Key{ref.digest, ref.size});
        if (it == state_->blobs.end()) {
            return std::unexpected(ContentError::NotFound);
        }
        return std::string_view{it->second.bytes};
    }

    [[nodiscard]] bool contains(const ContentRef& ref) const {
        return state_->blobs.contains(detail::ContentStoreState::Key{ref.digest, ref.size});
    }
    /// Distinct contents held.
    [[nodiscard]] std::size_t size() const noexcept { return state_->blobs.size(); }
    /// Bytes of distinct content held, each content counted once however many holds it has.
    [[nodiscard]] std::uint64_t bytes() const noexcept { return state_->bytes; }

private:
    friend class ContentHold;
    static std::expected<Released, ContentError> release(const std::shared_ptr<detail::ContentStoreState>& state,
                                                         const ContentRef& ref) {
        const auto it = state->blobs.find(detail::ContentStoreState::Key{ref.digest, ref.size});
        if (it == state->blobs.end()) {
            return std::unexpected(ContentError::NotFound);
        }
        if (--it->second.holds > 0) {
            return Released::Kept;
        }
        state->bytes -= ref.size;
        detail::ContentStoreState::wipe(it->second.bytes);
        state->blobs.erase(it);
        return Released::Dropped;
    }

    std::shared_ptr<detail::ContentStoreState> state_;
};

/// Owns exactly one hold on stored content and gives it up when it goes away (M1.5c2b3b1).
///
/// Move-only: a copy would give the hold up twice. The backing state is shared so a hold remains
/// safe when its ContentStore is moved or destroyed; the bytes are wiped when the final store/hold
/// owner releases them. The hold is plumbing for storage, not authority.
class ContentHold {
public:
    ContentHold() noexcept = default;
    ContentHold(const ContentHold&) = delete;
    ContentHold& operator=(const ContentHold&) = delete;
    ContentHold(ContentHold&& other) noexcept = default;
    ContentHold& operator=(ContentHold&& other) noexcept {
        if (this != &other) {
            release();
            state_ = std::move(other.state_);
            ref_ = other.ref_;
        }
        return *this;
    }
    ~ContentHold() { release(); }

    [[nodiscard]] const ContentRef& ref() const noexcept { return ref_; }
    /// True until the hold is released or moved from.
    [[nodiscard]] bool held() const noexcept { return state_ != nullptr; }

    /// Gives the hold up now; later calls (and the destructor) do nothing.
    void release() noexcept {
        if (state_ == nullptr) {
            return;
        }
        auto state = std::move(state_);
        const auto released = ContentStore::release(state, ref_);
        (void)released;
    }

private:
    friend class ContentStore;
    ContentHold(ContentStore& store, const ContentRef& ref) noexcept : state_(store.state_), ref_(ref) {}

    std::shared_ptr<detail::ContentStoreState> state_;
    ContentRef ref_;
};

inline ContentHold ContentStore::hold(std::string_view bytes) {
    return ContentHold{*this, put(bytes)};
}

inline std::expected<ContentHold, ContentError> ContentStore::retain_hold(const ContentRef& ref) {
    if (const auto retained = retain(ref); !retained) {
        return std::unexpected(retained.error());
    }
    return ContentHold{*this, ref};
}

}  // namespace aios::core
