#pragma once

#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include "aios/core/content.hpp"
#include "aios/core/effect.hpp"
#include "aios/core/id.hpp"
#include "aios/core/sha256.hpp"

namespace aios::sim {

using core::ObjectId;

/// In-memory object store with transactional application of EffectSets.
///
/// Content is addressed by its SHA-256 and immutable (roadmap M3.1a): an object id names its
/// current version, a write makes a new version, and every version ever stored stays readable
/// by its digest. Identical content is stored once.
/// TODO(roadmap M3.1b): object names become Claims. TODO(roadmap M3.2): reclaim blobs no version
/// references once the undo log and audit no longer need them.
class ObjectStore {
public:
    void put(ObjectId id, std::string_view content) { objects_[id] = intern(content); }
    [[nodiscard]] std::optional<std::string> get(ObjectId id) const;
    [[nodiscard]] std::size_t size() const noexcept { return objects_.size(); }

    /// The digest of the object's current content, or nullopt if there is no such object.
    [[nodiscard]] std::optional<core::Digest> version(ObjectId id) const;
    /// The content stored under `digest`, or nullopt if nothing was ever stored under it.
    [[nodiscard]] std::optional<std::string> blob(const core::Digest& digest) const;
    /// How many distinct contents are stored.
    [[nodiscard]] std::size_t blob_count() const noexcept { return blobs_.size(); }

    /// Deterministic digest of the whole store, used by rollback and replay experiments.
    [[nodiscard]] std::uint64_t digest() const;

    /// Where proposers put the content their Effects reference (M1.5c2b2). Putting content
    /// changes no object: only an authorised Effect that references it does.
    [[nodiscard]] core::ContentStore& content() noexcept { return content_; }
    [[nodiscard]] const core::ContentStore& content() const noexcept { return content_; }

    /// A staged transaction: effects apply to a private copy until commit.
    class Txn {
    public:
        enum class Error : std::uint8_t {
            NoSuchObject,
            AlreadyExists,
            NotLocal,
            Closed,
            MissingContent,   ///< the effect references content the ContentStore does not hold
            VersionConflict,  ///< the target does not match the effect's compare-and-swap guard
        };

        std::expected<void, Error> apply(const core::Effect& effect);
        void commit();
        void rollback() noexcept {
            staged_.reset();
            new_blobs_.clear();
        }
        [[nodiscard]] bool open() const noexcept { return staged_.has_value(); }

    private:
        friend class ObjectStore;
        explicit Txn(ObjectStore& store) : store_(&store), staged_(store.objects_) {}

        ObjectStore* store_;
        /// Sets the effect's target to the content its reference names.
        std::expected<void, Error> write(std::map<ObjectId, core::Digest>& objs, const core::Effect& effect);
        /// Stages `content` (if the store lacks it) and returns its digest.
        core::Digest stage(std::string_view content);

        std::optional<std::map<ObjectId, core::Digest>> staged_;
        std::map<core::Digest, std::string> new_blobs_;  ///< Published only on commit.
    };

    [[nodiscard]] Txn begin() { return Txn{*this}; }

private:
    /// Stores `content` if it is new and returns its digest. Blobs are never changed or removed.
    core::Digest intern(std::string_view content);

    std::map<core::Digest, std::string> blobs_;
    std::map<ObjectId, core::Digest> objects_;
    core::ContentStore content_;
};

}  // namespace aios::sim
