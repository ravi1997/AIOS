#pragma once

#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <string>

#include "aios/core/effect.hpp"
#include "aios/core/id.hpp"

namespace aios::sim {

using core::ObjectId;

/// In-memory object store with transactional application of EffectSets.
///
/// TODO(roadmap M1): objects should be content-addressed and immutable, with paths as Claims.
class ObjectStore {
public:
    void put(ObjectId id, std::string content) { objects_[id] = std::move(content); }
    [[nodiscard]] std::optional<std::string> get(ObjectId id) const;
    [[nodiscard]] std::size_t size() const noexcept { return objects_.size(); }

    /// Deterministic digest of the whole store, used by rollback and replay experiments.
    [[nodiscard]] std::uint64_t digest() const;

    /// A staged transaction: effects apply to a private copy until commit.
    class Txn {
    public:
        enum class Error : std::uint8_t { NoSuchObject, AlreadyExists, NotLocal, Closed };

        std::expected<void, Error> apply(const core::Effect& effect);
        void commit();
        void rollback() noexcept { staged_.reset(); }
        [[nodiscard]] bool open() const noexcept { return staged_.has_value(); }

    private:
        friend class ObjectStore;
        explicit Txn(ObjectStore& store) : store_(&store), staged_(store.objects_) {}

        ObjectStore* store_;
        std::optional<std::map<ObjectId, std::string>> staged_;
    };

    [[nodiscard]] Txn begin() { return Txn{*this}; }

private:
    std::map<ObjectId, std::string> objects_;
};

}  // namespace aios::sim
