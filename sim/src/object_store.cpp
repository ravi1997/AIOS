#include "aios/sim/object_store.hpp"

namespace aios::sim {

core::Digest ObjectStore::intern(std::string_view content) {
    const core::Digest d = core::Sha256::hash(content);
    blobs_.try_emplace(d, content);
    return d;
}

std::optional<std::string> ObjectStore::get(ObjectId id) const {
    if (auto it = objects_.find(id); it != objects_.end()) {
        return blob(it->second);
    }
    return std::nullopt;
}

std::optional<core::Digest> ObjectStore::version(ObjectId id) const {
    if (auto it = objects_.find(id); it != objects_.end()) {
        return it->second;
    }
    return std::nullopt;
}

std::optional<std::string> ObjectStore::blob(const core::Digest& digest) const {
    if (auto it = blobs_.find(digest); it != blobs_.end()) {
        return it->second;
    }
    return std::nullopt;
}

std::uint64_t ObjectStore::digest() const {
    std::uint64_t h = 14695981039346656037ULL;
    auto mix = [&h](std::uint64_t byte) {
        h ^= byte;
        h *= 1099511628211ULL;
    };
    for (const auto& [id, version] : objects_) {
        const std::string& content = blobs_.at(version);
        for (unsigned s = 0; s < 64; s += 8) {
            mix((id.v >> s) & 0xFFU);
        }
        for (const char c : content) {
            mix(static_cast<std::uint8_t>(c));
        }
        mix(0xFFU);  // separator
    }
    return h;
}

std::expected<void, ObjectStore::Txn::Error> ObjectStore::Txn::write(std::map<ObjectId, core::Digest>& objs,
                                                                     const core::Effect& effect) {
    const auto content = store_->content_.get(effect.payload);
    if (!content) {
        return std::unexpected(Error::MissingContent);
    }
    objs[effect.target] = stage(*content);
    return {};
}

std::expected<void, ObjectStore::Txn::Error> ObjectStore::Txn::apply(const core::Effect& effect) {
    if (!staged_) {
        return std::unexpected(Error::Closed);
    }
    auto& objs = *staged_;
    if (!effect.expected_version.required && effect.expected_version.version.has_value()) {
        return std::unexpected(Error::VersionConflict);
    }
    if (effect.expected_version.required) {
        const auto it = objs.find(effect.target);
        const std::optional<core::Digest> current =
            it == objs.end() ? std::nullopt : std::optional<core::Digest>{it->second};
        if (current != effect.expected_version.version) {
            return std::unexpected(Error::VersionConflict);
        }
    }
    switch (effect.op) {
        case core::Operation::Read: return {};
        case core::Operation::Create:
            if (objs.contains(effect.target)) {
                return std::unexpected(Error::AlreadyExists);
            }
            return write(objs, effect);
        case core::Operation::Write:
            if (!objs.contains(effect.target)) {
                return std::unexpected(Error::NoSuchObject);
            }
            return write(objs, effect);
        case core::Operation::Delete:
            if (objs.erase(effect.target) == 0) {
                return std::unexpected(Error::NoSuchObject);
            }
            return {};
        case core::Operation::Send:
        case core::Operation::Export:
            // Leaves the store; handled by the outbox, not by a local transaction.
            return std::unexpected(Error::NotLocal);
    }
    return std::unexpected(Error::NotLocal);
}

core::Digest ObjectStore::Txn::stage(std::string_view content) {
    const core::Digest d = core::Sha256::hash(content);
    if (!store_->blobs_.contains(d)) {
        new_blobs_.try_emplace(d, content);
    }
    return d;
}

void ObjectStore::Txn::commit() {
    if (staged_) {
        store_->blobs_.merge(new_blobs_);
        new_blobs_.clear();
        store_->objects_ = std::move(*staged_);
        staged_.reset();
    }
}

}  // namespace aios::sim
