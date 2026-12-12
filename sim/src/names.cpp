#include "aios/sim/names.hpp"

namespace aios::sim {
namespace {

constexpr const char* kPredicate = "name";

core::Claim name_claim(core::ObjectId object, std::string_view name, core::PrincipalId by, core::Instant at) {
    core::Claim c{};
    c.subject = object;
    c.predicate = kPredicate;
    c.object = std::string(name);
    c.valid_from = at;
    c.recorded_at = at;
    c.status = core::EpistemicStatus::UserAsserted;
    c.owner = by;
    return c;
}

}  // namespace

std::expected<core::ClaimId, NameIndex::Error> NameIndex::bind(core::ObjectId object, std::string_view name,
                                                               core::PrincipalId by, core::Instant at) {
    if (name.empty()) {
        return std::unexpected(Error::EmptyName);
    }
    if (!log_.claims().empty() && at < log_.claims().back().recorded_at) {
        return std::unexpected(Error::OutOfOrder);
    }
    if (auto it = taken_.find(name); it != taken_.end()) {
        if (it->second == object) {
            return current_.at(object);  // already called that
        }
        return std::unexpected(Error::NameTaken);
    }
    // Copy `name` and allocate every index node before touching the log: `name` may view a
    // Claim inside the log, and nothing below may fail between the append and the index update.
    core::Claim c = name_claim(object, name, by, at);
    c.id = core::ClaimId{next_id_ + (current_.contains(object) ? 1 : 0)};
    std::map<std::string, core::ObjectId, std::less<>> staged_name;
    staged_name.emplace(c.object, object);
    std::map<core::ObjectId, core::ClaimId> staged_current;
    staged_current.emplace(object, c.id);
    auto name_node = staged_name.extract(staged_name.begin());
    auto current_node = staged_current.extract(staged_current.begin());

    if (current_.contains(object)) {
        if (auto closed = close(object, by, at); !closed) {
            return std::unexpected(closed.error());
        }
    }
    if (!log_.append(c)) {
        return std::unexpected(Error::OutOfOrder);
    }
    ++next_id_;
    // Node insertion does not allocate.
    current_.insert(std::move(current_node));
    taken_.insert(std::move(name_node));
    return c.id;
}

std::expected<void, NameIndex::Error> NameIndex::unbind(core::ObjectId object, core::PrincipalId by, core::Instant at) {
    if (!current_.contains(object)) {
        return std::unexpected(Error::NotNamed);
    }
    if (at < log_.claims().back().recorded_at) {
        return std::unexpected(Error::OutOfOrder);
    }
    return close(object, by, at);
}

std::expected<void, NameIndex::Error> NameIndex::close(core::ObjectId object, core::PrincipalId by, core::Instant at) {
    const core::Claim* old = log_.find(current_.at(object));
    if (old == nullptr) {
        return std::unexpected(Error::NotNamed);
    }
    // Same fact, now known to have held only until `at`.
    core::Claim end = name_claim(object, old->object, by, old->valid_from);
    end.id = core::ClaimId{next_id_++};
    end.recorded_at = at;
    end.valid_to = at;
    end.supersedes = old->id;
    const std::string name = old->object;
    if (!log_.append(end)) {
        return std::unexpected(Error::OutOfOrder);
    }
    taken_.erase(name);
    current_.erase(object);
    return {};
}

std::optional<core::ObjectId> NameIndex::resolve(std::string_view name, services::AsOf t) const {
    const auto hits = log_.query(services::Pattern{.predicate = kPredicate, .object = std::string(name)}, t);
    if (hits.empty()) {
        return std::nullopt;
    }
    return hits.front().subject;
}

std::optional<std::string> NameIndex::name_of(core::ObjectId object, services::AsOf t) const {
    const auto hits = log_.query(services::Pattern{.subject = object, .predicate = kPredicate}, t);
    if (hits.empty()) {
        return std::nullopt;
    }
    return hits.front().object;
}

}  // namespace aios::sim
