#include "aios/sim/agent.hpp"

#include <array>
#include <cstddef>

namespace aios::sim {
namespace {

void revoke_all(core::CapTable& table, const core::CapSet& caps) {
    for (const auto& cap : caps.caps()) {
        table.revoke(cap.id);
    }
}

}  // namespace

std::expected<core::PrincipalId, AgentManager::Error> AgentManager::spawn(core::GoalId goal, core::PrincipalId user,
                                                                          const core::CapSet& user_caps,
                                                                          std::span<const Grant> grants) {
    if (Principals::is_agent(user)) {
        return std::unexpected(Error::NotAUser);
    }
    if (grants.size() > core::CapSet::kCapacity) {
        return std::unexpected(Error::TooManyGrants);
    }
    // Check every grant first, so a refusal derives (and spends table slots on) nothing.
    // TODO(roadmap M1.8): revoked slots are not reclaimed yet, so failures must not consume any.
    std::array<const core::Cap*, core::CapSet::kCapacity> parents{};
    for (std::size_t i = 0; i < grants.size(); ++i) {
        const auto& g = grants[i];
        for (const auto& parent : user_caps.caps()) {
            if (parent.target == g.target && core::includes(parent.rights, g.rights | core::Rights::Delegate) &&
                table_->root_of(parent) == user) {
                parents.at(i) = &parent;
                break;
            }
        }
        if (parents.at(i) == nullptr) {
            return std::unexpected(Error::NotDelegable);
        }
    }
    if (table_->size() + grants.size() > core::CapTable::kCapacity) {
        return std::unexpected(Error::TableFull);
    }
    const core::PrincipalId id = principals_->new_agent();
    core::CapSet derived{id};  // audited as the agent even with no grants
    for (std::size_t i = 0; i < grants.size(); ++i) {
        const auto child = table_->derive(*parents.at(i), grants[i].rights, id);  // held by the agent
        if (!child) {
            revoke_all(*table_, derived);
            return std::unexpected(Error::TableFull);
        }
        derived.add(*child);
    }
    try {
        agents_.emplace(id, Agent{id, goal, user, derived});
    } catch (...) {
        revoke_all(*table_, derived);  // never leave live authority with no holder
        throw;
    }
    return id;
}

bool AgentManager::retire(core::PrincipalId agent) {
    const auto it = agents_.find(agent);
    if (it == agents_.end()) {
        return false;
    }
    revoke_all(*table_, it->second.caps);
    agents_.erase(it);
    return true;
}

const Agent* AgentManager::find(core::PrincipalId agent) const {
    const auto it = agents_.find(agent);
    return it == agents_.end() ? nullptr : &it->second;
}

}  // namespace aios::sim
