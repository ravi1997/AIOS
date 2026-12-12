#include "aios/sim/agent.hpp"

#include <optional>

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
    if (grants.size() > core::CapSet::kCapacity) {
        return std::unexpected(Error::TooManyGrants);
    }
    core::CapSet derived;
    for (const auto& g : grants) {
        std::optional<core::Cap> child;
        bool covered = false;
        for (const auto& parent : user_caps.caps()) {
            if (parent.target != g.target || !core::includes(parent.rights, g.rights | core::Rights::Delegate) ||
                table_->root_of(parent) != user) {
                continue;
            }
            covered = true;
            child = table_->derive(parent, g.rights);
            if (child) {
                break;
            }
        }
        if (!child) {
            revoke_all(*table_, derived);
            return std::unexpected(covered ? Error::TableFull : Error::NotDelegable);
        }
        derived.add(*child);
    }
    const core::PrincipalId id{next_};
    try {
        agents_.emplace(id, Agent{id, goal, user, derived});
    } catch (...) {
        revoke_all(*table_, derived);  // never leave live authority with no holder
        throw;
    }
    ++next_;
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
