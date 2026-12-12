#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <span>

#include "aios/core/cap_table.hpp"
#include "aios/core/capability.hpp"
#include "aios/core/id.hpp"

namespace aios::sim {

/// One right over one object that an agent needs for its Goal.
struct Grant {
    core::ObjectId target;
    core::Rights rights{core::Rights::None};
};

/// An agent: an ordinary protection domain, not a kernel object (Phase Zero decision).
/// It exists for one Goal, acts as its own principal, and holds only capabilities derived by
/// attenuation from its user's, so every right it has traces back to that user.
/// TODO(roadmap M8.1b): hold the Goal's Judge and run the Goal through the Governor.
struct Agent {
    core::PrincipalId id;
    core::GoalId goal;
    core::PrincipalId user;  ///< On whose behalf it acts.
    core::CapSet caps;       ///< Attenuated children of the user's capabilities.
};

/// Hands out principal ids. Users live below `kFirstAgent`, agents at or above it, and one
/// allocator shared by every AgentManager over the same CapTable keeps agent ids unique.
/// It must outlive every manager that uses it, like the CapTable.
class Principals {
public:
    static constexpr std::uint64_t kFirstAgent = 1ULL << 32U;

    Principals() = default;
    Principals(const Principals&) = delete;
    Principals& operator=(const Principals&) = delete;
    Principals(Principals&&) = delete;
    Principals& operator=(Principals&&) = delete;
    ~Principals() = default;

    [[nodiscard]] core::PrincipalId new_agent() noexcept { return core::PrincipalId{next_agent_++}; }
    [[nodiscard]] static constexpr bool is_agent(core::PrincipalId p) noexcept { return p.v >= kFirstAgent; }

private:
    std::uint64_t next_agent_{kFirstAgent};
};

/// Creates an agent per Goal and destroys it afterwards (roadmap M8.1a).
class AgentManager {
public:
    enum class Error : std::uint8_t {
        NotAUser,      ///< Only a user can spawn an agent; an agent cannot spawn one as a user.
        NotDelegable,  ///< The user holds no live, delegable capability covering a grant.
        TooManyGrants,
        TableFull,
    };

    AgentManager(core::CapTable& table, Principals& principals) : table_(&table), principals_(&principals) {}
    // A copy would share capability ids with the original, so retiring in one revokes the other.
    AgentManager(const AgentManager&) = delete;
    AgentManager& operator=(const AgentManager&) = delete;
    AgentManager(AgentManager&&) = delete;
    AgentManager& operator=(AgentManager&&) = delete;
    ~AgentManager() = default;

    /// Creates an agent for `goal`, deriving one capability per grant from `user_caps`.
    /// All or nothing: if any grant cannot be derived, the ones already derived are revoked.
    std::expected<core::PrincipalId, Error> spawn(core::GoalId goal, core::PrincipalId user,
                                                  const core::CapSet& user_caps, std::span<const Grant> grants);

    /// Revokes every capability the agent holds and forgets it. False if there is no such agent.
    bool retire(core::PrincipalId agent);

    [[nodiscard]] const Agent* find(core::PrincipalId agent) const;
    [[nodiscard]] std::size_t size() const noexcept { return agents_.size(); }

private:
    core::CapTable* table_;
    Principals* principals_;
    std::map<core::PrincipalId, Agent> agents_;
};

}  // namespace aios::sim
