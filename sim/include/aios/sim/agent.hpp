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

/// Creates an agent per Goal and destroys it afterwards (roadmap M8.1a).
class AgentManager {
public:
    enum class Error : std::uint8_t {
        NotDelegable,  ///< The user holds no live, delegable capability covering a grant.
        TooManyGrants,
        TableFull,
    };

    /// Agent principals are numbered from here, so they never collide with users.
    static constexpr std::uint64_t kFirstAgent = 1ULL << 32U;

    explicit AgentManager(core::CapTable& table) : table_(&table) {}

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
    std::map<core::PrincipalId, Agent> agents_;
    std::uint64_t next_{kFirstAgent};
};

}  // namespace aios::sim
