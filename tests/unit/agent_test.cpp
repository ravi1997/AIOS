// M8.1a: an agent is an ordinary protection domain created per Goal, holding only capabilities
// attenuated from its user's, and losing all of them when it is retired.

#include "aios/sim/agent.hpp"

#include <array>
#include <type_traits>

#include <doctest/doctest.h>

using namespace aios;
using core::ObjectId;
using core::Rights;
using sim::AgentManager;

namespace {
constexpr core::PrincipalId kUser{1};

static_assert(!std::is_copy_constructible_v<AgentManager> && !std::is_copy_assignable_v<AgentManager>,
              "a copy would share capability ids and could revoke another manager's agents");

struct Fixture {
    core::CapTable table;
    sim::Principals principals;
    core::CapSet user_caps;
    Fixture() {
        for (std::uint64_t i = 1; i <= 3; ++i) {
            if (auto cap = table.mint_root(kUser, ObjectId{i}, Rights::Read | Rights::Write | Rights::Delegate)) {
                user_caps.add(*cap);
            }
        }
    }
};
}  // namespace

TEST_CASE("a spawned agent holds exactly the attenuated rights it was granted") {
    Fixture f;
    AgentManager agents{f.table, f.principals};
    const std::array grants{sim::Grant{ObjectId{1}, Rights::Read}};
    const auto id = agents.spawn(core::GoalId{7}, kUser, f.user_caps, grants);
    REQUIRE(id.has_value());
    const sim::Agent* a = agents.find(*id);
    REQUIRE(a != nullptr);
    CHECK(a->goal == core::GoalId{7});
    CHECK(a->user == kUser);
    CHECK(a->caps.grants(ObjectId{1}, Rights::Read));
    CHECK_FALSE(a->caps.grants(ObjectId{1}, Rights::Write));
    CHECK_FALSE(a->caps.grants(ObjectId{2}, Rights::Read));
    for (const auto& cap : a->caps.caps()) {
        CHECK(f.table.live(cap));
        CHECK(f.table.root_of(cap) == kUser);  // authority still traces back to the user
    }
}

TEST_CASE("agents get distinct principals that are never the user's") {
    Fixture f;
    AgentManager agents{f.table, f.principals};
    const std::array grants{sim::Grant{ObjectId{1}, Rights::Read}};
    const auto a = agents.spawn(core::GoalId{1}, kUser, f.user_caps, grants);
    const auto b = agents.spawn(core::GoalId{2}, kUser, f.user_caps, grants);
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    CHECK(*a != *b);
    CHECK(*a != kUser);
    CHECK(*b != kUser);
}

TEST_CASE("an agent cannot be granted more than its user can delegate") {
    Fixture f;
    AgentManager agents{f.table, f.principals};
    const std::array too_much{sim::Grant{ObjectId{1}, Rights::Read}, sim::Grant{ObjectId{1}, Rights::Delete}};
    CHECK(agents.spawn(core::GoalId{1}, kUser, f.user_caps, too_much).error() == AgentManager::Error::NotDelegable);
    const std::array unknown{sim::Grant{ObjectId{9}, Rights::Read}};
    CHECK(agents.spawn(core::GoalId{1}, kUser, f.user_caps, unknown).error() == AgentManager::Error::NotDelegable);
    CHECK(agents.size() == 0);
}

TEST_CASE("retiring an agent revokes everything it held, and only that") {
    Fixture f;
    AgentManager agents{f.table, f.principals};
    const std::array grants{sim::Grant{ObjectId{1}, Rights::Read}, sim::Grant{ObjectId{2}, Rights::Write}};
    const auto id = agents.spawn(core::GoalId{1}, kUser, f.user_caps, grants);
    REQUIRE(id.has_value());
    const core::CapSet held = agents.find(*id)->caps;
    REQUIRE(agents.retire(*id));
    CHECK(agents.find(*id) == nullptr);
    for (const auto& cap : held.caps()) {
        CHECK_FALSE(f.table.live(cap));
    }
    for (const auto& cap : f.user_caps.caps()) {
        CHECK(f.table.live(cap));  // the user's own authority is untouched
    }
    CHECK_FALSE(agents.retire(*id));
}

TEST_CASE("two managers over one table never hand out the same agent principal") {
    Fixture f;
    AgentManager first{f.table, f.principals};
    AgentManager second{f.table, f.principals};
    const std::array grants{sim::Grant{ObjectId{1}, Rights::Read}};
    const auto a = first.spawn(core::GoalId{1}, kUser, f.user_caps, grants);
    const auto b = second.spawn(core::GoalId{2}, kUser, f.user_caps, grants);
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    CHECK(*a != *b);
    CHECK(f.principals.is_agent(*a));
    CHECK_FALSE(f.principals.is_agent(kUser));
}

TEST_CASE("an agent principal cannot act as the user that spawns another agent") {
    Fixture f;
    AgentManager agents{f.table, f.principals};
    const std::array grants{sim::Grant{ObjectId{1}, Rights::Read}};
    const core::PrincipalId fake_user{sim::Principals::kFirstAgent};
    CHECK(agents.spawn(core::GoalId{1}, fake_user, f.user_caps, grants).error() == AgentManager::Error::NotAUser);
}

TEST_CASE("an undelegable grant is refused before any capability is derived") {
    Fixture f;
    AgentManager agents{f.table, f.principals};
    // The first grant is fine, the second is not: nothing may be derived for the first.
    const std::array grants{sim::Grant{ObjectId{1}, Rights::Read}, sim::Grant{ObjectId{9}, Rights::Read}};
    const std::size_t before = f.table.available();
    CHECK(agents.spawn(core::GoalId{1}, kUser, f.user_caps, grants).error() == AgentManager::Error::NotDelegable);
    CHECK(f.table.available() == before);
}
