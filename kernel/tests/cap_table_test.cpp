#include "aios/kernel/cap/cap_table.hpp"

#include <cstdint>

#include <doctest/doctest.h>

using namespace aios::kernel::cap;

namespace {

using Tables = CapTables<16, 3, 8>;  // 16 slots in all, 3 spaces of 8 handles
constexpr SpaceId kRoot = 0;
constexpr SpaceId kAgent = 1;
constexpr SpaceId kDriver = 2;
constexpr KObject kFrame{.type = KObjectType::Frame, .id = 0x1000};
constexpr KRights kRw = KRights::Read | KRights::Write;
constexpr KRights kAll = KRights::Read | KRights::Write | KRights::Delegate;

}  // namespace

TEST_CASE("create mints a root capability that lookup finds with its rights") {
    Tables t;
    const CapHandle h = t.create(kRoot, kFrame, kAll).value();
    const CapView v = t.lookup(kRoot, h, KRights::Read).value();
    CHECK(v.object == kFrame);
    CHECK(v.rights == kAll);
}

TEST_CASE("lookup refuses unknown handles, other spaces' handles and missing rights") {
    Tables t;
    const CapHandle h = t.create(kRoot, kFrame, KRights::Read).value();
    CHECK(t.lookup(kRoot, h + 1, KRights::Read).error() == CapError::InvalidHandle);
    CHECK(t.lookup(kAgent, h, KRights::Read).error() == CapError::InvalidHandle);
    CHECK(t.lookup(kRoot, h, KRights::Write).error() == CapError::InsufficientRights);
    CHECK(t.lookup(7, h, KRights::Read).error() == CapError::InvalidSpace);
}

TEST_CASE("attenuate only ever removes rights") {
    Tables t;
    const CapHandle h = t.create(kRoot, kFrame, kRw).value();
    const CapHandle ro = t.attenuate(kRoot, h, KRights::Read).value();
    CHECK(t.lookup(kRoot, ro, KRights::Read).has_value());
    CHECK(t.lookup(kRoot, ro, KRights::Write).error() == CapError::InsufficientRights);
    CHECK(t.attenuate(kRoot, ro, kRw).error() == CapError::WouldAmplify);
}

TEST_CASE("delegate needs the Delegate right and lands in the other space") {
    Tables t;
    const CapHandle no_delegate = t.create(kRoot, kFrame, kRw).value();
    CHECK(t.delegate(kRoot, no_delegate, kAgent, KRights::Read).error() == CapError::InsufficientRights);

    const CapHandle h = t.create(kRoot, kFrame, kAll).value();
    const CapHandle given = t.delegate(kRoot, h, kAgent, KRights::Read).value();
    CHECK(t.lookup(kAgent, given, KRights::Read).value().object == kFrame);
    CHECK(t.lookup(kAgent, given, KRights::Write).error() == CapError::InsufficientRights);
    CHECK(t.delegate(kRoot, h, kAgent, KRights::Read | KRights::Execute).error() == CapError::WouldAmplify);
}

TEST_CASE("revoke removes every descendant in every space but keeps the capability itself") {
    Tables t;
    const CapHandle root = t.create(kRoot, kFrame, kAll).value();
    const CapHandle agent = t.delegate(kRoot, root, kAgent, kAll).value();
    const CapHandle driver = t.delegate(kAgent, agent, kDriver, KRights::Read).value();
    const CapHandle agent_ro = t.attenuate(kAgent, agent, KRights::Read).value();
    CHECK(t.used_slots() == 4);

    CHECK(t.revoke(kRoot, root).value() == 3);
    CHECK(t.lookup(kRoot, root, KRights::Read).has_value());
    CHECK(t.lookup(kAgent, agent, KRights::Read).error() == CapError::InvalidHandle);
    CHECK(t.lookup(kAgent, agent_ro, KRights::Read).error() == CapError::InvalidHandle);
    CHECK(t.lookup(kDriver, driver, KRights::Read).error() == CapError::InvalidHandle);
    CHECK(t.used_slots() == 1);
}

TEST_CASE("revoking a middle capability leaves its parent and siblings alone") {
    Tables t;
    const CapHandle root = t.create(kRoot, kFrame, kAll).value();
    const CapHandle a = t.delegate(kRoot, root, kAgent, kAll).value();
    const CapHandle b = t.delegate(kRoot, root, kDriver, kAll).value();
    const CapHandle a_child = t.delegate(kAgent, a, kDriver, KRights::Read).value();
    CHECK(t.revoke(kAgent, a).value() == 1);
    CHECK(t.lookup(kDriver, a_child, KRights::Read).error() == CapError::InvalidHandle);
    CHECK(t.lookup(kDriver, b, KRights::Read).has_value());
    CHECK(t.lookup(kAgent, a, KRights::Read).has_value());
}

TEST_CASE("remove deletes a capability with its descendants and frees the handle for reuse") {
    Tables t;
    const CapHandle root = t.create(kRoot, kFrame, kAll).value();
    const CapHandle a = t.delegate(kRoot, root, kAgent, kAll).value();
    (void)t.delegate(kAgent, a, kDriver, KRights::Read).value();
    CHECK(t.remove(kAgent, a).has_value());
    CHECK(t.used_slots() == 1);
    CHECK(t.delegate(kRoot, root, kAgent, KRights::Read).value() == a);  // lowest free handle again
}

TEST_CASE("tables report full instead of allocating") {
    CapTables<4, 2, 2> t;
    const CapHandle h = t.create(0, kFrame, kAll).value();
    (void)t.attenuate(0, h, KRights::Read).value();
    CHECK(t.attenuate(0, h, KRights::Read).error() == CapError::SpaceFull);
    (void)t.delegate(0, h, 1, KRights::Read).value();
    (void)t.delegate(0, h, 1, KRights::Read).value();
    CHECK(t.used_slots() == 4);
    CHECK(t.create(1, kFrame, kAll).error() == CapError::SpaceFull);
}

TEST_CASE("the slot pool running out is reported") {
    CapTables<2, 2, 4> t;
    const CapHandle h = t.create(0, kFrame, kAll).value();
    (void)t.attenuate(0, h, KRights::Read).value();
    CHECK(t.attenuate(0, h, KRights::Read).error() == CapError::OutOfSlots);
}

TEST_CASE("deep delegation chains revoke without recursion limits") {
    CapTables<64, 2, 64> t;
    CapHandle h = t.create(0, kFrame, kAll).value();
    const CapHandle root = h;
    for (int i = 0; i < 60; ++i) {
        h = t.attenuate(0, h, kAll).value();
    }
    CHECK(t.revoke(0, root).value() == 60);
    CHECK(t.used_slots() == 1);
}

TEST_CASE("clear_space removes every capability in a space and what it delegated") {
    Tables t;
    const CapHandle root = t.create(kRoot, kFrame, kAll).value();
    const CapHandle agent = t.delegate(kRoot, root, kAgent, kAll).value();
    const CapHandle own = t.create(kAgent, kFrame, KRights::Read).value();
    const CapHandle driver = t.delegate(kAgent, agent, kDriver, KRights::Read).value();
    CHECK(t.clear_space(kAgent) == 3);
    CHECK(t.lookup(kAgent, agent, KRights::Read).error() == CapError::InvalidHandle);
    CHECK(t.lookup(kAgent, own, KRights::Read).error() == CapError::InvalidHandle);
    CHECK(t.lookup(kDriver, driver, KRights::Read).error() == CapError::InvalidHandle);
    CHECK(t.lookup(kRoot, root, KRights::Read).has_value());  // what the space was given from stays
    CHECK(t.used_slots() == 1);
    CHECK(t.clear_space(7) == 0);
}

TEST_CASE("names tells whether any capability, in any space, still names an object") {
    Tables t;
    constexpr KObject kOther{.type = KObjectType::Frame, .id = 0x2000};
    CHECK_FALSE(t.names(kFrame));
    const CapHandle root = t.create(kRoot, kFrame, kAll).value();
    const CapHandle copy = t.delegate(kRoot, root, kAgent, KRights::Read).value();
    CHECK(t.names(kFrame));
    CHECK_FALSE(t.names(kOther));
    CHECK(t.revoke(kRoot, root).has_value());
    CHECK(t.names(kFrame));  // the root itself remains
    CHECK(t.remove(kRoot, root).has_value());
    CHECK_FALSE(t.names(kFrame));
    CHECK_FALSE(t.lookup(kAgent, copy, KRights::Read).has_value());
}
