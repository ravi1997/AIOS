#include "aios/kernel/cap/kernel_caps.hpp"

namespace aios::kernel::cap {
namespace {

KernelCapTables g_tables;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

}  // namespace

KernelCapTables& tables() noexcept {
    return g_tables;
}

bool selftest() noexcept {
    constexpr SpaceId kAgent = kMaxSpaces - 2;
    constexpr SpaceId kDriver = kMaxSpaces - 1;
    constexpr KObject kPort{.type = KObjectType::IoPort, .id = 0x3F8};
    KernelCapTables& t = g_tables;
    const std::size_t before = t.used_slots();

    auto root = t.create(kBootRootSpace, kPort, KRights::Read | KRights::Write | KRights::Delegate);
    if (!root) {
        return false;
    }
    auto agent = t.delegate(kBootRootSpace, *root, kAgent, KRights::Read | KRights::Delegate);
    auto driver = agent ? t.delegate(kAgent, *agent, kDriver, KRights::Read) : agent;
    const bool derived = driver && t.lookup(kDriver, *driver, KRights::Read).has_value() &&
                         t.lookup(kDriver, *driver, KRights::Write).error() == CapError::InsufficientRights &&
                         t.delegate(kDriver, *driver, kAgent, KRights::Read).error() == CapError::InsufficientRights;
    const bool revoked = t.revoke(kBootRootSpace, *root).value_or(0) == 2 &&
                         t.lookup(kDriver, driver.value_or(0), KRights::Read).error() == CapError::InvalidHandle;
    const bool removed = t.remove(kBootRootSpace, *root).has_value() && t.used_slots() == before;
    return derived && revoked && removed;
}

}  // namespace aios::kernel::cap
