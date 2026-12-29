#include "aios/kernel/io_port.hpp"

#include <doctest/doctest.h>

using aios::kernel::cap::CapView;
using aios::kernel::cap::KObject;
using aios::kernel::cap::KObjectType;
using aios::kernel::cap::KRights;
using aios::kernel::io::port_for;
using aios::kernel::io::PortAccess;
using aios::kernel::sys::SysError;

namespace {

CapView port(std::uint64_t id, KRights rights) {
    return CapView{.object = KObject{.type = KObjectType::IoPort, .id = id}, .rights = rights};
}

}  // namespace

TEST_CASE("an I/O port capability grants its one port: Read to read it, Write to write it") {
    CHECK(port_for(port(0x64, KRights::Read), PortAccess::In) == 0x64);
    CHECK(port_for(port(0x80, KRights::Write), PortAccess::Out) == 0x80);
    CHECK(port_for(port(0x60, KRights::Read | KRights::Write), PortAccess::Out) == 0x60);
    CHECK(port_for(port(0xFFFF, KRights::Read), PortAccess::In) == 0xFFFF);
}

TEST_CASE("an I/O port capability without the right for the access is refused") {
    CHECK(port_for(port(0x64, KRights::Read), PortAccess::Out).error() == SysError::InsufficientRights);
    CHECK(port_for(port(0x80, KRights::Write), PortAccess::In).error() == SysError::InsufficientRights);
    CHECK(port_for(port(0x64, KRights::Delegate), PortAccess::In).error() == SysError::InsufficientRights);
}

TEST_CASE("only an I/O port capability naming a 16-bit port grants a port") {
    const CapView frame{.object = KObject{.type = KObjectType::Frame, .id = 0x64}, .rights = KRights::Read};
    CHECK(port_for(frame, PortAccess::In).error() == SysError::InvalidCapability);
    const CapView irq{.object = KObject{.type = KObjectType::Irq, .id = 1}, .rights = KRights::Write};
    CHECK(port_for(irq, PortAccess::Out).error() == SysError::InvalidCapability);
    CHECK(port_for(port(0x10000, KRights::Read), PortAccess::In).error() == SysError::InvalidCapability);
}

TEST_CASE("a byte written to a port must fit in a byte") {
    using aios::kernel::io::port_byte;
    CHECK(port_byte(0) == 0);
    CHECK(port_byte(0xFF) == 0xFF);
    CHECK(port_byte(0x100).error() == SysError::TooLarge);
    CHECK(port_byte(~std::uint64_t{0}).error() == SysError::TooLarge);
}
