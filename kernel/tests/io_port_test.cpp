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

namespace {

// A port that counts its reads, like a FIFO that loses a byte per read, and a user buffer that is
// either writable or not.
struct FakeMachine {
    bool writable = true;
    bool copy_fails = false;
    int reads = 0;
    std::uint64_t written = 0;
    bool output_writable(std::uint64_t /*out*/) const noexcept { return writable; }
    std::uint8_t inb(std::uint16_t port) noexcept {
        ++reads;
        return static_cast<std::uint8_t>(port + reads);
    }
    bool copy_out(std::uint64_t /*out*/, std::uint64_t value) noexcept {
        written = value;
        return !copy_fails;
    }
};

}  // namespace

TEST_CASE("PortIn reads the port exactly once into a writable buffer") {
    using aios::kernel::io::read_port;
    FakeMachine m;
    CHECK(read_port(port(0x60, KRights::Read), 0x1000, m) == SysError::Ok);
    CHECK(m.reads == 1);
    CHECK(m.written == 0x61);
}

TEST_CASE("PortIn never touches the port when it would refuse") {
    using aios::kernel::io::read_port;
    FakeMachine unwritable{.writable = false};
    CHECK(read_port(port(0x60, KRights::Read), 0x1000, unwritable) == SysError::BadUserPointer);
    CHECK(unwritable.reads == 0);
    FakeMachine null_buffer;
    CHECK(read_port(port(0x60, KRights::Read), 0, null_buffer) == SysError::BadUserPointer);
    CHECK(null_buffer.reads == 0);
    FakeMachine no_right;
    CHECK(read_port(port(0x60, KRights::Write), 0x1000, no_right) == SysError::InsufficientRights);
    CHECK(no_right.reads == 0);
    FakeMachine wrong_type;
    const CapView frame{.object = KObject{.type = KObjectType::Frame, .id = 0x60}, .rights = KRights::Read};
    CHECK(read_port(frame, 0x1000, wrong_type) == SysError::InvalidCapability);
    CHECK(wrong_type.reads == 0);
}

TEST_CASE("PortIn still reports a copy that fails after the check") {
    using aios::kernel::io::read_port;
    FakeMachine m{.copy_fails = true};
    CHECK(read_port(port(0x60, KRights::Read), 0x1000, m) == SysError::BadUserPointer);
    CHECK(m.reads == 1);
}
