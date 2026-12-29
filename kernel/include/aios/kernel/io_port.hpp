#pragma once

// I/O port capabilities (roadmap M14.1b2a). An IoPort capability names one port by its `id`; Read
// lets its holder read the port with the PortIn system call and Write lets it write the port with
// PortOut, one byte at a time. Hardware-free, so it is tested hosted.

#include <cstdint>
#include <expected>

#include "aios/kernel/cap/cap_table.hpp"
#include "aios/kernel/syscall.hpp"

namespace aios::kernel::io {

enum class PortAccess : std::uint8_t { In, Out };

/// The port `cap` grants for `access`: InvalidCapability unless it is an IoPort capability naming
/// a 16-bit port, InsufficientRights without Read (In) or Write (Out).
constexpr std::expected<std::uint16_t, sys::SysError> port_for(cap::CapView cap, PortAccess access) noexcept {
    if (cap.object.type != cap::KObjectType::IoPort || cap.object.id > 0xFFFF) {
        return std::unexpected(sys::SysError::InvalidCapability);
    }
    const auto need = access == PortAccess::In ? cap::KRights::Read : cap::KRights::Write;
    if (!cap::includes(cap.rights, need)) {
        return std::unexpected(sys::SysError::InsufficientRights);
    }
    return static_cast<std::uint16_t>(cap.object.id);
}

/// The byte PortOut writes: TooLarge unless `value` fits in one.
constexpr std::expected<std::uint8_t, sys::SysError> port_byte(std::uint64_t value) noexcept {
    if (value > 0xFF) {
        return std::unexpected(sys::SysError::TooLarge);
    }
    return static_cast<std::uint8_t>(value);
}

}  // namespace aios::kernel::io
