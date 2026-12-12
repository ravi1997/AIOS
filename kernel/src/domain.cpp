#include "aios/kernel/domain.hpp"

#include <cstdint>

#include "aios/kernel/arch/x86_64/idt.hpp"
#include "aios/kernel/arch/x86_64/usermode.hpp"
#include "aios/kernel/cap/kernel_caps.hpp"
#include "aios/kernel/serial.hpp"
#include "aios/kernel/syscall.hpp"

namespace aios::kernel {
namespace {

constexpr std::uint64_t kUserCode = 0x400000;
constexpr std::uint64_t kUserStackPage = 0x7fffffffe000;
constexpr std::uint64_t kFaultTag = 1ULL << 63;

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
const Domain* g_current = nullptr;
arch::KernelContext g_return_context;
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

void deny(const char* why) noexcept {
    serial::write("AIOS kernel: domain ");
    serial::write_dec(g_current->id);
    serial::write(" syscall denied: ");
    serial::write(why);
    serial::write("\n");
}

sys::SysError debug_write(std::uint64_t handle, std::uint64_t ptr, std::uint64_t len) noexcept {
    if (handle > UINT32_MAX) {
        deny("invalid capability");
        return sys::SysError::InvalidCapability;
    }
    auto console = cap::tables().lookup(g_current->space, static_cast<cap::CapHandle>(handle), cap::KRights::Write);
    if (!console) {
        const bool rights = console.error() == cap::CapError::InsufficientRights;
        deny(rights ? "missing Write right" : "invalid capability");
        return rights ? sys::SysError::InsufficientRights : sys::SysError::InvalidCapability;
    }
    if (console->object.type != cap::KObjectType::IoPort || console->object.id != 0x3F8) {
        deny("capability is not the console");
        return sys::SysError::InvalidCapability;
    }
    if (len > sys::kMaxDebugWrite) {
        deny("write too large");
        return sys::SysError::TooLarge;
    }
    char buf[sys::kMaxDebugWrite + 1] = {};
    if (!mm::copy_from_user(g_current->memory, ptr, buf, len)) {
        deny("bad user pointer");
        return sys::SysError::BadUserPointer;
    }
    serial::write(buf);
    return sys::SysError::Ok;
}

}  // namespace

std::expected<Domain, mm::MmError> create_domain(std::uint32_t id, cap::SpaceId space, const void* code,
                                                 std::uint64_t code_size) noexcept {
    auto memory = mm::new_user_space();
    if (!memory) {
        return std::unexpected(memory.error());
    }
    if (auto r = mm::map_user_page(*memory, kUserCode, mm::PageFlags::None, code, code_size); !r) {
        return std::unexpected(r.error());
    }
    if (auto r =
            mm::map_user_page(*memory, kUserStackPage, mm::PageFlags::Writable | mm::PageFlags::NoExecute, nullptr, 0);
        !r) {
        return std::unexpected(r.error());
    }
    return Domain{
        .id = id, .space = space, .memory = *memory, .entry = kUserCode, .stack_top = kUserStackPage + mm::kPageSize};
}

DomainExit run_domain(const Domain& domain, std::uint64_t arg0, std::uint64_t arg1) noexcept {
    g_current = &domain;
    mm::activate(domain.memory);
    const std::uint64_t status = arch::enter_user(g_return_context, domain.entry, domain.stack_top, arg0, arg1);
    arch::disable_interrupts();
    mm::activate_kernel();
    g_current = nullptr;
    const bool faulted = (status & kFaultTag) != 0;
    return DomainExit{.faulted = faulted, .status = status & ~kFaultTag};
}

void kill_current_domain(std::uint64_t vector) noexcept {
    serial::write("AIOS kernel: domain ");
    serial::write_dec(g_current == nullptr ? 0 : g_current->id);
    serial::write(" killed by ");
    serial::write(arch::exception_mnemonic(vector));
    serial::write("\n");
    arch::resume_kernel(g_return_context, kFaultTag | vector);
}

}  // namespace aios::kernel

extern "C" std::uint64_t aios_syscall_dispatch(std::uint64_t nr, std::uint64_t a0, std::uint64_t a1, std::uint64_t a2,
                                               std::uint64_t /*a3*/, std::uint64_t /*a4*/) noexcept {
    using aios::kernel::sys::Number;
    using aios::kernel::sys::SysError;
    switch (static_cast<Number>(nr)) {
        case Number::Exit: aios::kernel::arch::resume_kernel(aios::kernel::g_return_context, a0 & ~(1ULL << 63));
        case Number::DebugWrite: return static_cast<std::uint64_t>(aios::kernel::debug_write(a0, a1, a2));
    }
    return static_cast<std::uint64_t>(SysError::UnknownCall);
}
