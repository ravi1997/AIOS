#include "aios/kernel/domain.hpp"

#include <cstddef>
#include <cstdint>

#include "aios/kernel/arch/x86_64/gdt.hpp"
#include "aios/kernel/arch/x86_64/idt.hpp"
#include "aios/kernel/arch/x86_64/usermode.hpp"
#include "aios/kernel/cap/kernel_caps.hpp"
#include "aios/kernel/ipc/ipc.hpp"
#include "aios/kernel/serial.hpp"
#include "aios/kernel/syscall.hpp"

namespace aios::kernel {
namespace {

constexpr std::uint64_t kUserCode = 0x400000;
constexpr std::uint64_t kUserStackPage = 0x7fffffffe000;
constexpr std::size_t kMaxThreads = 16;
constexpr std::size_t kMaxEndpoints = 16;
constexpr std::size_t kKernelStack = 16 * 1024;

struct Thread {
    Domain domain;
    arch::KernelContext context;
    std::uint64_t arg0 = 0;
    std::uint64_t arg1 = 0;
    DomainExit exit;
    bool used = false;
    bool reported = false;
};

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
Thread g_threads[kMaxThreads];
alignas(16) std::uint8_t g_stacks[kMaxThreads][kKernelStack];
ipc::Ipc<kMaxThreads, kMaxEndpoints> g_ipc;
arch::KernelContext g_scheduler;
ipc::ThreadId g_current = ipc::kNoThread;
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

Thread& current() noexcept {
    return g_threads[g_current];
}

std::uint64_t stack_top(ipc::ThreadId t) noexcept {
    return reinterpret_cast<std::uint64_t>(&g_stacks[t][kKernelStack]);
}

/// Gives the CPU back to the scheduler. Returns when this thread is picked again.
void yield_to_scheduler() noexcept {
    arch::switch_context(current().context, g_scheduler);
}

/// Ends the current thread for good: it is never switched back to.
[[noreturn]] void finish_current(DomainExit how) noexcept {
    current().exit = how;
    g_ipc.exit(g_current);
    arch::KernelContext discarded;
    arch::switch_context(discarded, g_scheduler);
    __builtin_unreachable();
}

/// First code a new thread runs, on its own kernel stack: drop to ring 3.
extern "C" [[noreturn]] void aios_thread_start() noexcept {
    Thread& t = current();
    arch::KernelContext unused;
    (void)arch::enter_user(unused, t.domain.entry, t.domain.stack_top, t.arg0, t.arg1);
    __builtin_unreachable();  // threads leave through finish_current
}

void deny(const char* why) noexcept {
    serial::write("AIOS kernel: domain ");
    serial::write_dec(current().domain.id);
    serial::write(" syscall denied: ");
    serial::write(why);
    serial::write("\n");
}

/// The capability behind `handle` in the current domain's space, of type `type`, with `need`.
std::expected<cap::CapView, sys::SysError> capability(std::uint64_t handle, cap::KObjectType type, cap::KRights need,
                                                      const char* need_text) noexcept {
    if (handle > UINT32_MAX) {
        deny("invalid capability");
        return std::unexpected(sys::SysError::InvalidCapability);
    }
    auto found = cap::tables().lookup(current().domain.space, static_cast<cap::CapHandle>(handle), need);
    if (!found) {
        const bool rights = found.error() == cap::CapError::InsufficientRights;
        deny(rights ? need_text : "invalid capability");
        return std::unexpected(rights ? sys::SysError::InsufficientRights : sys::SysError::InvalidCapability);
    }
    if (found->object.type != type) {
        deny("wrong object type");
        return std::unexpected(sys::SysError::InvalidCapability);
    }
    return *found;
}

sys::SysError debug_write(std::uint64_t handle, std::uint64_t ptr, std::uint64_t len) noexcept {
    auto console = capability(handle, cap::KObjectType::IoPort, cap::KRights::Write, "missing Write right");
    if (!console) {
        return console.error();
    }
    if (console->object.id != 0x3F8) {
        deny("capability is not the console");
        return sys::SysError::InvalidCapability;
    }
    if (len > sys::kMaxDebugWrite) {
        deny("write too large");
        return sys::SysError::TooLarge;
    }
    char buf[sys::kMaxDebugWrite + 1] = {};
    if (!mm::copy_from_user(current().domain.memory, ptr, buf, len)) {
        deny("bad user pointer");
        return sys::SysError::BadUserPointer;
    }
    serial::write(buf);
    return sys::SysError::Ok;
}

std::expected<ipc::Message, sys::SysError> message_from_user(std::uint64_t ptr) noexcept {
    ipc::Message m;
    if (!mm::copy_from_user(current().domain.memory, ptr, &m, sizeof m) || m.length > ipc::Message::kMaxPayload) {
        deny("bad user pointer");
        return std::unexpected(sys::SysError::BadUserPointer);
    }
    return m;
}

sys::SysError to_sys(ipc::IpcError e) noexcept {
    switch (e) {
        case ipc::IpcError::None: return sys::SysError::Ok;
        case ipc::IpcError::PeerDied: return sys::SysError::PeerDied;
        case ipc::IpcError::NoCaller: return sys::SysError::NoCaller;
        case ipc::IpcError::ReplyPending: return sys::SysError::ReplyPending;
        default: return sys::SysError::InvalidCapability;
    }
}

/// After an operation that may have blocked: run others until this thread is ready again, then
/// deliver its inbox to `out` (0 = no delivery).
sys::SysError finish_ipc(std::expected<ipc::Outcome, ipc::IpcError> outcome, std::uint64_t out) noexcept {
    if (!outcome) {
        return to_sys(outcome.error());
    }
    if (*outcome == ipc::Outcome::Blocked) {
        yield_to_scheduler();
    }
    if (const auto r = g_ipc.result(g_current); r != ipc::IpcError::None) {
        return to_sys(r);
    }
    if (out != 0 && !mm::copy_to_user(current().domain.memory, out, &g_ipc.inbox(g_current), sizeof(ipc::Message))) {
        deny("bad user pointer");
        return sys::SysError::BadUserPointer;
    }
    return sys::SysError::Ok;
}

sys::SysError ipc_call(sys::Number nr, std::uint64_t a0, std::uint64_t a1, std::uint64_t a2) noexcept {
    using sys::Number;
    if (nr == Number::Reply) {
        auto m = message_from_user(a0);
        return m ? to_sys(g_ipc.reply(g_current, *m).error_or(ipc::IpcError::None)) : m.error();
    }
    const bool receive = nr == Number::Recv;
    auto ep = capability(a0, cap::KObjectType::Endpoint, receive ? cap::KRights::Receive : cap::KRights::Send,
                         receive ? "missing Receive right" : "missing Send right");
    if (!ep) {
        return ep.error();
    }
    const auto id = static_cast<ipc::EndpointId>(ep->object.id);
    if (receive) {
        return finish_ipc(g_ipc.recv(g_current, id), a1);
    }
    auto m = message_from_user(a1);
    if (!m) {
        return m.error();
    }
    if (nr == Number::Send) {
        return finish_ipc(g_ipc.send(g_current, id, *m), 0);
    }
    return finish_ipc(g_ipc.call(g_current, id, *m), a2);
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

bool spawn(const Domain& domain, std::uint64_t arg0, std::uint64_t arg1) noexcept {
    ipc::ThreadId t = 0;
    while (t < kMaxThreads && g_threads[t].used) {
        ++t;
    }
    if (t == kMaxThreads || !g_ipc.start(t)) {
        return false;
    }
    g_threads[t] = Thread{
        .domain = domain, .context = {}, .arg0 = arg0, .arg1 = arg1, .exit = {}, .used = true, .reported = false};
    // A fresh stack that switch_context "returns" into aios_thread_start with six zero registers.
    auto* top = reinterpret_cast<std::uint64_t*>(stack_top(t));
    top[-1] = 0;  // keeps the entry 16-byte aligned as after a call
    top[-2] = reinterpret_cast<std::uint64_t>(&aios_thread_start);
    for (int i = 3; i <= 8; ++i) {
        top[-i] = 0;
    }
    g_threads[t].context.rsp = reinterpret_cast<std::uint64_t>(&top[-8]);
    return true;
}

std::uint32_t run_until_idle() noexcept {
    for (ipc::ThreadId t = g_ipc.pick_next(); t != ipc::kNoThread; t = g_ipc.pick_next()) {
        g_current = t;
        mm::activate(current().domain.memory);
        arch::set_syscall_stack(stack_top(t));
        arch::set_ring0_stack(stack_top(t));
        arch::switch_context(g_scheduler, current().context);
        arch::disable_interrupts();
    }
    g_current = ipc::kNoThread;
    mm::activate_kernel();
    std::uint32_t blocked = 0;
    for (ipc::ThreadId t = 0; t < kMaxThreads; ++t) {
        Thread& th = g_threads[t];
        if (!th.used) {
            continue;
        }
        if (g_ipc.state(t) != ipc::ThreadState::Dead) {
            ++blocked;
            continue;
        }
        if (!th.exit.faulted && !th.reported) {
            serial::write("AIOS kernel: domain ");
            serial::write_dec(th.domain.id);
            serial::write(" exited with code ");
            serial::write_dec(th.exit.status);
            serial::write("\n");
        }
        th.reported = true;
    }
    return blocked;
}

DomainExit exit_of(std::uint32_t id) noexcept {
    for (const Thread& t : g_threads) {
        if (t.used && t.domain.id == id) {
            return t.exit;
        }
    }
    return DomainExit{.faulted = true, .status = 0};
}

void kill_current_domain(std::uint64_t vector) noexcept {
    serial::write("AIOS kernel: domain ");
    serial::write_dec(current().domain.id);
    serial::write(" killed by ");
    serial::write(arch::exception_mnemonic(vector));
    serial::write("\n");
    finish_current(DomainExit{.faulted = true, .status = vector});
}

}  // namespace aios::kernel

extern "C" std::uint64_t aios_syscall_dispatch(std::uint64_t nr, std::uint64_t a0, std::uint64_t a1, std::uint64_t a2,
                                               std::uint64_t /*a3*/, std::uint64_t /*a4*/) noexcept {
    using aios::kernel::sys::Number;
    using aios::kernel::sys::SysError;
    switch (static_cast<Number>(nr)) {
        case Number::Exit: aios::kernel::finish_current(aios::kernel::DomainExit{.faulted = false, .status = a0});
        case Number::DebugWrite: return static_cast<std::uint64_t>(aios::kernel::debug_write(a0, a1, a2));
        case Number::Send:
        case Number::Recv:
        case Number::Call:
        case Number::Reply:
            return static_cast<std::uint64_t>(aios::kernel::ipc_call(static_cast<Number>(nr), a0, a1, a2));
    }
    return static_cast<std::uint64_t>(SysError::UnknownCall);
}
