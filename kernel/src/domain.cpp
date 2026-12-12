#include "aios/kernel/domain.hpp"

#include <cstddef>
#include <cstdint>

#include "aios/kernel/arch/x86_64/gdt.hpp"
#include "aios/kernel/arch/x86_64/idt.hpp"
#include "aios/kernel/arch/x86_64/lapic.hpp"
#include "aios/kernel/arch/x86_64/smp.hpp"
#include "aios/kernel/arch/x86_64/usermode.hpp"
#include "aios/kernel/cap/kernel_caps.hpp"
#include "aios/kernel/ipc/ipc.hpp"
#include "aios/kernel/sched/cpu_sched.hpp"
#include "aios/kernel/serial.hpp"
#include "aios/kernel/smp/per_cpu.hpp"
#include "aios/kernel/syscall.hpp"

namespace aios::kernel {
namespace {

constexpr std::uint64_t kUserCode = 0x400000;
constexpr std::uint64_t kMaxCodePages = 8;  // matches kernel/user/link.ld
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
    bool torn_down = false;  // address space and capabilities released
};

constexpr std::size_t kMaxSchedContexts = 16;

struct SchedContext {
    std::uint8_t priority = 0;
    sched::Budget budget;
    bool used = false;
};

/// What each processor is doing: the thread it runs and the context its scheduler loop waits in.
struct CpuState {
    arch::KernelContext scheduler;
    ipc::ThreadId current = ipc::kNoThread;
    bool preempting = false;  // set by the timer, acted on as the interrupt returns
};

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
sched::CpuSchedulers<kMaxThreads, arch::kMaxCpus> g_sched;
smp::PerCpu<CpuState, arch::kMaxCpus> g_cpus;

/// Routes the IPC engine's wake-ups and blocks into the scheduler.
struct SchedulerReadyQueue {
    void push(ipc::ThreadId t) noexcept { g_sched.make_ready(t); }
    void remove(ipc::ThreadId t) noexcept { g_sched.block(t); }
    [[nodiscard]] bool empty() const noexcept { return true; }
    ipc::ThreadId pop() noexcept { return ipc::kNoThread; }  // the kernel picks through g_sched
};

Thread g_threads[kMaxThreads];
alignas(16) std::uint8_t g_stacks[kMaxThreads][kKernelStack];
ipc::Ipc<kMaxThreads, kMaxEndpoints, SchedulerReadyQueue> g_ipc;
SchedContext g_sched_contexts[kMaxSchedContexts];
std::uint64_t g_deadline = UINT64_MAX;  // run_until_idle's deadline, also enforced from the timer
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

/// The calling processor's state. TODO(roadmap M6.16f): reach it without CPUID once domains run
/// on application processors and this is on every kernel entry.
CpuState& this_cpu() noexcept {
    return g_cpus.at(arch::smp::current_cpu());
}

/// The calling processor's index for the run queues (0 before processors are numbered).
sched::CpuId this_cpu_index() noexcept {
    const std::uint32_t cpu = arch::smp::current_cpu();
    return cpu == smp::kNotStarted ? 0 : cpu;
}

/// Timer tick: charge the running ring-3 thread and decide whether it must give up the CPU.
void on_tick(arch::InterruptFrame& frame) noexcept {
    CpuState& cpu = this_cpu();
    if (cpu.current == ipc::kNoThread || (frame.cs & 3U) != 3U) {
        return;  // idle or in the kernel: kernel paths never get preempted
    }
    const std::uint64_t now = arch::lapic::ticks();
    g_sched.charge(cpu.current, 1, now);
    if (now >= g_deadline || g_sched.should_preempt(this_cpu_index(), cpu.current, now)) {
        cpu.preempting = true;
    }
}

Thread& current() noexcept {
    return g_threads[this_cpu().current];
}

std::uint64_t stack_top(ipc::ThreadId t) noexcept {
    return reinterpret_cast<std::uint64_t>(&g_stacks[t][kKernelStack]);
}

/// Gives the CPU back to the scheduler. Returns when this thread is picked again.
void yield_to_scheduler() noexcept {
    arch::switch_context(current().context, this_cpu().scheduler);
}

/// Ends the current thread for good: it is never switched back to.
[[noreturn]] void finish_current(DomainExit how) noexcept {
    current().exit = how;
    g_ipc.exit(this_cpu().current);
    arch::KernelContext discarded;
    arch::switch_context(discarded, this_cpu().scheduler);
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

/// A Frame or DeviceFrame capability with at least Read.
std::expected<cap::CapView, sys::SysError> frame_capability(std::uint64_t handle) noexcept {
    if (handle > UINT32_MAX) {
        deny("invalid capability");
        return std::unexpected(sys::SysError::InvalidCapability);
    }
    auto found = cap::tables().lookup(current().domain.space, static_cast<cap::CapHandle>(handle), cap::KRights::Read);
    if (!found) {
        const bool rights = found.error() == cap::CapError::InsufficientRights;
        deny(rights ? "missing Read right" : "invalid capability");
        return std::unexpected(rights ? sys::SysError::InsufficientRights : sys::SysError::InvalidCapability);
    }
    if (found->object.type != cap::KObjectType::Frame && found->object.type != cap::KObjectType::DeviceFrame) {
        deny("wrong object type");
        return std::unexpected(sys::SysError::InvalidCapability);
    }
    return *found;
}

sys::SysError map_frame(std::uint64_t handle, std::uint64_t virt) noexcept {
    auto frame = frame_capability(handle);
    if (!frame) {
        return frame.error();
    }
    if (virt % mm::kPageSize != 0 || virt == 0 || virt >= mm::kUserTop) {
        deny("bad user pointer");
        return sys::SysError::BadUserPointer;
    }
    auto flags = mm::PageFlags::NoExecute;
    if (cap::includes(frame->rights, cap::KRights::Write)) {
        flags = flags | mm::PageFlags::Writable;
    }
    if (frame->object.type == cap::KObjectType::DeviceFrame) {
        flags = flags | mm::PageFlags::CacheDisable;
    }
    auto mapped = mm::map_user_frame(current().domain.memory, virt, mm::PhysAddr{frame->object.id}, flags);
    if (!mapped) {
        deny("could not map the frame");
        return mapped.error() == mm::MmError::AlreadyMapped ? sys::SysError::AlreadyMapped : sys::SysError::OutOfMemory;
    }
    return sys::SysError::Ok;
}

sys::SysError frame_address(std::uint64_t handle, std::uint64_t out) noexcept {
    auto frame = frame_capability(handle);
    if (!frame) {
        return frame.error();
    }
    if (frame->object.type != cap::KObjectType::Frame) {
        deny("wrong object type");  // device registers are not DMA targets
        return sys::SysError::InvalidCapability;
    }
    const std::uint64_t phys = frame->object.id;
    if (!mm::copy_to_user(current().domain.memory, out, &phys, sizeof phys)) {
        deny("bad user pointer");
        return sys::SysError::BadUserPointer;
    }
    return sys::SysError::Ok;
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
    char buf[sys::kMaxDebugWrite] = {};
    if (!mm::copy_from_user(current().domain.memory, ptr, buf, len)) {
        deny("bad user pointer");
        return sys::SysError::BadUserPointer;
    }
    serial::write(buf, len);
    return sys::SysError::Ok;
}

std::expected<ipc::Message, sys::SysError> message_from_user(std::uint64_t ptr) noexcept {
    ipc::Message m;
    if (!mm::copy_from_user(current().domain.memory, ptr, &m, sizeof m)) {
        deny("bad user pointer");
        return std::unexpected(sys::SysError::BadUserPointer);
    }
    if (m.length > ipc::Message::kMaxPayload) {
        deny("message too large");
        return std::unexpected(sys::SysError::TooLarge);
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
    if (const auto r = g_ipc.result(this_cpu().current); r != ipc::IpcError::None) {
        return to_sys(r);
    }
    if (out != 0 &&
        !mm::copy_to_user(current().domain.memory, out, &g_ipc.inbox(this_cpu().current), sizeof(ipc::Message))) {
        deny("bad user pointer");
        return sys::SysError::BadUserPointer;
    }
    return sys::SysError::Ok;
}

sys::SysError ipc_call(sys::Number nr, std::uint64_t a0, std::uint64_t a1, std::uint64_t a2) noexcept {
    using sys::Number;
    if (nr == Number::Reply) {
        auto m = message_from_user(a0);
        return m ? to_sys(g_ipc.reply(this_cpu().current, *m).error_or(ipc::IpcError::None)) : m.error();
    }
    const bool receive = nr == Number::Recv;
    auto ep = capability(a0, cap::KObjectType::Endpoint, receive ? cap::KRights::Receive : cap::KRights::Send,
                         receive ? "missing Receive right" : "missing Send right");
    if (!ep) {
        return ep.error();
    }
    const auto id = static_cast<ipc::EndpointId>(ep->object.id);
    // Recv and Call deliver into a user buffer: check it before anything is taken off the endpoint,
    // so a bad pointer never consumes a message or a reply.
    const std::uint64_t out = receive ? a1 : a2;
    if (nr != Number::Send &&
        (out == 0 || !mm::check_user_range(current().domain.memory, out, sizeof(ipc::Message), true))) {
        deny("bad user pointer");
        return sys::SysError::BadUserPointer;
    }
    if (receive) {
        return finish_ipc(g_ipc.recv(this_cpu().current, id), a1);
    }
    auto m = message_from_user(a1);
    if (!m) {
        return m.error();
    }
    if (nr == Number::Send) {
        return finish_ipc(g_ipc.send(this_cpu().current, id, *m), 0);
    }
    return finish_ipc(g_ipc.call(this_cpu().current, id, *m), a2);
}

}  // namespace

std::expected<Domain, mm::MmError> create_domain(std::uint32_t id, cap::SpaceId space, const void* code,
                                                 std::uint64_t code_size) noexcept {
    if (code_size == 0 || code_size > kMaxCodePages * mm::kPageSize) {
        return std::unexpected(mm::MmError::OutOfRange);  // before anything is allocated
    }
    // TODO(roadmap M6.13): free the address space when a later step fails, once spaces can be torn down.
    auto memory = mm::new_user_space();
    if (!memory) {
        return std::unexpected(memory.error());
    }
    const auto* bytes = static_cast<const std::uint8_t*>(code);
    for (std::uint64_t off = 0; off < code_size; off += mm::kPageSize) {
        const std::uint64_t chunk = code_size - off < mm::kPageSize ? code_size - off : mm::kPageSize;
        if (auto r = mm::map_user_page(*memory, kUserCode + off, mm::PageFlags::None, bytes + off, chunk); !r) {
            return std::unexpected(r.error());
        }
    }
    if (auto r =
            mm::map_user_page(*memory, kUserStackPage, mm::PageFlags::Writable | mm::PageFlags::NoExecute, nullptr, 0);
        !r) {
        return std::unexpected(r.error());
    }
    return Domain{
        .id = id, .space = space, .memory = *memory, .entry = kUserCode, .stack_top = kUserStackPage + mm::kPageSize};
}

std::expected<cap::CapHandle, mm::MmError> create_dma_frame() noexcept {
    auto frame = mm::frames().allocate();
    if (!frame) {
        return std::unexpected(frame.error());
    }
    auto* bytes = static_cast<std::uint8_t*>(mm::phys_to_virt(*frame));
    for (std::uint64_t i = 0; i < mm::kPageSize; ++i) {
        bytes[i] = 0;
    }
    auto handle =
        cap::tables().create(cap::kBootRootSpace, cap::KObject{.type = cap::KObjectType::Frame, .id = frame->value},
                             cap::KRights::Read | cap::KRights::Write | cap::KRights::Delegate);
    if (!handle) {
        (void)mm::frames().free(*frame);
        return std::unexpected(mm::MmError::OutOfMemory);
    }
    return *handle;
}

std::expected<cap::CapHandle, cap::CapError> create_device_frame(mm::PhysAddr phys) noexcept {
    return cap::tables().create(
        cap::kBootRootSpace,
        cap::KObject{.type = cap::KObjectType::DeviceFrame, .id = phys.value & ~(mm::kPageSize - 1)},
        cap::KRights::Read | cap::KRights::Write | cap::KRights::Delegate);
}

std::expected<cap::CapHandle, cap::CapError> create_sched_context(std::uint8_t priority, std::uint64_t budget,
                                                                  std::uint64_t period) noexcept {
    std::size_t i = 0;
    while (i < kMaxSchedContexts && g_sched_contexts[i].used) {
        ++i;
    }
    if (i == kMaxSchedContexts || period == 0) {
        return std::unexpected(cap::CapError::OutOfSlots);
    }
    auto handle =
        cap::tables().create(cap::kBootRootSpace, cap::KObject{.type = cap::KObjectType::SchedContext, .id = i},
                             cap::KRights::Read | cap::KRights::Delegate);
    if (handle) {  // only a context that a capability names takes up a slot
        g_sched_contexts[i] =
            SchedContext{.priority = priority, .budget = {.budget = budget, .period = period}, .used = true};
    }
    return handle;
}

bool spawn(const Domain& domain, std::uint64_t arg0, std::uint64_t arg1, cap::CapHandle sched_context) noexcept {
    auto sc = cap::tables().lookup(cap::kBootRootSpace, sched_context, cap::KRights::Read);
    if (!sc || sc->object.type != cap::KObjectType::SchedContext || sc->object.id >= kMaxSchedContexts) {
        return false;
    }
    ipc::ThreadId t = 0;
    while (t < kMaxThreads && g_threads[t].used) {
        ++t;
    }
    if (t == kMaxThreads) {
        return false;
    }
    const SchedContext& params = g_sched_contexts[sc->object.id];
    // TODO(roadmap M6.16f): let the creator choose the CPU; every domain runs on the boot CPU for now.
    if (!g_sched.configure(t, 0, params.priority, params.budget, arch::lapic::ticks()) || !g_ipc.start(t)) {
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

std::uint32_t run_until_idle(std::uint64_t deadline) noexcept {
    arch::lapic::set_tick_hook(on_tick);
    g_deadline = deadline;
    while (arch::lapic::ticks() < deadline) {
        const ipc::ThreadId t = g_sched.pick(this_cpu_index(), arch::lapic::ticks());
        if (t == ipc::kNoThread) {
            bool waiting_for_budget = false;
            for (ipc::ThreadId i = 0; i < kMaxThreads; ++i) {
                waiting_for_budget = waiting_for_budget || g_ipc.state(i) == ipc::ThreadState::Ready;
            }
            if (!waiting_for_budget) {
                break;
            }
            asm volatile("sti; hlt; cli" ::: "memory");  // idle until a period starts again
            continue;
        }
        this_cpu().current = t;
        mm::activate(current().domain.memory);
        arch::set_syscall_stack(stack_top(t));
        arch::set_ring0_stack(stack_top(t));
        arch::switch_context(this_cpu().scheduler, current().context);
        arch::disable_interrupts();
    }
    this_cpu().current = ipc::kNoThread;
    g_deadline = UINT64_MAX;
    mm::activate_kernel();
    // At the deadline every live thread stops, blocked ones too; otherwise only runnable ones are
    // left (waiting for budget), and blocked threads are a deadlock that the caller is told about.
    const bool deadline_passed = arch::lapic::ticks() >= deadline;
    for (ipc::ThreadId t = 0; t < kMaxThreads; ++t) {
        const ipc::ThreadState state = g_ipc.state(t);
        const bool live = state != ipc::ThreadState::Dead && state != ipc::ThreadState::Inactive;
        if (g_threads[t].used && (state == ipc::ThreadState::Ready || (deadline_passed && live))) {
            serial::write("AIOS kernel: domain ");
            serial::write_dec(g_threads[t].domain.id);
            serial::write(" stopped at its deadline\n");
            g_threads[t].exit = DomainExit{.faulted = true, .status = 0};
            g_threads[t].reported = true;
            g_ipc.exit(t);
        }
    }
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
        if (!th.torn_down) {
            // Nothing runs on this space any more (the kernel's tables are loaded): give back its
            // frames, and drop its capabilities and everything it delegated.
            mm::destroy_user_space(th.domain.memory);
            (void)cap::tables().clear_space(th.domain.space);
            th.torn_down = true;
        }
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

arch::InterruptFrame* frame_to_resume(arch::InterruptFrame* frame) noexcept {
    const CpuState& cpu = this_cpu();
    if (!cpu.preempting) {
        return frame;
    }
    // Move the frame from the IST stack to the thread's own kernel stack, which is empty while the
    // thread is in ring 3, so the thread can be switched away from and resumed later.
    auto* copy = reinterpret_cast<arch::InterruptFrame*>(stack_top(cpu.current) - sizeof(arch::InterruptFrame));
    *copy = *frame;
    return copy;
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

/// Runs on the stack of the frame about to be resumed. A preempted thread yields here and later
/// returns through this function to its saved frame.
extern "C" void aios_interrupt_exit() noexcept {
    auto& cpu = aios::kernel::this_cpu();
    if (cpu.preempting) {
        cpu.preempting = false;
        aios::kernel::yield_to_scheduler();
    }
}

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
        case Number::MapFrame: return static_cast<std::uint64_t>(aios::kernel::map_frame(a0, a1));
        case Number::FrameAddress: return static_cast<std::uint64_t>(aios::kernel::frame_address(a0, a1));
    }
    return static_cast<std::uint64_t>(SysError::UnknownCall);
}
