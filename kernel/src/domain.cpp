#include "aios/kernel/domain.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "aios/kernel/arch/x86_64/cpu_block.hpp"
#include "aios/kernel/arch/x86_64/gdt.hpp"
#include "aios/kernel/arch/x86_64/idt.hpp"
#include "aios/kernel/arch/x86_64/io.hpp"
#include "aios/kernel/arch/x86_64/lapic.hpp"
#include "aios/kernel/arch/x86_64/smp.hpp"
#include "aios/kernel/arch/x86_64/usermode.hpp"
#include "aios/kernel/cap/kernel_caps.hpp"
#include "aios/kernel/io_port.hpp"
#include "aios/kernel/ipc/ipc.hpp"
#include "aios/kernel/sched/cpu_sched.hpp"
#include "aios/kernel/serial.hpp"
#include "aios/kernel/smp/per_cpu.hpp"
#include "aios/kernel/sync/irq_lock.hpp"
#include "aios/kernel/sync/ticket_lock.hpp"
#include "aios/kernel/syscall.hpp"
#include "aios/kernel/time/timeouts.hpp"

namespace aios::kernel {
namespace {

constexpr std::uint64_t kUserCode = 0x400000;
constexpr std::uint64_t kMaxCodePages = 16;  // matches kernel/user/link.ld
constexpr std::uint64_t kUserStackTop = 0x7ffffffff000;
// Four stack pages below kUserStackTop; the page under them stays unmapped as a guard, so an
// overflow faults instead of reaching anything else.
constexpr std::uint64_t kUserStackPages = 4;
constexpr std::uint64_t kUserStackBottom = kUserStackTop - kUserStackPages * 4096;
constexpr std::size_t kMaxThreads = 16;  // a slot is reused once its domain is torn down
constexpr std::size_t kMaxEndpoints = 32;
constexpr std::size_t kKernelStack = 16 * 1024;

struct Thread {
    Domain domain;
    arch::KernelContext context;
    std::uint64_t arg0 = 0;
    std::uint64_t arg1 = 0;
    DomainExit exit;
    bool used = false;
    bool reported = false;
    bool torn_down = false;          // address space and capabilities released
    std::uint32_t cpu = 0xFFFFFFFF;  // the CPU it last ran on
    std::uint64_t generation = 0;    // spawn order: the latest record of a domain id wins
    bool superseded = false;         // a later spawn of the same domain id replaced this record
};

constexpr std::size_t kMaxSchedContexts = 32;

struct SchedContext {
    std::uint8_t priority = 0;
    sched::Budget budget;
    std::uint32_t cpu = 0;
    bool used = false;
};

/// What each processor is doing: the thread it runs and the context its scheduler loop waits in.
struct CpuState {
    arch::KernelContext scheduler;
    std::atomic<ipc::ThreadId> current{ipc::kNoThread};  // read by other CPUs (other_cpu_busy)
    bool preempting = false;                             // set by the timer, acted on as the interrupt returns
    bool outside_kernel_lock = false;                    // an IPC system call on this CPU dropped the big kernel lock
};

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
sched::CpuSchedulers<kMaxThreads, arch::kMaxCpus> g_sched;
smp::PerCpu<CpuState, arch::kMaxCpus> g_cpus;

sched::CpuId this_cpu_index() noexcept;

/// Routes the IPC engine's wake-ups and blocks into the scheduler.
struct SchedulerReadyQueue {
    void push(ipc::ThreadId t) noexcept {
        // A thread homed on another CPU: that CPU may be idle, so tell it now instead of at its next tick.
        if (const sched::CpuId cpu = g_sched.make_ready(t); cpu != sched::kNoCpu && cpu != this_cpu_index()) {
            (void)arch::smp::wake(cpu);
        }
    }
    void remove(ipc::ThreadId t) noexcept { g_sched.block(t); }
    [[nodiscard]] bool empty() const noexcept { return true; }
    ipc::ThreadId pop() noexcept { return ipc::kNoThread; }  // the kernel picks through g_sched
};

Thread g_threads[kMaxThreads];
std::uint64_t g_spawns = 0;
alignas(16) std::uint8_t g_stacks[kMaxThreads][kKernelStack];
ipc::Ipc<kMaxThreads, kMaxEndpoints, SchedulerReadyQueue> g_ipc;
SchedContext g_sched_contexts[kMaxSchedContexts];
std::atomic<std::uint64_t> g_deadline{UINT64_MAX};  // run_until_idle's deadline, also enforced from the timer
/// Device interrupt vectors kDeviceVectorBase.. and the endpoint each one notifies.
constexpr std::uint8_t kDeviceVectorBase = 0x40;
constexpr std::size_t kDeviceVectors = 16;
struct InterruptBinding {
    ipc::EndpointId endpoint = 0;
    std::uint64_t bits = 0;
    bool used = false;
};
InterruptBinding g_interrupts[kDeviceVectors];

/// Each thread's one Timeout (roadmap M14.9a), expired by the boot CPU's tick.
time::Timeouts<kMaxThreads> g_timeouts;
std::atomic<std::uint64_t> g_interrupt_counts[kDeviceVectors] = {};  // deliveries per bound vector
std::atomic<bool> g_running{false};  // run_until_idle is running: application processors may pick
sync::TicketLock g_kernel_lock;
/// Per-CPU hand-off locks (roadmap M6.16j2c3b). A CPU's scheduler runs holding its own; a thread
/// takes it to give the CPU back (block, preemption, exit) and the thread switched to drops it on its
/// way back to ring 3. So a CPU starts or stops running a thread only under its hand-off lock, never
/// under the big kernel lock. Lock order: big kernel lock, then hand-off locks in CPU order.
sync::TicketLock g_handoff[arch::kMaxCpus];
std::atomic<std::uint64_t> g_ipc_ops_beside_lock{0};     // see ipc_ops_beside_kernel_lock
std::atomic<std::uint64_t> g_ipc_copies_beside_lock{0};  // see ipc_copies_beside_kernel_lock
// The hold probe (see hold_kernel_lock_once): the boot CPU holds the big kernel lock while other
// CPUs' schedulers count the threads that gave their CPU back meanwhile.
std::atomic<bool> g_hold_requested{false};
std::atomic<bool> g_holding{false};
std::atomic<std::uint64_t> g_handoffs_while_held{0};
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

/// The calling processor's index, from its per-CPU block (installed before any domain runs).
sched::CpuId this_cpu_index() noexcept {
    return arch::cpu_block_index();
}

/// The calling processor's state.
CpuState& this_cpu() noexcept {
    return g_cpus.at(this_cpu_index());
}

/// Timer tick: charge the running ring-3 thread and decide whether it must give up the CPU.
/// The hold probe: called from the boot CPU's timer tick. Takes the big kernel lock and holds it until
/// other CPUs' schedulers have taken back the CPU kHandoffs times, or about 10^8 TSC cycles pass. A
/// hand-off (blocking IPC, or preemption by a tick) that needed the big kernel lock could not happen
/// meanwhile.
void hold_kernel_lock_probe() noexcept {
    constexpr std::uint64_t kHandoffs = 64;
    constexpr std::uint64_t kCycles = 100'000'000;
    const sync::LockGuard hold{g_kernel_lock};  // timer ticks run without it (interrupt_takes_kernel_lock)
    g_holding.store(true, std::memory_order_release);
    const std::uint64_t start = __builtin_ia32_rdtsc();
    while (g_handoffs_while_held.load(std::memory_order_acquire) < kHandoffs &&
           __builtin_ia32_rdtsc() - start < kCycles) {
        __builtin_ia32_pause();
    }
    g_holding.store(false, std::memory_order_release);
}

bool other_cpu_busy() noexcept;

void on_tick(arch::InterruptFrame& frame) noexcept {
    if (this_cpu_index() == 0) {
        g_timeouts.expire(arch::lapic::ticks(),
                          [](std::uint32_t endpoint, std::uint64_t bits) { g_ipc.notify(endpoint, bits); });
    }
    if (this_cpu_index() == 0 && other_cpu_busy() && g_hold_requested.exchange(false, std::memory_order_acq_rel)) {
        hold_kernel_lock_probe();
    }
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

/// Holds the kernel lock with interrupts off for a scope, restoring the interrupt flag after.
class KernelLockGuard {
public:
    KernelLockGuard() noexcept : interrupts_were_on_(sync::InterruptFlag::save_and_disable()) { g_kernel_lock.lock(); }
    ~KernelLockGuard() {
        g_kernel_lock.unlock();
        sync::InterruptFlag::restore(interrupts_were_on_);
    }
    KernelLockGuard(const KernelLockGuard&) = delete;
    KernelLockGuard& operator=(const KernelLockGuard&) = delete;
    KernelLockGuard(KernelLockGuard&&) = delete;
    KernelLockGuard& operator=(KernelLockGuard&&) = delete;

private:
    bool interrupts_were_on_;
};

/// This CPU's hand-off lock.
sync::TicketLock& handoff() noexcept {
    return g_handoff[this_cpu_index()];
}

/// Waits for an interrupt without the kernel lock, so other CPUs can enter the kernel meanwhile.
void idle_unlocked() noexcept {
    g_kernel_lock.unlock();
    asm volatile("sti; hlt; cli" ::: "memory");
    g_kernel_lock.lock();
}

/// Runs thread `t` on this CPU until it gives the CPU back. Called with this CPU's hand-off lock held;
/// the thread drops it on its way to ring 3 and takes it again to give the CPU back, so it is held
/// on return.
void run_thread(ipc::ThreadId t) noexcept {
    CpuState& cpu = this_cpu();
    cpu.current = t;
    g_threads[t].cpu = this_cpu_index();
    mm::activate(g_threads[t].domain.memory);
    arch::set_syscall_stack(stack_top(t));
    arch::set_ring0_stack(stack_top(t));
    arch::switch_context(cpu.scheduler, g_threads[t].context);
    arch::disable_interrupts();
    if (g_holding.load(std::memory_order_acquire)) {
        g_handoffs_while_held.fetch_add(1, std::memory_order_release);  // the thread gave the CPU back
    }
    cpu.current = ipc::kNoThread;
    mm::activate_kernel();  // the boot CPU may tear the space down once it holds this CPU's hand-off lock
}

/// An application processor's scheduler, called each time it wakes from its idle wait: runs the
/// threads homed on it while run_until_idle is running and its deadline has not passed.
void run_application_processor() noexcept {
    handoff().lock();
    while (g_running && arch::lapic::ticks() < g_deadline) {
        const ipc::ThreadId t = g_sched.pick(this_cpu_index(), arch::lapic::ticks());
        if (t == ipc::kNoThread) {
            break;
        }
        run_thread(t);
    }
    handoff().unlock();
}

/// True while another CPU is running one of the domains' threads.
bool other_cpu_busy() noexcept {
    const sched::CpuId self = this_cpu_index();
    for (sched::CpuId c = 0; c < arch::kMaxCpus; ++c) {
        if (c != self && g_cpus.at(c).current != ipc::kNoThread) {
            return true;
        }
    }
    return false;
}

/// Holds every other CPU's hand-off lock for a scope (in CPU order, after the big kernel lock), so
/// no other CPU starts or stops running a thread meanwhile.
class OtherCpusHeld {
public:
    OtherCpusHeld() noexcept {
        for (sched::CpuId c = 0; c < arch::kMaxCpus; ++c) {
            if (c != self_) {
                g_handoff[c].lock();
            }
        }
    }
    ~OtherCpusHeld() {
        for (sched::CpuId c = 0; c < arch::kMaxCpus; ++c) {
            if (c != self_) {
                g_handoff[c].unlock();
            }
        }
    }
    OtherCpusHeld(const OtherCpusHeld&) = delete;
    OtherCpusHeld& operator=(const OtherCpusHeld&) = delete;
    OtherCpusHeld(OtherCpusHeld&&) = delete;
    OtherCpusHeld& operator=(OtherCpusHeld&&) = delete;

private:
    sched::CpuId self_ = this_cpu_index();
};

/// Gives the CPU back to the scheduler. Returns when this thread is picked again.
void yield_to_scheduler() noexcept {
    arch::switch_context(current().context, this_cpu().scheduler);
}

/// Ends the current thread for good: it is never switched back to.
/// Called with the big kernel lock held (the Exit system call, or a fault from ring 3).
[[noreturn]] void finish_current(DomainExit how) noexcept {
    g_kernel_lock.unlock();
    handoff().lock();  // the scheduler switched back to holds it
    current().exit = how;
    g_timeouts.cancel(this_cpu().current);
    g_ipc.exit(this_cpu().current);
    arch::KernelContext discarded;
    arch::switch_context(discarded, this_cpu().scheduler);
    __builtin_unreachable();
}

/// First code a new thread runs, on its own kernel stack: drop to ring 3.
extern "C" [[noreturn]] void aios_thread_start() noexcept {
    Thread& t = current();
    handoff().unlock();  // taken by the scheduler that switched here; ring 3 runs without it
    arch::KernelContext unused;
    (void)arch::enter_user(unused, t.domain.entry, t.domain.stack_top, t.arg0, t.arg1);
    __builtin_unreachable();  // threads leave through finish_current
}

void deny(const char* why) noexcept {
    // Kernel output is written under the big kernel lock, so lines from different CPUs never mix.
    const bool take_lock = this_cpu().outside_kernel_lock;
    if (take_lock) {
        g_kernel_lock.lock();
    }
    serial::write("AIOS kernel: domain ");
    serial::write_dec(current().domain.id);
    serial::write(" syscall denied: ");
    serial::write(why);
    serial::write("\n");
    if (take_lock) {
        g_kernel_lock.unlock();
    }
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
    if (virt == kUserStackBottom - mm::kPageSize) {
        deny("reserved user stack guard page");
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

sys::SysError read_clock(std::uint64_t out) noexcept {
    const auto reading = system_clock().read(__builtin_ia32_rdtsc());
    if (!reading) {
        return sys::SysError::NoClock;
    }
    if (!mm::copy_to_user(current().domain.memory, out, &*reading, sizeof *reading)) {
        deny("bad user pointer");
        return sys::SysError::BadUserPointer;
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

/// Why a PortIn or PortOut was refused, for the audit line.
const char* port_denial(sys::SysError e, io::PortAccess access) noexcept {
    switch (e) {
        case sys::SysError::InsufficientRights:
            return access == io::PortAccess::In ? "missing Read right" : "missing Write right";
        case sys::SysError::InvalidCapability: return "wrong object type";
        case sys::SysError::TooLarge: return "value too large for a byte";
        default: return "bad user pointer";
    }
}

/// The capability behind `handle`, whatever its rights; io::read_port and io::port_for check them.
std::expected<cap::CapView, sys::SysError> any_capability(std::uint64_t handle) noexcept {
    auto found =
        handle > UINT32_MAX
            ? std::expected<cap::CapView, cap::CapError>(std::unexpected(cap::CapError::InvalidHandle))
            : cap::tables().lookup(current().domain.space, static_cast<cap::CapHandle>(handle), cap::KRights::None);
    if (!found) {
        deny("invalid capability");
        return std::unexpected(sys::SysError::InvalidCapability);
    }
    return *found;
}

/// PortIn (roadmap M14.1b2a): the output buffer is checked before the read, which may consume the
/// port's data.
sys::SysError port_in(std::uint64_t handle, std::uint64_t out) noexcept {
    auto port = any_capability(handle);
    if (!port) {
        return port.error();
    }
    struct Machine {
        mm::AddressSpace space;
        bool output_writable(std::uint64_t to) const noexcept {
            return mm::check_user_range(space, to, sizeof(std::uint64_t), true).has_value();
        }
        std::uint8_t inb(std::uint16_t at) noexcept { return arch::inb(at); }
        bool copy_out(std::uint64_t to, std::uint64_t value) noexcept {
            return mm::copy_to_user(space, to, &value, sizeof value).has_value();
        }
    } machine{current().domain.memory};
    const sys::SysError result = io::read_port(*port, out, machine);
    if (result != sys::SysError::Ok) {
        deny(port_denial(result, io::PortAccess::In));
    }
    return result;
}

/// Timeout (roadmap M14.9a, c): arms, replaces or (bits 0) cancels the caller's one timeout. The
/// kernel then notifies the endpoint for the caller, and the first thread waiting there takes the
/// bits, so it needs Send (the right to deliver to the endpoint) as well as Receive (the right to
/// wait there), and bits that a device interrupt notifies the endpoint with are refused: a timeout
/// never passes for that device's interrupt.
sys::SysError arm_timeout(std::uint64_t handle, std::uint64_t bits, std::uint64_t ms) noexcept {
    auto ep = capability(handle, cap::KObjectType::Endpoint, cap::KRights::Send | cap::KRights::Receive,
                         "missing Send and Receive rights");
    if (!ep) {
        return ep.error();
    }
    const ipc::ThreadId self = this_cpu().current;
    if (bits == 0) {
        g_timeouts.cancel(self);
        return sys::SysError::Ok;
    }
    const auto id = static_cast<ipc::EndpointId>(ep->object.id);
    for (const InterruptBinding& b : g_interrupts) {
        if (b.used && b.endpoint == id && (b.bits & bits) != 0) {
            deny("timeout bits taken by a device interrupt");
            return sys::SysError::BitsInUse;
        }
    }
    const std::uint64_t now = arch::lapic::ticks();
    const std::uint64_t wait = time::ticks_for_ms(ms, arch::lapic::kTickHz);
    const std::uint64_t deadline = wait > UINT64_MAX - now ? UINT64_MAX : now + wait;
    (void)g_timeouts.arm(self, static_cast<std::uint32_t>(id), bits, deadline);
    return sys::SysError::Ok;
}

/// PortOut (roadmap M14.1b2a).
sys::SysError port_out(std::uint64_t handle, std::uint64_t value) noexcept {
    auto port = any_capability(handle);
    if (!port) {
        return port.error();
    }
    const auto granted = io::port_for(*port, io::PortAccess::Out);
    const auto byte = io::port_byte(value);
    if (!granted || !byte) {
        const sys::SysError e = granted ? byte.error() : granted.error();
        deny(port_denial(e, io::PortAccess::Out));
        return e;
    }
    arch::outb(*granted, *byte);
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

/// True while another CPU holds or waits for the big kernel lock (this CPU does not hold it here).
bool other_cpu_in_kernel() noexcept {
    return g_kernel_lock.is_locked();
}

/// After an operation that may have blocked: run others until this thread is ready again, then
/// deliver its inbox to `out` (0 = no delivery).
sys::SysError finish_ipc(std::expected<ipc::Outcome, ipc::IpcError> outcome, std::uint64_t out) noexcept {
    if (!outcome) {
        return to_sys(outcome.error());
    }
    if (*outcome == ipc::Outcome::Blocked) {
        // Give the CPU to its scheduler under this CPU's hand-off lock, not the big kernel lock, and
        // drop the hand-off lock once picked again (possibly on another CPU: handoff() looks again).
        this_cpu().outside_kernel_lock = false;  // the flag is per CPU; other threads run here now
        handoff().lock();
        yield_to_scheduler();
        handoff().unlock();
        this_cpu().outside_kernel_lock = true;
    }
    if (const auto r = g_ipc.result(this_cpu().current); r != ipc::IpcError::None) {
        return to_sys(r);
    }
    const ipc::Message received = g_ipc.inbox(this_cpu().current);
    if (out != 0 && !mm::copy_to_user(current().domain.memory, out, &received, sizeof(ipc::Message))) {
        deny("bad user pointer");
        return sys::SysError::BadUserPointer;
    }
    return sys::SysError::Ok;
}

/// Marks this CPU as running an IPC system call without the big kernel lock (roadmap M6.16j2c2,
/// c3a, c3b): the dispatcher never takes it for IPC, and interrupts are off (SFMASK clears IF). The
/// IPC engine, the schedulers and the capability tables lock themselves with interrupts off; user
/// copies touch only the caller's own address space, which nothing else changes while its one thread
/// runs; deny() takes the lock for its line; blocking uses this CPU's hand-off lock.
class OutsideKernelLock {
public:
    OutsideKernelLock() noexcept { this_cpu().outside_kernel_lock = true; }
    ~OutsideKernelLock() { this_cpu().outside_kernel_lock = false; }
    OutsideKernelLock(const OutsideKernelLock&) = delete;
    OutsideKernelLock& operator=(const OutsideKernelLock&) = delete;
    OutsideKernelLock(OutsideKernelLock&&) = delete;
    OutsideKernelLock& operator=(OutsideKernelLock&&) = delete;
};

/// Runs one IPC engine operation, counting it when another CPU held the kernel lock throughout.
template <class Op>
auto engine_op(Op op) noexcept {
    const bool before = other_cpu_in_kernel();
    auto result = op();
    if (before && other_cpu_in_kernel()) {
        g_ipc_ops_beside_lock.fetch_add(1, std::memory_order_relaxed);
    }
    return result;
}

/// The message at user address `ptr`, counting the copy when another CPU held the kernel lock.
std::expected<ipc::Message, sys::SysError> ipc_message_from_user(std::uint64_t ptr) noexcept {
    const bool before = other_cpu_in_kernel();
    auto m = message_from_user(ptr);
    if (m && before && other_cpu_in_kernel()) {
        g_ipc_copies_beside_lock.fetch_add(1, std::memory_order_relaxed);
    }
    return m;
}

sys::SysError ipc_call(sys::Number nr, std::uint64_t a0, std::uint64_t a1, std::uint64_t a2) noexcept {
    using sys::Number;
    const OutsideKernelLock unlocked;
    if (nr == Number::Reply) {
        auto m = ipc_message_from_user(a0);
        return m ? to_sys(engine_op([&] { return g_ipc.reply(this_cpu().current, *m); }).error_or(ipc::IpcError::None))
                 : m.error();
    }
    const bool receive = nr == Number::Recv || nr == Number::Wait;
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
    if (nr == Number::Wait) {
        return finish_ipc(engine_op([&] { return g_ipc.wait(this_cpu().current, id); }), a1);
    }
    if (receive) {
        return finish_ipc(engine_op([&] { return g_ipc.recv(this_cpu().current, id); }), a1);
    }
    auto m = ipc_message_from_user(a1);
    if (!m) {
        return m.error();
    }
    if (nr == Number::Send) {
        return finish_ipc(engine_op([&] { return g_ipc.send(this_cpu().current, id, *m); }), 0);
    }
    return finish_ipc(engine_op([&] { return g_ipc.call(this_cpu().current, id, *m); }), a2);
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
    for (std::uint64_t page = kUserStackBottom; page < kUserStackTop; page += mm::kPageSize) {
        if (auto r = mm::map_user_page(*memory, page, mm::PageFlags::Writable | mm::PageFlags::NoExecute, nullptr, 0);
            !r) {
            return std::unexpected(r.error());
        }
    }
    return Domain{.id = id, .space = space, .memory = *memory, .entry = kUserCode, .stack_top = kUserStackTop};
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
                                                                  std::uint64_t period, std::uint32_t cpu) noexcept {
    if (cpu >= arch::kMaxCpus || (cpu != 0 && cpu >= arch::smp::cpus_online())) {
        return std::unexpected(cap::CapError::OutOfSlots);  // no such CPU to run on
    }
    const KernelLockGuard lock;
    // A slot is free once no capability names its context any more: threads keep only the
    // parameters spawn copied, so dropping the last capability gives the slot back.
    std::size_t i = 0;
    while (i < kMaxSchedContexts && g_sched_contexts[i].used &&
           cap::tables().names(cap::KObject{.type = cap::KObjectType::SchedContext, .id = i})) {
        ++i;
    }
    if (i == kMaxSchedContexts || period == 0) {
        return std::unexpected(cap::CapError::OutOfSlots);
    }
    auto handle =
        cap::tables().create(cap::kBootRootSpace, cap::KObject{.type = cap::KObjectType::SchedContext, .id = i},
                             cap::KRights::Read | cap::KRights::Delegate);
    if (handle) {  // only a context that a capability names takes up a slot
        g_sched_contexts[i] = SchedContext{
            .priority = priority, .budget = {.budget = budget, .period = period}, .cpu = cpu, .used = true};
    }
    return handle;
}

bool spawn(const Domain& domain, std::uint64_t arg0, std::uint64_t arg1, cap::CapHandle sched_context) noexcept {
    const KernelLockGuard lock;
    auto sc = cap::tables().lookup(cap::kBootRootSpace, sched_context, cap::KRights::Read);
    if (!sc || sc->object.type != cap::KObjectType::SchedContext || sc->object.id >= kMaxSchedContexts) {
        return false;
    }
    // The lowest free slot, else the lowest one whose domain is torn down (exited, reported, its
    // space and capabilities released): nothing refers to its thread or kernel stack any more.
    ipc::ThreadId t = 0;
    while (t < kMaxThreads && g_threads[t].used) {
        ++t;
    }
    if (t == kMaxThreads) {
        t = 0;
        while (t < kMaxThreads && !g_threads[t].torn_down) {
            ++t;
        }
    }
    if (t == kMaxThreads) {
        return false;
    }
    if (g_threads[t].used && !g_ipc.reclaim(t)) {
        return false;
    }
    const SchedContext& params = g_sched_contexts[sc->object.id];
    if (!g_sched.configure(t, params.cpu, params.priority, params.budget, arch::lapic::ticks()) || !g_ipc.start(t)) {
        g_threads[t].used = false;  // a reclaimed slot is free either way
        return false;
    }
    g_threads[t] = Thread{.domain = domain,
                          .context = {},
                          .arg0 = arg0,
                          .arg1 = arg1,
                          .exit = {},
                          .used = true,
                          .reported = false,
                          .torn_down = false,
                          .cpu = 0xFFFFFFFF,
                          .generation = ++g_spawns};
    for (ipc::ThreadId other = 0; other < kMaxThreads; ++other) {
        if (other != t && g_threads[other].used && g_threads[other].domain.id == domain.id) {
            g_threads[other].superseded = true;  // only the newest run of an id is ever reported
        }
    }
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
    const KernelLockGuard lock;
    handoff().lock();  // this CPU's scheduler; only this CPU ever takes it (other_cpus skips self)
    arch::lapic::set_tick_hook(on_tick);
    arch::smp::set_scheduler_hook(run_application_processor);
    g_deadline = deadline;
    g_running = true;
    while (arch::lapic::ticks() < deadline) {
        const ipc::ThreadId t = g_sched.pick(this_cpu_index(), arch::lapic::ticks());
        if (t == ipc::kNoThread) {
            // Wait while a thread is runnable (on its next period, or on another CPU) or a thread
            // waits on an endpoint a device interrupt notifies; otherwise nothing can happen. A
            // thread running on another CPU counts as progress even if the scan sees it blocked: its
            // IPC runs without the kernel lock (OutsideKernelLock), so it can block itself and wake
            // another thread between two reads of the scan. Holding every other CPU's hand-off lock,
            // no CPU starts or stops running a thread, so with every other CPU idle the scan is exact.
            bool can_progress = false;
            {
                const OtherCpusHeld held;
                can_progress = other_cpu_busy();
                for (ipc::ThreadId i = 0; i < kMaxThreads; ++i) {
                    can_progress = can_progress || g_ipc.state(i) == ipc::ThreadState::Ready;
                }
                for (const InterruptBinding& b : g_interrupts) {
                    can_progress = can_progress || (b.used && g_ipc.has_receivers(b.endpoint));
                }
                can_progress = can_progress || g_timeouts.any_armed();  // a timeout will notify
            }
            if (!can_progress) {
                break;
            }
            idle_unlocked();  // until a period starts again, or another CPU's thread finishes
            continue;
        }
        g_kernel_lock.unlock();  // threads run, block and are preempted without it
        run_thread(t);
        g_kernel_lock.lock();
    }
    // Application processors stop picking; a thread still in ring 3 there is preempted by its next
    // tick (the deadline has passed) or has run out of work. Wait until none runs any more.
    g_running = false;
    // Once every other CPU is idle under its hand-off lock, none starts a thread again (g_running is
    // false): keep them held while the threads are stopped, reported and torn down.
    std::optional<OtherCpusHeld> held;
    for (held.emplace(); other_cpu_busy(); held.emplace()) {
        held.reset();
        idle_unlocked();
    }
    g_deadline = UINT64_MAX;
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
            g_timeouts.cancel(t);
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
    held.reset();
    handoff().unlock();
    return blocked;
}

namespace {

/// The thread of the newest run of domain `id`, or nullptr once that run's slot was reused. Older
/// runs are superseded when `id` spawns again and never count, even while their slots stay used.
const Thread* latest(std::uint32_t id) noexcept {
    const Thread* found = nullptr;
    for (const Thread& t : g_threads) {
        if (t.used && !t.superseded && t.domain.id == id && (found == nullptr || t.generation > found->generation)) {
            found = &t;
        }
    }
    return found;
}

}  // namespace

DomainExit exit_of(std::uint32_t id) noexcept {
    const Thread* t = latest(id);
    return t != nullptr ? t->exit : DomainExit{.faulted = true, .status = 0};
}

namespace {

/// Runs with the kernel lock held (device interrupts take it).
void on_device_interrupt(arch::InterruptFrame& frame) noexcept {
    arch::lapic::eoi();
    const std::size_t i = frame.vector - kDeviceVectorBase;
    if (i < kDeviceVectors && g_interrupts[i].used) {
        g_interrupt_counts[i].fetch_add(1, std::memory_order_relaxed);
        g_ipc.notify(g_interrupts[i].endpoint, g_interrupts[i].bits);
    }
}

}  // namespace

std::optional<std::uint8_t> bind_device_interrupt(std::uint32_t endpoint, std::uint64_t bits) noexcept {
    if (endpoint >= kMaxEndpoints || bits == 0) {
        return std::nullopt;
    }
    const KernelLockGuard lock;
    for (std::size_t i = 0; i < kDeviceVectors; ++i) {
        if (!g_interrupts[i].used) {
            g_interrupts[i] = InterruptBinding{.endpoint = endpoint, .bits = bits, .used = true};
            const auto vector = static_cast<std::uint8_t>(kDeviceVectorBase + i);
            arch::set_interrupt_handler(vector, on_device_interrupt);
            return vector;
        }
    }
    return std::nullopt;
}

std::uint64_t device_interrupt_count(std::uint8_t vector) noexcept {
    const std::size_t i = std::size_t{vector} - kDeviceVectorBase;
    return vector >= kDeviceVectorBase && i < kDeviceVectors ? g_interrupt_counts[i].load(std::memory_order_relaxed)
                                                             : 0;
}

std::uint64_t ipc_ops_beside_kernel_lock() noexcept {
    return g_ipc_ops_beside_lock.load(std::memory_order_relaxed);
}

std::uint64_t ipc_copies_beside_kernel_lock() noexcept {
    return g_ipc_copies_beside_lock.load(std::memory_order_relaxed);
}

void hold_kernel_lock_once() noexcept {
    g_handoffs_while_held.store(0, std::memory_order_relaxed);
    g_hold_requested.store(true, std::memory_order_release);
}

std::uint64_t handoffs_while_kernel_lock_held() noexcept {
    return g_handoffs_while_held.load(std::memory_order_acquire);
}

std::uint32_t cpu_of(std::uint32_t id) noexcept {
    const Thread* t = latest(id);
    return t != nullptr ? t->cpu : 0xFFFFFFFF;
}

bool interrupt_takes_kernel_lock(const arch::InterruptFrame& frame) noexcept {
    // Kernel code holding the lock runs with interrupts off, so a hardware interrupt in ring 0 only
    // arrives while this CPU waits without the lock. Exceptions in ring 0 are fatal and take nothing.
    // The timer (per-CPU tick counts, the scheduler's own lock) and the wake IPI (only an EOI) need
    // nothing the big lock guards, so they never wait for it (roadmap M6.16j2c3b).
    if (frame.vector == arch::lapic::kTimerVector || frame.vector == arch::lapic::kWakeVector) {
        return false;
    }
    return (frame.cs & 3U) == 3U || frame.vector >= 32;
}

void lock_kernel() noexcept {
    g_kernel_lock.lock();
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

time::MonotonicClock& system_clock() noexcept {
    static time::MonotonicClock clock;
    return clock;
}

}  // namespace aios::kernel

/// Runs on the stack of the frame about to be resumed. A preempted thread yields here and later
/// returns through this function to its saved frame.
extern "C" void aios_interrupt_exit(const aios::kernel::arch::InterruptFrame* frame) noexcept {
    auto& cpu = aios::kernel::this_cpu();
    if (cpu.preempting) {
        // Give the CPU away under the hand-off lock; if this interrupt took the big kernel lock, put
        // it down meanwhile and take it back once picked again.
        cpu.preempting = false;
        const bool big_lock = aios::kernel::interrupt_takes_kernel_lock(*frame);
        if (big_lock) {
            aios::kernel::g_kernel_lock.unlock();
        }
        aios::kernel::handoff().lock();
        aios::kernel::yield_to_scheduler();
        aios::kernel::handoff().unlock();
        if (big_lock) {
            aios::kernel::g_kernel_lock.lock();
        }
    }
    if (aios::kernel::interrupt_takes_kernel_lock(*frame)) {
        aios::kernel::g_kernel_lock.unlock();
    }
}

namespace {

std::uint64_t dispatch_syscall(std::uint64_t nr, std::uint64_t a0, std::uint64_t a1, std::uint64_t a2) noexcept {
    using aios::kernel::sys::Number;
    using aios::kernel::sys::SysError;
    switch (static_cast<Number>(nr)) {
        case Number::Exit: aios::kernel::finish_current(aios::kernel::DomainExit{.faulted = false, .status = a0});
        case Number::DebugWrite: return static_cast<std::uint64_t>(aios::kernel::debug_write(a0, a1, a2));
        case Number::Send:
        case Number::Recv:
        case Number::Call:
        case Number::Reply:
        case Number::Wait:
            return static_cast<std::uint64_t>(aios::kernel::ipc_call(static_cast<Number>(nr), a0, a1, a2));
        case Number::MapFrame: return static_cast<std::uint64_t>(aios::kernel::map_frame(a0, a1));
        case Number::FrameAddress: return static_cast<std::uint64_t>(aios::kernel::frame_address(a0, a1));
        case Number::Clock: return static_cast<std::uint64_t>(aios::kernel::read_clock(a0));
        case Number::PortIn: return static_cast<std::uint64_t>(aios::kernel::port_in(a0, a1));
        case Number::PortOut: return static_cast<std::uint64_t>(aios::kernel::port_out(a0, a1));
        case Number::Timeout: return static_cast<std::uint64_t>(aios::kernel::arm_timeout(a0, a1, a2));
    }
    return static_cast<std::uint64_t>(SysError::UnknownCall);
}

}  // namespace

/// System calls run with interrupts off (SFMASK clears IF). IPC calls never take the big kernel lock
/// (OutsideKernelLock, hand-off locks); every other call runs under it.
extern "C" std::uint64_t aios_syscall_dispatch(std::uint64_t nr, std::uint64_t a0, std::uint64_t a1, std::uint64_t a2,
                                               std::uint64_t /*a3*/, std::uint64_t /*a4*/) noexcept {
    using aios::kernel::sys::Number;
    switch (static_cast<Number>(nr)) {
        case Number::Send:
        case Number::Recv:
        case Number::Call:
        case Number::Reply:
        case Number::Wait:
            return static_cast<std::uint64_t>(aios::kernel::ipc_call(static_cast<Number>(nr), a0, a1, a2));
        default: break;
    }
    aios::kernel::lock_kernel();
    const std::uint64_t result = dispatch_syscall(nr, a0, a1, a2);
    aios::kernel::g_kernel_lock.unlock();
    return result;
}
