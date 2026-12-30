#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <span>

#include "aios/kernel/acpi/acpi.hpp"
#include "aios/kernel/acpi/power.hpp"
#include "aios/kernel/arch/x86_64/cpu.hpp"
#include "aios/kernel/arch/x86_64/gdt.hpp"
#include "aios/kernel/arch/x86_64/idt.hpp"
#include "aios/kernel/arch/x86_64/io.hpp"
#include "aios/kernel/arch/x86_64/ioapic.hpp"
#include "aios/kernel/arch/x86_64/lapic.hpp"
#include "aios/kernel/arch/x86_64/smp.hpp"
#include "aios/kernel/arch/x86_64/usermode.hpp"
#include "aios/kernel/boot/limine.hpp"
#include "aios/kernel/cap/kernel_caps.hpp"
#include "aios/kernel/cmdline.hpp"
#include "aios/kernel/domain.hpp"
#include "aios/kernel/mm/kernel_memory.hpp"
#include "aios/kernel/nvme/controller.hpp"
#include "aios/kernel/pci/msix.hpp"
#include "aios/kernel/pci/pci.hpp"
#include "aios/kernel/qemu.hpp"
#include "aios/kernel/rt.hpp"
#include "aios/kernel/serial.hpp"
#include "aios/kernel/time/rtc.hpp"
#include "aios/kernel/time/tsc.hpp"
#include "aios/kernel/virtio/pci_caps.hpp"

// Defined only in kernel images built with a test suite (kernel/CMakeLists.txt).
extern "C" [[gnu::weak]] bool aios_kernel_test_suite() noexcept;

extern "C" const std::byte aios_init_image_start[];
extern "C" const std::byte aios_init_image_end[];
extern "C" const std::byte aios_server_image_start[];
extern "C" const std::byte aios_server_image_end[];
extern "C" const std::byte aios_client_image_start[];
extern "C" const std::byte aios_client_image_end[];
extern "C" const std::byte aios_spinner_image_start[];
extern "C" const std::byte aios_spinner_image_end[];
extern "C" const std::byte aios_nvme_image_start[];
extern "C" const std::byte aios_nvme_image_end[];
extern "C" const std::byte aios_nvme_client_image_start[];
extern "C" const std::byte aios_nvme_client_image_end[];
extern "C" const std::byte aios_virtio_blk_image_start[];
extern "C" const std::byte aios_virtio_blk_image_end[];
extern "C" const std::byte aios_hello_image_start[];
extern "C" const std::byte aios_hello_image_end[];
extern "C" const std::byte aios_keyboard_image_start[];
extern "C" const std::byte aios_keyboard_image_end[];
extern "C" const std::byte aios_ports_image_start[];
extern "C" const std::byte aios_ports_image_end[];
extern "C" const std::byte aios_stack_image_start[];
extern "C" const std::byte aios_stack_image_end[];
extern "C" const std::byte aios_clock_image_start[];
extern "C" const std::byte aios_clock_image_end[];
extern "C" const std::byte aios_timeout_image_start[];
extern "C" const std::byte aios_timeout_image_end[];
extern "C" const std::byte aios_classify_image_start[];
extern "C" const std::byte aios_classify_image_end[];
extern "C" const std::byte aios_intent_image_start[];
extern "C" const std::byte aios_intent_image_end[];
extern "C" const std::byte aios_complete_image_start[];
extern "C" const std::byte aios_complete_image_end[];
extern "C" const std::byte aios_complete_client_image_start[];
extern "C" const std::byte aios_complete_client_image_end[];
extern "C" const std::byte aios_intent_client_image_start[];
extern "C" const std::byte aios_intent_client_image_end[];
extern "C" const std::byte aios_pingpong_image_start[];
extern "C" const std::byte aios_pingpong_image_end[];
extern "C" const std::byte aios_beside_lock_image_start[];
extern "C" const std::byte aios_beside_lock_image_end[];
extern "C" const std::byte aios_blkclient_image_start[];
extern "C" const std::byte aios_blkclient_image_end[];
extern "C" const std::byte aios_dma_image_start[];
extern "C" const std::byte aios_dma_image_end[];
extern "C" const std::byte aios_waiter_image_start[];
extern "C" const std::byte aios_waiter_image_end[];
extern "C" const std::byte aios_talker_image_start[];
extern "C" const std::byte aios_talker_image_end[];

namespace {

[[noreturn]] void halt() noexcept {
    aios::kernel::arch::halt_forever();
}

// Allocate a frame, write and read it back through the HHDM under the new page tables, free it.
bool frame_selftest() noexcept {
    namespace mm = aios::kernel::mm;
    const std::uint64_t before = mm::frames().free_frames();
    const auto frame = mm::frames().allocate();
    if (!frame) {
        return false;
    }
    auto* words = static_cast<volatile std::uint64_t*>(mm::phys_to_virt(*frame));
    for (std::uint64_t i = 0; i < mm::kPageSize / 8; ++i) {
        words[i] = i * 0x9E3779B97F4A7C15ULL;
    }
    for (std::uint64_t i = 0; i < mm::kPageSize / 8; ++i) {
        if (words[i] != i * 0x9E3779B97F4A7C15ULL) {
            return false;
        }
    }
    return mm::frames().free(*frame).has_value() && mm::frames().free_frames() == before;
}

// Creates domain 1 with a Write-only console capability, runs the init image and reports how it ended.
bool run_init_domain(const char* cmdline) noexcept {
    namespace cap = aios::kernel::cap;
    namespace serial = aios::kernel::serial;
    constexpr cap::SpaceId kInitSpace = 1;
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    auto& tables = cap::tables();
    auto root = tables.create(cap::kBootRootSpace, kConsole, cap::KRights::Write | cap::KRights::Delegate);
    auto console = root ? tables.delegate(cap::kBootRootSpace, *root, kInitSpace, cap::KRights::Write) : root;
    const auto size = static_cast<std::uint64_t>(aios_init_image_end - aios_init_image_start);
    auto domain = aios::kernel::create_domain(1, kInitSpace, aios_init_image_start, size);
    if (!console || !domain) {
        serial::write("AIOS kernel: could not create domain 1\n");
        return false;
    }
    const std::uint64_t mode = aios::kernel::cmdline::has_flag(cmdline, "selftest-user-fault") ? 1 : 0;
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    if (!sc || !aios::kernel::spawn(*domain, mode, *console, *sc) || aios::kernel::run_until_idle() != 0) {
        return false;
    }
    (void)tables.remove(cap::kBootRootSpace, *root);
    const auto exit = aios::kernel::exit_of(1);
    return exit.faulted || exit.status == 0;  // a fault was reported by the trap handler; the kernel carries on
}

std::uint64_t image_size(const std::byte* begin, const std::byte* end) noexcept {
    return static_cast<std::uint64_t>(end - begin);
}

// Domain 2 serves additions over endpoint 0 (Receive only); domain 3 is its client (Send only,
// plus the console). Both must exit 0.
bool run_ipc_domains() noexcept {
    namespace cap = aios::kernel::cap;
    namespace serial = aios::kernel::serial;
    constexpr cap::SpaceId kServerSpace = 2;
    constexpr cap::SpaceId kClientSpace = 3;
    constexpr cap::KObject kEndpoint{.type = cap::KObjectType::Endpoint, .id = 0};
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    auto& t = cap::tables();
    const std::uint64_t free_before = aios::kernel::mm::frames().free_frames();
    const std::size_t caps_before = t.used_slots();
    const auto all = cap::KRights::Send | cap::KRights::Receive | cap::KRights::Write | cap::KRights::Delegate;
    auto ep = t.create(cap::kBootRootSpace, kEndpoint, all);
    auto console = t.create(cap::kBootRootSpace, kConsole, all);
    if (!ep || !console) {
        return false;
    }
    auto server_ep = t.delegate(cap::kBootRootSpace, *ep, kServerSpace, cap::KRights::Receive);
    auto client_ep = t.delegate(cap::kBootRootSpace, *ep, kClientSpace, cap::KRights::Send);
    auto client_console = t.delegate(cap::kBootRootSpace, *console, kClientSpace, cap::KRights::Write);
    auto server = aios::kernel::create_domain(2, kServerSpace, aios_server_image_start,
                                              image_size(aios_server_image_start, aios_server_image_end));
    auto client = aios::kernel::create_domain(3, kClientSpace, aios_client_image_start,
                                              image_size(aios_client_image_start, aios_client_image_end));
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    if (!server_ep || !client_ep || !client_console || !server || !client || !sc ||
        !aios::kernel::spawn(*server, *server_ep, 0, *sc) ||
        !aios::kernel::spawn(*client, *client_ep, *client_console, *sc)) {
        serial::write("AIOS kernel: could not create the IPC domains\n");
        return false;
    }
    if (aios::kernel::run_until_idle() != 0) {
        serial::write("AIOS kernel: IPC domains deadlocked\n");
        return false;
    }
    // Checked before the roots go, since removing them would also remove what the domains held:
    // only the two roots and the SchedContext may be left.
    const bool clean = aios::kernel::mm::frames().free_frames() == free_before && t.used_slots() == caps_before + 3;
    (void)t.remove(cap::kBootRootSpace, *ep);
    (void)t.remove(cap::kBootRootSpace, *console);
    if (!clean) {
        serial::write("AIOS kernel: finished domains kept frames or capabilities\n");
        return false;
    }
    serial::write("AIOS kernel: finished domains returned every frame and capability\n");
    const auto s = aios::kernel::exit_of(2);
    const auto c = aios::kernel::exit_of(3);
    return !s.faulted && s.status == 0 && !c.faulted && c.status == 0;
}

// Domain 4 spins forever on a 5-of-10-ticks budget; domain 5 shares its priority. Domain 5 only
// gets to print if the timer preempts domain 4, which is stopped when the deadline passes.
bool run_preemption_domains() noexcept {
    namespace cap = aios::kernel::cap;
    constexpr cap::SpaceId kSpinnerSpace = 4;
    constexpr cap::SpaceId kTalkerSpace = 5;
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    auto& t = cap::tables();
    auto console = t.create(cap::kBootRootSpace, kConsole, cap::KRights::Write | cap::KRights::Delegate);
    auto talker_console =
        console ? t.delegate(cap::kBootRootSpace, *console, kTalkerSpace, cap::KRights::Write) : console;
    auto spinner = aios::kernel::create_domain(4, kSpinnerSpace, aios_spinner_image_start,
                                               image_size(aios_spinner_image_start, aios_spinner_image_end));
    auto talker = aios::kernel::create_domain(5, kTalkerSpace, aios_talker_image_start,
                                              image_size(aios_talker_image_start, aios_talker_image_end));
    auto sc = aios::kernel::create_sched_context(1, 5, 10);
    if (!talker_console || !spinner || !talker || !sc || !aios::kernel::spawn(*spinner, 0, 0, *sc) ||
        !aios::kernel::spawn(*talker, *talker_console, 0, *sc)) {
        return false;
    }
    constexpr std::uint64_t kRunTicks = 50;
    (void)aios::kernel::run_until_idle(aios::kernel::arch::lapic::ticks() + kRunTicks);
    (void)t.remove(cap::kBootRootSpace, *console);
    if (!aios::kernel::arch::kernel_entry_state_ok()) {
        aios::kernel::serial::write("AIOS kernel: ring 3 changed the kernel's FS base or RFLAGS.AC\n");
        return false;
    }
    const auto talked = aios::kernel::exit_of(5);
    const bool spinner_kept_its_state = aios::kernel::exit_of(4).faulted;  // stopped, not exited 1
    return spinner_kept_its_state && !talked.faulted && talked.status == 0;
}

// Domain 6 spins on a budget as long as its period, so it never runs out and only the timer can
// enforce the deadline; domain 7 is blocked receiving on an endpoint nobody sends to. Both must be
// stopped at the deadline, leaving no blocked thread behind.
bool run_deadline_domains() noexcept {
    namespace cap = aios::kernel::cap;
    namespace serial = aios::kernel::serial;
    constexpr cap::SpaceId kSpinnerSpace = 6;
    constexpr cap::SpaceId kWaiterSpace = 7;
    constexpr cap::KObject kEndpoint{.type = cap::KObjectType::Endpoint, .id = 1};
    auto& t = cap::tables();
    auto ep = t.create(cap::kBootRootSpace, kEndpoint, cap::KRights::Receive | cap::KRights::Delegate);
    auto waiter_ep = ep ? t.delegate(cap::kBootRootSpace, *ep, kWaiterSpace, cap::KRights::Receive) : ep;
    auto spinner = aios::kernel::create_domain(6, kSpinnerSpace, aios_spinner_image_start,
                                               image_size(aios_spinner_image_start, aios_spinner_image_end));
    auto waiter = aios::kernel::create_domain(7, kWaiterSpace, aios_waiter_image_start,
                                              image_size(aios_waiter_image_start, aios_waiter_image_end));
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    if (!waiter_ep || !spinner || !waiter || !sc || !aios::kernel::spawn(*waiter, *waiter_ep, 0, *sc) ||
        !aios::kernel::spawn(*spinner, 0, 0, *sc)) {
        return false;
    }
    constexpr std::uint64_t kRunTicks = 50;
    const std::uint32_t blocked = aios::kernel::run_until_idle(aios::kernel::arch::lapic::ticks() + kRunTicks);
    (void)t.remove(cap::kBootRootSpace, *ep);
    if (blocked != 0 || !aios::kernel::exit_of(6).faulted || !aios::kernel::exit_of(7).faulted) {
        serial::write("AIOS kernel: the deadline did not stop every domain\n");
        return false;
    }
    serial::write("AIOS kernel: the deadline stopped a spinning and a blocked domain\n");
    return true;
}

// A failed SchedContext creation (here: the boot root's capability space is full) must not use up
// one of the kernel's scheduling-context slots.
bool check_sched_context_slots() noexcept {
    namespace cap = aios::kernel::cap;
    auto& t = cap::tables();
    constexpr cap::KObject kFiller{.type = cap::KObjectType::IoPort, .id = 0xFFFF};
    cap::CapHandle fillers[cap::kHandlesPerSpace] = {};
    std::size_t filled = 0;
    for (auto h = t.create(cap::kBootRootSpace, kFiller, cap::KRights::Read); h;
         h = t.create(cap::kBootRootSpace, kFiller, cap::KRights::Read)) {
        fillers[filled++] = *h;
    }
    bool all_failed = true;
    for (int i = 0; i < 16; ++i) {
        all_failed = all_failed && !aios::kernel::create_sched_context(1, 10, 10);
    }
    for (std::size_t i = 0; i < filled; ++i) {
        (void)t.remove(cap::kBootRootSpace, fillers[i]);
    }
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    if (!all_failed || !sc) {
        aios::kernel::serial::write("AIOS kernel: failed SchedContext creations used up slots\n");
        return false;
    }
    (void)t.remove(cap::kBootRootSpace, *sc);
    aios::kernel::serial::write("AIOS kernel: SchedContext slots survive failed creations\n");
    return true;
}

// Physical address of PCI 0000:00:00.0's configuration page, once ECAM was found (0 before).
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::uint64_t g_host_bridge_config = 0;

// Domain 8 gets a DMA page (Read, Write) and the host bridge's configuration page (Read only) as
// capabilities and nothing else: it must map both, report the DMA page's physical address through
// it, and exit with the vendor id it reads from configuration space.
bool run_device_domain() noexcept {
    namespace cap = aios::kernel::cap;
    namespace mm = aios::kernel::mm;
    namespace serial = aios::kernel::serial;
    if (g_host_bridge_config == 0) {
        serial::write("AIOS kernel: no PCI configuration page for the device domain\n");
        return false;
    }
    constexpr cap::SpaceId kDriverSpace = 8;
    auto& t = cap::tables();
    auto dma = aios::kernel::create_dma_frame();
    auto config = aios::kernel::create_device_frame(mm::PhysAddr{g_host_bridge_config});
    auto driver_dma =
        dma ? t.delegate(cap::kBootRootSpace, *dma, kDriverSpace, cap::KRights::Read | cap::KRights::Write)
            : std::expected<cap::CapHandle, cap::CapError>(std::unexpected(cap::CapError::InvalidHandle));
    auto driver_config = config ? t.delegate(cap::kBootRootSpace, *config, kDriverSpace, cap::KRights::Read) : config;
    auto domain = aios::kernel::create_domain(8, kDriverSpace, aios_dma_image_start,
                                              image_size(aios_dma_image_start, aios_dma_image_end));
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    if (!driver_dma || !driver_config || !domain || !sc ||
        !aios::kernel::spawn(*domain, *driver_dma, *driver_config, *sc) || aios::kernel::run_until_idle() != 0) {
        return false;
    }
    const std::uint64_t dma_phys = t.lookup(cap::kBootRootSpace, *dma, cap::KRights::Read)->object.id;
    const std::uint64_t written = *static_cast<const std::uint64_t*>(mm::phys_to_virt(mm::PhysAddr{dma_phys}));
    (void)t.remove(cap::kBootRootSpace, *dma);
    (void)t.remove(cap::kBootRootSpace, *config);
    (void)mm::frames().free(mm::PhysAddr{dma_phys});
    const auto exit = aios::kernel::exit_of(8);
    if (exit.faulted || exit.status != 0x8086 || written != dma_phys) {
        serial::write("AIOS kernel: the device domain did not see its DMA page and PCI configuration\n");
        return false;
    }
    serial::write("AIOS kernel: domain 8 used its DMA page and read the host bridge's vendor id\n");
    return true;
}

// Domain 52 uses I/O port capabilities (roadmap M14.1b2a): it may read the i8042 status port 0x64
// and write the POST diagnostic port 0x80, and exits with 0 when the kernel let it do just that.
bool run_ports_domain() noexcept {
    namespace cap = aios::kernel::cap;
    constexpr cap::SpaceId kSpace = 52;
    constexpr auto kRw = cap::KRights::Read | cap::KRights::Write | cap::KRights::Delegate;
    auto& t = cap::tables();
    auto console = t.create(cap::kBootRootSpace, {.type = cap::KObjectType::IoPort, .id = 0x3F8}, kRw);
    auto status = t.create(cap::kBootRootSpace, {.type = cap::KObjectType::IoPort, .id = 0x64}, kRw);
    auto post = t.create(cap::kBootRootSpace, {.type = cap::KObjectType::IoPort, .id = 0x80}, kRw);
    if (!console || !status || !post || !t.delegate(cap::kBootRootSpace, *console, kSpace, cap::KRights::Write) ||
        !t.delegate(cap::kBootRootSpace, *status, kSpace, cap::KRights::Read) ||
        !t.delegate(cap::kBootRootSpace, *post, kSpace, cap::KRights::Write)) {
        return false;
    }
    auto domain = aios::kernel::create_domain(52, kSpace, aios_ports_image_start,
                                              image_size(aios_ports_image_start, aios_ports_image_end));
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    if (!domain || !sc || !aios::kernel::spawn(*domain, 0, 0, *sc) || aios::kernel::run_until_idle() != 0) {
        return false;
    }
    for (const auto handle : {*console, *status, *post, *sc}) {
        (void)t.remove(cap::kBootRootSpace, handle);
    }
    const auto ended = aios::kernel::exit_of(52);
    if (ended.faulted || ended.status != 0) {
        aios::kernel::serial::write("AIOS kernel: the I/O port domain failed check ");
        aios::kernel::serial::write_dec(ended.status);
        aios::kernel::serial::write("\n");
        return false;
    }
    aios::kernel::serial::write("AIOS kernel: a user domain used its I/O port capabilities and was refused the rest\n");
    return true;
}

// Domain 9 is the first C++ user program (kernel/user/hello.cpp): it prints through its console
// capability and exits with a checksum of what it printed.
bool run_cxx_domain() noexcept {
    namespace cap = aios::kernel::cap;
    constexpr cap::SpaceId kSpace = 9;
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    constexpr std::uint64_t kExpectedStatus = 1777;  // FNV-1a of the greeting, low 16 bits
    auto& t = cap::tables();
    auto console = t.create(cap::kBootRootSpace, kConsole, cap::KRights::Write | cap::KRights::Delegate);
    auto mine = console ? t.delegate(cap::kBootRootSpace, *console, kSpace, cap::KRights::Write) : console;
    auto domain = aios::kernel::create_domain(9, kSpace, aios_hello_image_start,
                                              image_size(aios_hello_image_start, aios_hello_image_end));
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    if (!mine || !domain || !sc || !aios::kernel::spawn(*domain, *mine, 0, *sc) ||
        aios::kernel::run_until_idle() != 0) {
        return false;
    }
    (void)t.remove(cap::kBootRootSpace, *console);
    const auto exit = aios::kernel::exit_of(9);
    return !exit.faulted && exit.status == kExpectedStatus;
}

// Domains 18 and 19 run kernel/user/stack.cpp (roadmap M6.17): user stacks are four pages with an
// unmapped guard page below. Domain 18 uses 12 KiB of stack and exits normally; domain 19 writes
// one byte below its stack and must be killed by a page fault, not corrupt anything.
bool run_stack_domains() noexcept {
    namespace cap = aios::kernel::cap;
    namespace mm = aios::kernel::mm;
    constexpr cap::SpaceId kSpace = 18;
    constexpr cap::SpaceId kGuardSpace = 19;
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    auto& t = cap::tables();
    auto console = t.create(cap::kBootRootSpace, kConsole, cap::KRights::Write | cap::KRights::Delegate);
    auto mine = console ? t.delegate(cap::kBootRootSpace, *console, kSpace, cap::KRights::Write) : console;
    // Give the guard-test domain a valid writable frame so the mapping refusal tests the
    // reserved address, not a missing capability.
    auto frame = aios::kernel::create_dma_frame();
    auto guard_frame =
        frame ? t.delegate(cap::kBootRootSpace, *frame, kGuardSpace, cap::KRights::Read | cap::KRights::Write)
              : std::expected<cap::CapHandle, cap::CapError>(std::unexpected(cap::CapError::InvalidHandle));
    const auto size = image_size(aios_stack_image_start, aios_stack_image_end);
    auto deep = aios::kernel::create_domain(18, kSpace, aios_stack_image_start, size);
    auto guard = aios::kernel::create_domain(19, kGuardSpace, aios_stack_image_start, size);
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    if (!mine || !guard_frame || !deep || !guard || !sc || !aios::kernel::spawn(*deep, *mine, 0, *sc) ||
        !aios::kernel::spawn(*guard, *guard_frame, 1, *sc) || aios::kernel::run_until_idle() != 0) {
        return false;
    }
    (void)t.remove(cap::kBootRootSpace, *console);
    const auto frame_phys = t.lookup(cap::kBootRootSpace, *frame, cap::KRights::Read)->object.id;
    (void)t.remove(cap::kBootRootSpace, *frame);
    (void)mm::frames().free(mm::PhysAddr{frame_phys});
    const auto deep_exit = aios::kernel::exit_of(18);
    const auto guard_exit = aios::kernel::exit_of(19);
    constexpr std::uint64_t kPageFault = 14;
    if (deep_exit.faulted || deep_exit.status < 100 || deep_exit.status > 355 || !guard_exit.faulted ||
        guard_exit.status != kPageFault) {
        return false;
    }
    aios::kernel::serial::write("AIOS kernel: a user stack holds 12 KiB and its guard page stops an overflow\n");
    return true;
}

/// What the clock domain should find: kClockAbsent (no clock), 0 (a clock without wall time) or the
/// RTC's Unix seconds when the clock started.
constexpr std::uint64_t kClockAbsent = ~std::uint64_t{0};
std::uint64_t g_clock_expect = kClockAbsent;

// Domain 51 reads the clock through the Clock system call (roadmap M14.2c). It is told what the
// kernel's clock should give (g_clock_expect) and exits with 0 when the readings match it: NoClock
// without a clock; otherwise readings that move forward, with a wall time from the RTC's boot time
// on, or 0 when there was no RTC.
bool run_clock_domain() noexcept {
    namespace cap = aios::kernel::cap;
    constexpr cap::SpaceId kSpace = 51;
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    auto& t = cap::tables();
    auto console = t.create(cap::kBootRootSpace, kConsole, cap::KRights::Write | cap::KRights::Delegate);
    auto mine = console ? t.delegate(cap::kBootRootSpace, *console, kSpace, cap::KRights::Write) : console;
    auto domain = aios::kernel::create_domain(51, kSpace, aios_clock_image_start,
                                              image_size(aios_clock_image_start, aios_clock_image_end));
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    if (!mine || !domain || !sc || !aios::kernel::spawn(*domain, *mine, g_clock_expect, *sc) ||
        aios::kernel::run_until_idle() != 0) {
        return false;
    }
    (void)t.remove(cap::kBootRootSpace, *console);
    (void)t.remove(cap::kBootRootSpace, *sc);
    const auto ended = aios::kernel::exit_of(51);
    if (ended.faulted || ended.status != 0) {
        aios::kernel::serial::write("AIOS kernel: the clock domain failed check ");
        aios::kernel::serial::write_dec(ended.status);
        aios::kernel::serial::write("\n");
        return false;
    }
    aios::kernel::serial::write(
        g_clock_expect == kClockAbsent ? "AIOS kernel: a user domain was told there is no clock\n"
        : g_clock_expect == 0          ? "AIOS kernel: a user domain read a monotonic clock without a wall time\n"
                                       : "AIOS kernel: a user domain read a monotonic clock with the wall time\n");
    return true;
}

// Domain 56 checks the Timeout system call (roadmap M14.9a, kernel/user/timeout.cpp) on endpoint
// 18, which nothing else notifies, so only its own timeouts can wake its waits. It needs the clock.
bool run_timeout_domain() noexcept {
    namespace cap = aios::kernel::cap;
    if (g_clock_expect == kClockAbsent) {
        aios::kernel::serial::write("AIOS kernel: no clock, so the timeout domain does not run\n");
        return true;
    }
    constexpr cap::SpaceId kSpace = 56;
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    constexpr cap::KObject kEndpoint{.type = cap::KObjectType::Endpoint, .id = 18};
    auto& t = cap::tables();
    auto console = t.create(cap::kBootRootSpace, kConsole, cap::KRights::Write | cap::KRights::Delegate);
    auto ep =
        t.create(cap::kBootRootSpace, kEndpoint, cap::KRights::Send | cap::KRights::Receive | cap::KRights::Delegate);
    auto my_console = console ? t.delegate(cap::kBootRootSpace, *console, kSpace, cap::KRights::Write) : console;
    auto my_ep = ep ? t.delegate(cap::kBootRootSpace, *ep, kSpace, cap::KRights::Send | cap::KRights::Receive) : ep;
    // The same endpoint once more with Receive alone, which may wait there but not arm a timeout.
    auto receive_only = ep ? t.delegate(cap::kBootRootSpace, *ep, kSpace, cap::KRights::Receive) : ep;
    auto domain = aios::kernel::create_domain(56, kSpace, aios_timeout_image_start,
                                              image_size(aios_timeout_image_start, aios_timeout_image_end));
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    const bool ran = my_console && my_ep && receive_only && *receive_only == *my_ep + 1 && domain && sc &&
                     aios::kernel::spawn(*domain, *my_console, *my_ep, *sc) && aios::kernel::run_until_idle() == 0;
    for (auto* h : {&console, &ep}) {
        if (*h) {
            (void)t.remove(cap::kBootRootSpace, **h);
        }
    }
    if (sc) {
        (void)t.remove(cap::kBootRootSpace, *sc);
    }
    const auto ended = aios::kernel::exit_of(56);
    if (!ran || ended.faulted || ended.status != 0) {
        aios::kernel::serial::write("AIOS kernel: the timeout domain failed check ");
        aios::kernel::serial::write_dec(ended.status);
        aios::kernel::serial::write("\n");
        return false;
    }
    aios::kernel::serial::write("AIOS kernel: a user domain's timeouts woke its waits\n");
    return true;
}

// Domain 40 runs 40 times in a row (roadmap M6.18a): more than the kernel has thread slots, so each
// run must reuse the slot of a domain that was torn down. It has no console capability, so
// kernel/user/hello.cpp fails to print and exits with 1.
bool run_slot_reuse() noexcept {
    namespace cap = aios::kernel::cap;
    constexpr int kRuns = 40;
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    if (!sc) {
        return false;
    }
    for (int i = 0; i < kRuns; ++i) {
        auto domain = aios::kernel::create_domain(40, 40, aios_hello_image_start,
                                                  image_size(aios_hello_image_start, aios_hello_image_end));
        if (!domain || !aios::kernel::spawn(*domain, 0, 0, *sc) || aios::kernel::run_until_idle() != 0) {
            aios::kernel::serial::write("AIOS kernel: run of domain 40 could not start\n");
            return false;
        }
        const auto exit = aios::kernel::exit_of(40);
        if (exit.faulted || exit.status != 1) {
            return false;
        }
    }
    // A record that a later run of the same id replaced must not come back once that later run's
    // slot is reused: fill every slot so that domain 41's first run sits in the last one, run it
    // again (another program with another exit code, in slot 0), then let domain 43 take slot 0.
    const auto hello_size = image_size(aios_hello_image_start, aios_hello_image_end);
    for (int i = 0; i < 16; ++i) {
        const std::uint32_t id = i < 15 ? 42 : 41;
        auto domain =
            aios::kernel::create_domain(id, static_cast<cap::SpaceId>(id), aios_hello_image_start, hello_size);
        if (!domain || !aios::kernel::spawn(*domain, 0, 0, *sc)) {
            return false;
        }
    }
    auto again = aios::kernel::create_domain(41, 41, aios_stack_image_start,
                                             image_size(aios_stack_image_start, aios_stack_image_end));
    auto other = aios::kernel::create_domain(43, 43, aios_hello_image_start, hello_size);
    if (aios::kernel::run_until_idle() != 0 || aios::kernel::exit_of(41).status != 1 || !again ||
        !aios::kernel::spawn(*again, 0, 1, *sc) || aios::kernel::run_until_idle() != 0 ||
        aios::kernel::exit_of(41).status == 1 || !other || !aios::kernel::spawn(*other, 0, 0, *sc) ||
        aios::kernel::run_until_idle() != 0) {
        return false;
    }
    const auto lost = aios::kernel::exit_of(41);
    if (!lost.faulted || lost.status != 0) {
        aios::kernel::serial::write("AIOS kernel: an older run's exit record came back\n");
        return false;
    }
    (void)cap::tables().remove(cap::kBootRootSpace, *sc);
    aios::kernel::serial::write("AIOS kernel: 40 domains ran one after another in reused thread slots\n");
    // Roadmap M6.18b: removing a SchedContext's last capability gives its slot back.
    for (int i = 0; i < kRuns; ++i) {
        auto again = aios::kernel::create_sched_context(1, 10, 10);
        if (!again || !cap::tables().remove(cap::kBootRootSpace, *again)) {
            aios::kernel::serial::write("AIOS kernel: SchedContext slots ran out\n");
            return false;
        }
    }
    aios::kernel::serial::write("AIOS kernel: 40 SchedContexts were created and dropped in reused slots\n");
    return true;
}

// Domain 14 runs the native intent classifier (kernel/user/classify.cpp, roadmap M5.24c) on a fixed
// request: floating-point inference in an unprivileged domain, using only SSE state the kernel saves.
// It exits with 40 + the intent kind; "cancel the running job" is Cancel (4).
bool run_classify_domain() noexcept {
    namespace cap = aios::kernel::cap;
    constexpr cap::SpaceId kSpace = 14;
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    constexpr std::uint64_t kExpectedStatus = 44;
    auto& t = cap::tables();
    auto console = t.create(cap::kBootRootSpace, kConsole, cap::KRights::Write | cap::KRights::Delegate);
    auto mine = console ? t.delegate(cap::kBootRootSpace, *console, kSpace, cap::KRights::Write) : console;
    auto domain = aios::kernel::create_domain(14, kSpace, aios_classify_image_start,
                                              image_size(aios_classify_image_start, aios_classify_image_end));
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    if (!mine || !domain || !sc || !aios::kernel::spawn(*domain, *mine, 0, *sc) ||
        aios::kernel::run_until_idle() != 0) {
        return false;
    }
    (void)t.remove(cap::kBootRootSpace, *console);
    const auto exit = aios::kernel::exit_of(14);
    return !exit.faulted && exit.status == kExpectedStatus;
}

// Domain 16 reads whole requests natively (kernel/user/intent.cpp, roadmap M5.35, M5.51): the
// intent classifier and the slot tagger serve lines over IPC, and client domain 21 finds "cancel"
// and goal 42 in "cancel goal 42" through them, exiting with 1000 * kind + goal, so 4042. Its image is 9 pages; user
// images may have up to 16, and a 17-page image is refused before anything is allocated.
bool run_intent_domain() noexcept {
    namespace cap = aios::kernel::cap;
    namespace serial = aios::kernel::serial;
    constexpr cap::SpaceId kSpace = 16;
    constexpr std::uint64_t kTooBig = 17 * 4096;
    if (aios::kernel::create_domain(16, kSpace, aios_intent_image_start, kTooBig)) {
        serial::write("AIOS kernel: a 17-page user image was accepted\n");
        return false;
    }
    serial::write("AIOS kernel: a 17-page user image was refused\n");
    // Domain 16 serves intent reading on endpoint 6 (roadmap M5.51); domain 21
    // (kernel/user/intent_client.cpp) reads "cancel goal 42" through it and exits 1000 * kind + goal.
    constexpr cap::SpaceId kClient = 21;
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    constexpr cap::KObject kEndpoint{.type = cap::KObjectType::Endpoint, .id = 6};
    constexpr std::uint64_t kExpectedStatus = 4042;
    auto& t = cap::tables();
    auto console = t.create(cap::kBootRootSpace, kConsole, cap::KRights::Write | cap::KRights::Delegate);
    auto ep =
        t.create(cap::kBootRootSpace, kEndpoint, cap::KRights::Send | cap::KRights::Receive | cap::KRights::Delegate);
    auto server_console = console ? t.delegate(cap::kBootRootSpace, *console, kSpace, cap::KRights::Write) : console;
    auto server_ep = ep ? t.delegate(cap::kBootRootSpace, *ep, kSpace, cap::KRights::Receive) : ep;
    auto client_console = console ? t.delegate(cap::kBootRootSpace, *console, kClient, cap::KRights::Write) : console;
    auto client_ep = ep ? t.delegate(cap::kBootRootSpace, *ep, kClient, cap::KRights::Send) : ep;
    auto server = aios::kernel::create_domain(16, kSpace, aios_intent_image_start,
                                              image_size(aios_intent_image_start, aios_intent_image_end));
    auto client = aios::kernel::create_domain(21, kClient, aios_intent_client_image_start,
                                              image_size(aios_intent_client_image_start, aios_intent_client_image_end));
    auto server_sc = aios::kernel::create_sched_context(1, 10, 10);
    auto client_sc = aios::kernel::create_sched_context(1, 10, 10);
    // The deadline (5 s) stops both if the server never answers.
    const bool ok = server_console && server_ep && client_console && client_ep && server && client && server_sc &&
                    client_sc && aios::kernel::spawn(*server, *server_console, *server_ep, *server_sc) &&
                    aios::kernel::spawn(*client, *client_console, *client_ep, *client_sc) &&
                    aios::kernel::run_until_idle(aios::kernel::arch::lapic::ticks() + 5000) == 0;
    if (console) {
        (void)t.remove(cap::kBootRootSpace, *console);
    }
    if (ep) {
        (void)t.remove(cap::kBootRootSpace, *ep);
    }
    const auto s = aios::kernel::exit_of(16);
    const auto c = aios::kernel::exit_of(21);
    return ok && !s.faulted && s.status == 0 && !c.faulted && c.status == kExpectedStatus;
}

// Domain 17 serves the native command completer (kernel/user/complete.cpp, roadmap M5.43/M5.45) on
// endpoint 5; domain 20 (kernel/user/complete_client.cpp) asks it to complete "hist", checks its
// refusals, stops it, and exits with 1700 + the characters added (1703 for "ory").
bool run_complete_domain() noexcept {
    namespace cap = aios::kernel::cap;
    constexpr cap::SpaceId kServer = 17;
    constexpr cap::SpaceId kClient = 20;
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    constexpr cap::KObject kEndpoint{.type = cap::KObjectType::Endpoint, .id = 5};
    constexpr std::uint64_t kExpectedStatus = 1703;
    auto& t = cap::tables();
    auto console = t.create(cap::kBootRootSpace, kConsole, cap::KRights::Write | cap::KRights::Delegate);
    auto ep =
        t.create(cap::kBootRootSpace, kEndpoint, cap::KRights::Send | cap::KRights::Receive | cap::KRights::Delegate);
    auto server_console = console ? t.delegate(cap::kBootRootSpace, *console, kServer, cap::KRights::Write) : console;
    auto server_ep = ep ? t.delegate(cap::kBootRootSpace, *ep, kServer, cap::KRights::Receive) : ep;
    auto client_console = console ? t.delegate(cap::kBootRootSpace, *console, kClient, cap::KRights::Write) : console;
    auto client_ep = ep ? t.delegate(cap::kBootRootSpace, *ep, kClient, cap::KRights::Send) : ep;
    auto server = aios::kernel::create_domain(17, kServer, aios_complete_image_start,
                                              image_size(aios_complete_image_start, aios_complete_image_end));
    auto client =
        aios::kernel::create_domain(20, kClient, aios_complete_client_image_start,
                                    image_size(aios_complete_client_image_start, aios_complete_client_image_end));
    auto server_sc = aios::kernel::create_sched_context(1, 10, 10);
    auto client_sc = aios::kernel::create_sched_context(1, 10, 10);
    // The deadline (5 s) stops both if the server never answers.
    const bool ok = server_console && server_ep && client_console && client_ep && server && client && server_sc &&
                    client_sc && aios::kernel::spawn(*server, *server_console, *server_ep, *server_sc) &&
                    aios::kernel::spawn(*client, *client_console, *client_ep, *client_sc) &&
                    aios::kernel::run_until_idle(aios::kernel::arch::lapic::ticks() + 5000) == 0;
    if (console) {
        (void)t.remove(cap::kBootRootSpace, *console);
    }
    if (ep) {
        (void)t.remove(cap::kBootRootSpace, *ep);
    }
    const auto s = aios::kernel::exit_of(17);
    const auto c = aios::kernel::exit_of(20);
    return ok && !s.faulted && s.status == 0 && !c.faulted && c.status == kExpectedStatus;
}

// Domain 11 runs the same C++ program on application processor 1: its creator picked that CPU in
// the scheduling context. A context for a CPU that is not online is refused.
bool run_ap_domain() noexcept {
    namespace cap = aios::kernel::cap;
    namespace serial = aios::kernel::serial;
    constexpr cap::SpaceId kSpace = 11;
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    constexpr std::uint64_t kExpectedStatus = 1777;
    if (aios::kernel::arch::smp::cpus_online() < 2) {
        serial::write("AIOS kernel: no application processor to run domain 11 on\n");
        return false;
    }
    if (aios::kernel::create_sched_context(1, 10, 10, aios::kernel::arch::kMaxCpus) ||
        aios::kernel::create_sched_context(1, 10, 10, aios::kernel::arch::smp::cpus_online())) {
        serial::write("AIOS kernel: a SchedContext for an offline CPU was accepted\n");
        return false;
    }
    serial::write("AIOS kernel: a SchedContext for an offline CPU was refused\n");
    auto& t = cap::tables();
    auto console = t.create(cap::kBootRootSpace, kConsole, cap::KRights::Write | cap::KRights::Delegate);
    auto mine = console ? t.delegate(cap::kBootRootSpace, *console, kSpace, cap::KRights::Write) : console;
    auto domain = aios::kernel::create_domain(11, kSpace, aios_hello_image_start,
                                              image_size(aios_hello_image_start, aios_hello_image_end));
    auto sc = aios::kernel::create_sched_context(1, 10, 10, 1);
    if (!mine || !domain || !sc || !aios::kernel::spawn(*domain, *mine, 0, *sc) ||
        aios::kernel::run_until_idle() != 0) {
        return false;
    }
    (void)t.remove(cap::kBootRootSpace, *console);
    const auto exit = aios::kernel::exit_of(11);
    const std::uint32_t cpu = aios::kernel::cpu_of(11);
    serial::write("AIOS kernel: domain 11 ran on CPU ");
    serial::write_dec(cpu);
    serial::write("\n");
    return cpu == 1 && !exit.faulted && exit.status == kExpectedStatus;
}

// Domains 12 (server, CPU 1) and 13 (client, CPU 0) play 200 rounds of IPC ping-pong. Every wake-up
// crosses CPUs, so without a wake-up interrupt each round would wait for the woken CPU's next timer
// tick (1 ms); the rounds must finish in fewer ticks than half their number.
bool run_cross_cpu_ipc() noexcept {
    namespace cap = aios::kernel::cap;
    namespace serial = aios::kernel::serial;
    constexpr std::uint64_t kRounds = 200;  // as in kernel/user/pingpong.cpp
    constexpr cap::KObject kEndpoint{.type = cap::KObjectType::Endpoint, .id = 2};
    auto& t = cap::tables();
    auto ep =
        t.create(cap::kBootRootSpace, kEndpoint, cap::KRights::Send | cap::KRights::Receive | cap::KRights::Delegate);
    auto server_ep = ep ? t.delegate(cap::kBootRootSpace, *ep, 12, cap::KRights::Receive) : ep;
    auto client_ep = ep ? t.delegate(cap::kBootRootSpace, *ep, 13, cap::KRights::Send) : ep;
    const auto size = image_size(aios_pingpong_image_start, aios_pingpong_image_end);
    auto server = aios::kernel::create_domain(12, 12, aios_pingpong_image_start, size);
    auto client = aios::kernel::create_domain(13, 13, aios_pingpong_image_start, size);
    auto server_sc = aios::kernel::create_sched_context(1, 10, 10, 1);
    auto client_sc = aios::kernel::create_sched_context(1, 10, 10, 0);
    if (!server_ep || !client_ep || !server || !client || !server_sc || !client_sc ||
        !aios::kernel::spawn(*server, *server_ep, 0, *server_sc) ||
        !aios::kernel::spawn(*client, *client_ep, 1, *client_sc)) {
        serial::write("AIOS kernel: could not create the ping-pong domains\n");
        return false;
    }
    const std::uint64_t start = aios::kernel::arch::lapic::ticks();
    const std::uint32_t blocked = aios::kernel::run_until_idle(start + 5000);
    const std::uint64_t elapsed = aios::kernel::arch::lapic::ticks() - start;
    (void)t.remove(cap::kBootRootSpace, *ep);
    serial::write("AIOS kernel: 200 IPC round trips between CPU 0 and CPU 1 took ");
    serial::write_dec(elapsed);
    serial::write(" ticks\n");
    const auto s = aios::kernel::exit_of(12);
    const auto c = aios::kernel::exit_of(13);
    if (blocked != 0 || s.faulted || s.status != 0 || c.faulted || c.status != 0 || aios::kernel::cpu_of(12) != 1 ||
        aios::kernel::cpu_of(13) != 0 || elapsed >= kRounds / 2) {
        return false;
    }
    serial::write("AIOS kernel: IPC across CPUs wakes the other CPU at once\n");
    return true;
}

// Domains 44 (CPU 1) and 45 (CPU 0) run kernel/user/beside_lock.cpp (roadmap M6.16j2c2): 44 makes
// IPC calls while 45 makes system calls that take the big kernel lock. IPC runs without that lock,
// so some of 44's calls must go through while CPU 0 holds it.
bool run_ipc_beside_kernel_lock() noexcept {
    namespace cap = aios::kernel::cap;
    namespace serial = aios::kernel::serial;
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    auto& t = cap::tables();
    auto console = t.create(cap::kBootRootSpace, kConsole, cap::KRights::Write | cap::KRights::Delegate);
    auto mine = console ? t.delegate(cap::kBootRootSpace, *console, 45, cap::KRights::Write) : console;
    const auto size = image_size(aios_beside_lock_image_start, aios_beside_lock_image_end);
    auto ipc_side = aios::kernel::create_domain(44, 44, aios_beside_lock_image_start, size);
    auto locked_side = aios::kernel::create_domain(45, 45, aios_beside_lock_image_start, size);
    auto ipc_sc = aios::kernel::create_sched_context(1, 10, 10, 1);
    auto locked_sc = aios::kernel::create_sched_context(1, 10, 10, 0);
    const std::uint64_t before = aios::kernel::ipc_ops_beside_kernel_lock();
    const std::uint64_t copies_before = aios::kernel::ipc_copies_beside_kernel_lock();
    if (!mine || !ipc_side || !locked_side || !ipc_sc || !locked_sc || !aios::kernel::spawn(*ipc_side, 0, 0, *ipc_sc) ||
        !aios::kernel::spawn(*locked_side, *mine, 1, *locked_sc) || aios::kernel::run_until_idle() != 0) {
        serial::write("AIOS kernel: could not run the IPC-beside-the-lock domains\n");
        return false;
    }
    (void)t.remove(cap::kBootRootSpace, *console);
    const std::uint64_t beside = aios::kernel::ipc_ops_beside_kernel_lock() - before;
    const std::uint64_t copies = aios::kernel::ipc_copies_beside_kernel_lock() - copies_before;
    const auto a = aios::kernel::exit_of(44);
    const auto b = aios::kernel::exit_of(45);
    serial::write("AIOS kernel: ");
    serial::write_dec(beside);
    serial::write(" IPC calls ran while another CPU held the kernel lock; ");
    serial::write_dec(copies);
    serial::write(" copied their message in meanwhile\n");
    if (a.faulted || a.status != 0 || b.faulted || b.status != 0 || aios::kernel::cpu_of(44) != 1 ||
        aios::kernel::cpu_of(45) != 0 || beside == 0) {
        return false;
    }
    serial::write("AIOS kernel: IPC system calls run without the big kernel lock\n");
    if (copies == 0) {
        return false;
    }
    serial::write("AIOS kernel: IPC system calls check and copy without the big kernel lock\n");
    return true;
}

// Domains 46 (server, CPU 0, spawned first so it has the lower thread slot) and 47 (client, CPU 1)
// play IPC ping-pong (roadmap M6.16j2c2). The client's unlocked Call blocks it and wakes the server
// while CPU 0 may be deciding whether anything can still run; both must finish normally.
bool run_reverse_cross_cpu_ipc() noexcept {
    namespace cap = aios::kernel::cap;
    namespace serial = aios::kernel::serial;
    constexpr cap::KObject kEndpoint{.type = cap::KObjectType::Endpoint, .id = 2};  // idle after run_cross_cpu_ipc
    auto& t = cap::tables();
    auto ep =
        t.create(cap::kBootRootSpace, kEndpoint, cap::KRights::Send | cap::KRights::Receive | cap::KRights::Delegate);
    auto server_ep = ep ? t.delegate(cap::kBootRootSpace, *ep, 46, cap::KRights::Receive) : ep;
    auto client_ep = ep ? t.delegate(cap::kBootRootSpace, *ep, 47, cap::KRights::Send) : ep;
    const auto size = image_size(aios_pingpong_image_start, aios_pingpong_image_end);
    auto server = aios::kernel::create_domain(46, 46, aios_pingpong_image_start, size);
    auto client = aios::kernel::create_domain(47, 47, aios_pingpong_image_start, size);
    auto server_sc = aios::kernel::create_sched_context(1, 10, 10, 0);
    auto client_sc = aios::kernel::create_sched_context(1, 10, 10, 1);
    if (!server_ep || !client_ep || !server || !client || !server_sc || !client_sc ||
        !aios::kernel::spawn(*server, *server_ep, 0, *server_sc) ||
        !aios::kernel::spawn(*client, *client_ep, 1, *client_sc)) {
        serial::write("AIOS kernel: could not create the reverse ping-pong domains\n");
        return false;
    }
    const std::uint32_t blocked = aios::kernel::run_until_idle();
    (void)t.remove(cap::kBootRootSpace, *ep);
    const auto s = aios::kernel::exit_of(46);
    const auto c = aios::kernel::exit_of(47);
    if (blocked != 0 || s.faulted || s.status != 0 || c.faulted || c.status != 0 || aios::kernel::cpu_of(46) != 0 ||
        aios::kernel::cpu_of(47) != 1) {
        return false;
    }
    serial::write("AIOS kernel: unlocked IPC wake-ups never look idle to the boot CPU\n");
    return true;
}

// Domains 48 (server) and 49 (client) play 5000 rounds of IPC ping-pong on CPU 1 while domain 50 on
// CPU 0 makes system calls (roadmap M6.16j2c3b). Every round blocks both ends. Once, from a timer
// tick, CPU 0 holds the big kernel lock for a bounded time: blocking (and CPU 1's own ticks) never
// take that lock, so CPU 1's scheduler must take the CPU back 64 times meanwhile. A hand-off that
// needed the lock would leave the count at zero.
bool run_blocking_beside_kernel_lock() noexcept {
    namespace cap = aios::kernel::cap;
    namespace serial = aios::kernel::serial;
    constexpr cap::KObject kEndpoint{.type = cap::KObjectType::Endpoint, .id = 2};  // idle after run_cross_cpu_ipc
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    auto& t = cap::tables();
    auto ep =
        t.create(cap::kBootRootSpace, kEndpoint, cap::KRights::Send | cap::KRights::Receive | cap::KRights::Delegate);
    auto server_ep = ep ? t.delegate(cap::kBootRootSpace, *ep, 48, cap::KRights::Receive) : ep;
    auto client_ep = ep ? t.delegate(cap::kBootRootSpace, *ep, 49, cap::KRights::Send) : ep;
    auto console = t.create(cap::kBootRootSpace, kConsole, cap::KRights::Write | cap::KRights::Delegate);
    auto mine = console ? t.delegate(cap::kBootRootSpace, *console, 50, cap::KRights::Write) : console;
    const auto pp_size = image_size(aios_pingpong_image_start, aios_pingpong_image_end);
    const auto bl_size = image_size(aios_beside_lock_image_start, aios_beside_lock_image_end);
    auto server = aios::kernel::create_domain(48, 48, aios_pingpong_image_start, pp_size);
    auto client = aios::kernel::create_domain(49, 49, aios_pingpong_image_start, pp_size);
    auto locked_side = aios::kernel::create_domain(50, 50, aios_beside_lock_image_start, bl_size);
    auto server_sc = aios::kernel::create_sched_context(1, 10, 10, 1);
    auto client_sc = aios::kernel::create_sched_context(1, 10, 10, 1);
    auto locked_sc = aios::kernel::create_sched_context(1, 10, 10, 0);
    aios::kernel::hold_kernel_lock_once();
    if (!server_ep || !client_ep || !mine || !server || !client || !locked_side || !server_sc || !client_sc ||
        !locked_sc || !aios::kernel::spawn(*server, *server_ep, 2, *server_sc) ||
        !aios::kernel::spawn(*client, *client_ep, 3, *client_sc) ||
        !aios::kernel::spawn(*locked_side, *mine, 1, *locked_sc) || aios::kernel::run_until_idle() != 0) {
        serial::write("AIOS kernel: could not run the blocking-beside-the-lock domains\n");
        return false;
    }
    (void)t.remove(cap::kBootRootSpace, *ep);
    (void)t.remove(cap::kBootRootSpace, *console);
    const std::uint64_t blocks = aios::kernel::handoffs_while_kernel_lock_held();
    serial::write("AIOS kernel: CPU 1 gave its CPU back ");
    serial::write_dec(blocks);
    serial::write(" times while CPU 0 held the kernel lock\n");
    for (const std::uint32_t id : {48U, 49U, 50U}) {
        const auto e = aios::kernel::exit_of(id);
        if (e.faulted || e.status != 0) {
            return false;
        }
    }
    if (aios::kernel::cpu_of(48) != 1 || aios::kernel::cpu_of(49) != 1 || aios::kernel::cpu_of(50) != 0 ||
        blocks < 64) {
        return false;
    }
    serial::write("AIOS kernel: blocking IPC hands the CPU over without the big kernel lock\n");
    return true;
}

// Physical address of the first modern virtio-blk function's configuration page (0 if none).
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::uint64_t g_virtio_blk_config = 0;
/// The ECAM configuration page of the first NVMe controller (class 01.08.02), from report_pci().
std::uint64_t g_nvme_config = 0;

// Domain 10 is the virtio-blk driver (kernel/user/virtio_blk.cpp). The kernel turns on memory
// decoding and bus mastering, finds the BAR that holds the virtio structures, and gives the domain
// only: the console, the function's configuration page (Read), one DMA page, and that BAR's pages.
bool run_virtio_blk_domain() noexcept {
    namespace cap = aios::kernel::cap;
    namespace mm = aios::kernel::mm;
    namespace serial = aios::kernel::serial;
    if (g_virtio_blk_config == 0) {
        serial::write("AIOS kernel: no virtio-blk device\n");
        return true;
    }
    auto mapped = mm::map_mmio(mm::PhysAddr{g_virtio_blk_config});
    if (!mapped) {
        return false;
    }
    auto* config = static_cast<volatile std::uint8_t*>(*mapped);
    auto* command = reinterpret_cast<volatile std::uint16_t*>(config + 4);
    *command = static_cast<std::uint16_t>(*command | 0x6U);  // memory space, bus master
    auto caps = aios::kernel::virtio::read_caps([&](std::size_t at) { return config[at]; });
    if (!caps) {
        serial::write("AIOS kernel: virtio-blk capability list unreadable\n");
        return false;
    }
    const std::uint8_t bar = caps->common.bar;
    if (bar > 5) {
        return false;
    }
    auto* bars = reinterpret_cast<volatile std::uint32_t*>(config + 0x10);
    auto bar_base = [&](std::uint8_t index) -> std::uint64_t {  // 0 for an I/O BAR
        const std::uint32_t low = bars[index];
        if ((low & 1U) != 0) {
            return 0;
        }
        std::uint64_t base = low & ~0xFULL;
        if (((low >> 1) & 3U) == 2U && index < 5) {
            base |= static_cast<std::uint64_t>(bars[index + 1]) << 32;
        }
        return base;
    };
    const std::uint64_t base = bar_base(bar);
    if (base == 0) {
        return false;  // an I/O BAR, not memory
    }
    std::uint64_t end = 0;
    for (const auto& r : {caps->common, caps->notify, caps->isr, caps->device}) {
        if (r.bar == bar && r.offset + std::uint64_t{r.length} > end) {
            end = r.offset + std::uint64_t{r.length};
        }
    }
    const std::uint64_t pages = (end + mm::kPageSize - 1) / mm::kPageSize;
    constexpr std::uint64_t kMaxBarPages = 16;
    if (pages == 0 || pages > kMaxBarPages) {
        return false;
    }

    // The device's queue interrupt goes through MSI-X entry 0 to a kernel vector that notifies
    // endpoint 3. Only the kernel can reach the MSI-X table: the driver never gets its page.
    constexpr std::uint32_t kIrqEndpoint = 3;
    auto msix = aios::kernel::pci::find_msix([&](std::size_t at) { return config[at]; });
    const std::uint64_t table_base = msix && msix->table_bar <= 5 ? bar_base(msix->table_bar) : 0;
    const std::uint64_t table_phys = table_base + (msix ? msix->table_offset : 0);
    if (table_base == 0 || !aios::kernel::pci::msix_entry0_placement_ok(table_phys, base, pages)) {
        serial::write("AIOS kernel: virtio-blk MSI-X table missing or inside the driver's pages\n");
        return false;
    }
    auto table_page = mm::map_mmio(mm::PhysAddr{table_phys & ~(mm::kPageSize - 1)});
    if (!table_page) {
        return false;
    }
    const auto vector = aios::kernel::bind_device_interrupt(kIrqEndpoint, 1);
    if (!vector) {
        return false;
    }
    auto* entry0 = reinterpret_cast<volatile std::uint32_t*>(static_cast<volatile std::uint8_t*>(*table_page) +
                                                             (table_phys & (mm::kPageSize - 1)));
    const auto e =
        aios::kernel::pci::msix_entry(static_cast<std::uint8_t>(aios::kernel::arch::lapic::local_apic_id()), *vector);
    entry0[0] = e.address_low;
    entry0[1] = e.address_high;
    entry0[2] = e.data;
    entry0[3] = e.control;
    auto* msix_control = reinterpret_cast<volatile std::uint16_t*>(config + msix->cap_offset + 2);
    *msix_control = aios::kernel::pci::msix_control_enabled(*msix_control);
    serial::write("AIOS kernel: virtio-blk MSI-X entry 0 notifies endpoint 3\n");

    constexpr cap::SpaceId kSpace = 10;
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    const auto rw = cap::KRights::Read | cap::KRights::Write;
    auto& t = cap::tables();
    // Delegated in this order, so the driver finds them at handles 0, 1, 2, 3..., then the endpoint.
    cap::CapHandle roots[5 + kMaxBarPages] = {};
    std::size_t root_count = 0;
    bool ok = true;
    auto give = [&](std::expected<cap::CapHandle, cap::CapError> root, cap::KRights rights) {
        if (!root) {
            ok = false;
            return;
        }
        if (root_count == std::size(roots)) {  // a miscount fails closed, never past the array
            (void)t.remove(cap::kBootRootSpace, *root);
            ok = false;
            return;
        }
        roots[root_count++] = *root;
        ok = ok && t.delegate(cap::kBootRootSpace, *root, kSpace, rights).has_value();
    };
    give(t.create(cap::kBootRootSpace, kConsole, cap::KRights::Write | cap::KRights::Delegate), cap::KRights::Write);
    give(aios::kernel::create_device_frame(mm::PhysAddr{g_virtio_blk_config}), cap::KRights::Read);
    auto dma = aios::kernel::create_dma_frame();
    give(dma ? std::expected<cap::CapHandle, cap::CapError>(*dma)
             : std::expected<cap::CapHandle, cap::CapError>(std::unexpected(cap::CapError::OutOfSlots)),
         rw);
    for (std::uint64_t i = 0; i < pages; ++i) {
        give(aios::kernel::create_device_frame(mm::PhysAddr{base + i * mm::kPageSize}), rw);
    }
    give(t.create(cap::kBootRootSpace, cap::KObject{.type = cap::KObjectType::Endpoint, .id = kIrqEndpoint},
                  cap::KRights::Receive | cap::KRights::Delegate),
         cap::KRights::Receive);
    // The driver serves block reads on endpoint 4 (Receive); domain 15, on CPU 1, is its client.
    constexpr std::uint32_t kServiceEndpoint = 4;
    constexpr cap::SpaceId kClientSpace = 15;
    auto service =
        t.create(cap::kBootRootSpace, cap::KObject{.type = cap::KObjectType::Endpoint, .id = kServiceEndpoint},
                 cap::KRights::Send | cap::KRights::Receive | cap::KRights::Delegate);
    give(service, cap::KRights::Receive);
    auto client_service =
        service ? t.delegate(cap::kBootRootSpace, *service, kClientSpace, cap::KRights::Send) : service;
    auto client_console = t.delegate(cap::kBootRootSpace, roots[0], kClientSpace, cap::KRights::Write);
    auto client = aios::kernel::create_domain(15, kClientSpace, aios_blkclient_image_start,
                                              image_size(aios_blkclient_image_start, aios_blkclient_image_end));
    auto client_sc = aios::kernel::create_sched_context(1, 10, 10, aios::kernel::arch::smp::cpus_online() > 1 ? 1 : 0);
    auto domain = aios::kernel::create_domain(10, kSpace, aios_virtio_blk_image_start,
                                              image_size(aios_virtio_blk_image_start, aios_virtio_blk_image_end));
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    // The deadline (5 s) stops the driver if its interrupt never comes.
    if (!ok || !domain || !sc || !client_service || !client_console || !client || !client_sc ||
        !aios::kernel::spawn(*domain, pages, bar, *sc) ||
        !aios::kernel::spawn(*client, *client_console, *client_service, *client_sc) ||
        aios::kernel::run_until_idle(aios::kernel::arch::lapic::ticks() + 5000) != 0) {
        return false;
    }
    const std::uint64_t dma_phys = dma ? t.lookup(cap::kBootRootSpace, *dma, cap::KRights::Read)->object.id : 0;
    for (std::size_t i = 0; i < root_count; ++i) {
        (void)t.remove(cap::kBootRootSpace, roots[i]);
    }
    (void)mm::frames().free(mm::PhysAddr{dma_phys});
    const auto exit = aios::kernel::exit_of(10);
    const auto client_exit = aios::kernel::exit_of(15);
    return !exit.faulted && exit.status == 0 && !client_exit.faulted && client_exit.status == 0;
}

// Provoke CPU exceptions on request so kernel-tests.sh can check the handlers.
void run_selftests(const aios::kernel::limine::BootInfo& info) noexcept {
    using aios::kernel::cmdline::has_flag;
    const char* cmdline = info.cmdline;
    if (has_flag(cmdline, "selftest-int3")) {
        asm volatile("int3");
        aios::kernel::serial::write("AIOS kernel: selftest resumed after #BP\n");
    }
    if (has_flag(cmdline, "selftest-ud2")) {
        asm volatile("ud2");
    }
    if (has_flag(cmdline, "selftest-uncaught")) {
        aios::kernel::rt::throw_uncaught();
    }
    if (has_flag(cmdline, "selftest-write-rodata")) {
        static const std::uint64_t kReadOnly = 0;  // in .rodata, which is mapped read-only
        asm volatile("movq $1, (%0)" : : "r"(&kReadOnly) : "memory");
    }
    if (has_flag(cmdline, "selftest-write-hhdm-rodata")) {
        static const std::uint64_t kReadOnly = 0;  // its HHDM alias must be read-only as well
        const std::uint64_t phys =
            reinterpret_cast<std::uint64_t>(&kReadOnly) - info.kernel_virt_base + info.kernel_phys_base;
        asm volatile("movq $1, (%0)" : : "r"(info.hhdm_offset + phys) : "memory");
    }
    if (has_flag(cmdline, "selftest-double-fault")) {
        // #BP cannot push its frame on an unmapped stack, nor can the #PF that follows: the CPU
        // raises #DF, which runs on its own IST stack and must still report.
        asm volatile("movq $0x1000, %%rsp; int3" : : : "memory");
    }
    if (has_flag(cmdline, "selftest-exec-data")) {
        static std::uint8_t ret_instruction = 0xC3;  // in .data, which is mapped no-execute
        asm volatile("call *%0" : : "r"(&ret_instruction) : "memory");
    }
    if (has_flag(cmdline, "selftest-pf")) {
        constexpr std::uint64_t kUnmapped = 0x10;  // the lower half is not mapped
        asm volatile("movq $1, (%0)" : : "r"(kUnmapped) : "memory");
    }
}

/// Reads ACPI tables straight from the HHDM, refusing ranges outside firmware memory it covers.
struct FirmwareEnv {
    [[nodiscard]] const std::byte* map(std::uint64_t phys, std::uint64_t size) const noexcept {
        return aios::kernel::mm::firmware_bytes(phys, size);
    }
};

namespace acpi = aios::kernel::acpi;

/// ECAM configuration space through uncached MMIO mappings.
struct EcamEnv {
    [[nodiscard]] const volatile std::uint32_t* config(std::uint64_t phys) const noexcept {
        auto mapped = aios::kernel::mm::map_mmio(aios::kernel::mm::PhysAddr{phys});
        return mapped ? static_cast<const volatile std::uint32_t*>(*mapped) : nullptr;
    }
};

void write_hex_digits(std::uint64_t value, int digits) noexcept {
    constexpr const char* kDigits = "0123456789abcdef";
    char buf[17] = {};
    for (int i = 0; i < digits; ++i) {
        buf[i] = kDigits[(value >> (4 * (digits - 1 - i))) & 0xFU];
    }
    aios::kernel::serial::write(buf);
}

/// Lists the PCI functions that ECAM shows. False when ACPI has an unreadable MCFG.
bool report_pci(acpi::Tables<FirmwareEnv>& tables) noexcept {
    namespace pci = aios::kernel::pci;
    namespace serial = aios::kernel::serial;
    auto mcfg = pci::read_mcfg(tables);
    if (!mcfg) {
        if (mcfg.error() == acpi::AcpiError::NotFound) {
            serial::write("AIOS kernel: no PCI Express configuration space (no MCFG)\n");
            return true;
        }
        serial::write("AIOS kernel: MCFG unreadable\n");
        return false;
    }
    EcamEnv env;
    const pci::DeviceList list = pci::enumerate(env, *mcfg);
    if (mcfg->count > 0 && mcfg->regions[0].start_bus == 0) {
        g_host_bridge_config = pci::config_address(mcfg->regions[0], 0, 0, 0);
    }
    constexpr std::uint16_t kVirtioVendor = 0x1af4;
    constexpr std::uint16_t kModernVirtioBlk = 0x1042;
    for (std::size_t i = 0; i < list.count && g_virtio_blk_config == 0; ++i) {
        const pci::Device& d = list.devices[i];
        for (std::size_t r = 0; r < mcfg->count; ++r) {
            const pci::EcamRegion& region = mcfg->regions[r];
            if (d.vendor == kVirtioVendor && d.device_id == kModernVirtioBlk && region.segment == d.segment &&
                d.bus >= region.start_bus && d.bus <= region.end_bus) {
                g_virtio_blk_config = pci::config_address(region, d.bus, d.device, d.function);
            }
        }
    }
    for (std::size_t i = 0; i < list.count && g_nvme_config == 0; ++i) {
        const pci::Device& d = list.devices[i];
        for (std::size_t r = 0; r < mcfg->count; ++r) {
            const pci::EcamRegion& region = mcfg->regions[r];
            if (d.class_code == 0x01 && d.subclass == 0x08 && d.prog_if == 0x02 && region.segment == d.segment &&
                d.bus >= region.start_bus && d.bus <= region.end_bus) {
                g_nvme_config = pci::config_address(region, d.bus, d.device, d.function);
            }
        }
    }
    for (std::size_t i = 0; i < list.count; ++i) {
        const pci::Device& d = list.devices[i];
        serial::write("AIOS kernel: PCI ");
        write_hex_digits(d.segment, 4);
        serial::write(":");
        write_hex_digits(d.bus, 2);
        serial::write(":");
        write_hex_digits(d.device, 2);
        serial::write(".");
        write_hex_digits(d.function, 1);
        serial::write(" ");
        write_hex_digits(d.vendor, 4);
        serial::write(":");
        write_hex_digits(d.device_id, 4);
        serial::write(" class ");
        write_hex_digits(d.class_code, 2);
        serial::write(".");
        write_hex_digits(d.subclass, 2);
        serial::write(".");
        write_hex_digits(d.prog_if, 2);
        serial::write("\n");
    }
    serial::write("AIOS kernel: PCI: ");
    serial::write_dec(list.count + list.dropped);
    serial::write(" functions\n");
    return true;
}

/// How to power the machine off, from report_acpi(); unset when ACPI gave no usable \_S5.
std::optional<acpi::PowerOff> g_power_off;

/// ACPI soft power-off (S5). Enters ACPI mode first when the firmware left the machine in legacy
/// mode. Returns only if the machine is still running afterwards.
void acpi_power_off() noexcept {
    namespace serial = aios::kernel::serial;
    namespace arch = aios::kernel::arch;
    if (!g_power_off) {
        serial::write("AIOS kernel: no ACPI S5 power-off on this machine\n");
        return;
    }
    struct Ports {
        std::uint16_t inw(std::uint16_t port) const noexcept { return arch::inw(port); }
        void outw(std::uint16_t port, std::uint16_t v) noexcept { arch::outw(port, v); }
        void outb(std::uint16_t port, std::uint8_t v) noexcept { arch::outb(port, v); }
        void pause() noexcept { asm volatile("pause"); }
    } ports;
    serial::write("AIOS kernel: powering off through ACPI S5\n");
    asm volatile("cli");
    if (acpi::power_off(*g_power_off, ports) == acpi::PowerOffResult::NotInAcpiMode) {
        serial::write("AIOS kernel: ACPI mode could not be entered, so nothing was written to PM1 control\n");
        return;
    }
    for (int i = 0; i < 100'000'000; ++i) {
        asm volatile("pause");
    }
    serial::write("AIOS kernel: the machine is still on after ACPI S5\n");
}

/// The FADT's reset register, from report_acpi(); unset when there is none.
std::optional<acpi::ResetRegister> g_reset;

/// Resets the machine: the ACPI reset register, then the keyboard controller (only the controller
/// when `controller_only`). Returns only if the machine is still running afterwards.
void acpi_reboot(bool controller_only) noexcept {
    namespace serial = aios::kernel::serial;
    namespace arch = aios::kernel::arch;
    struct Ports {
        std::uint8_t inb(std::uint16_t port) const noexcept { return arch::inb(port); }
        void outb(std::uint16_t port, std::uint8_t v) noexcept { arch::outb(port, v); }
        void pause() noexcept { asm volatile("pause"); }
        void falling_back() noexcept {
            serial::write(
                "AIOS kernel: the ACPI reset register did not reset the machine, trying the "
                "keyboard controller\n");
        }
        bool write_memory(std::uint64_t address, std::uint8_t v) noexcept {
            namespace mm = aios::kernel::mm;
            auto page = mm::map_mmio(mm::PhysAddr{address & ~std::uint64_t{mm::kPageSize - 1}});
            if (!page) {
                return false;
            }
            auto* reg = static_cast<volatile std::uint8_t*>(*page) + (address & (mm::kPageSize - 1));
            *reg = v;
            return true;
        }
    } ports;
    serial::write(g_reset && !controller_only ? "AIOS kernel: rebooting through the ACPI reset register\n"
                                              : "AIOS kernel: rebooting through the keyboard controller\n");
    asm volatile("cli");
    acpi::reboot(controller_only ? std::nullopt : g_reset, ports);
    serial::write("AIOS kernel: the machine is still running after the reset\n");
}

/// The TSC when report_rtc() read the RTC: the monotonic clock's origin, so that the wall time it
/// adds is the RTC's at that same moment.
std::uint64_t g_rtc_tsc = 0;

/// Prints the CMOS real-time clock as a UTC date and time, and as Unix seconds, which it returns.
std::optional<std::int64_t> report_rtc() noexcept {
    namespace serial = aios::kernel::serial;
    namespace arch = aios::kernel::arch;
    struct Ports {
        std::uint8_t inb(std::uint16_t port) const noexcept { return arch::inb(port); }
        void outb(std::uint16_t port, std::uint8_t v) noexcept { arch::outb(port, v); }
        void pause() noexcept { asm volatile("pause"); }
    } ports;
    const auto now = aios::kernel::time::read_rtc(ports);
    g_rtc_tsc = __builtin_ia32_rdtsc();  // before any logging, so the clock's origin matches the RTC
    if (!now) {
        serial::write("AIOS kernel: RTC unreadable\n");
        return std::nullopt;
    }
    auto two = [](unsigned v) {
        const char digits[3] = {static_cast<char>('0' + v / 10 % 10), static_cast<char>('0' + v % 10), '\0'};
        aios::kernel::serial::write(digits);
    };
    serial::write("AIOS kernel: RTC wall clock ");
    serial::write_dec(now->year);
    serial::write("-");
    two(now->month);
    serial::write("-");
    two(now->day);
    serial::write(" ");
    two(now->hour);
    serial::write(":");
    two(now->minute);
    serial::write(":");
    two(now->second);
    serial::write(" UTC, Unix time ");
    const std::int64_t seconds = aios::kernel::time::unix_seconds(*now);
    serial::write_dec(static_cast<std::uint64_t>(seconds));
    serial::write("\n");
    return seconds;
}

/// The TSC frequency in Hz, from report_tsc(); 0 when calibration failed.
std::uint64_t g_tsc_hz = 0;

/// Calibrates the TSC against PIT channel 2 and prints its frequency and whether it is invariant.
void report_tsc() noexcept {
    namespace serial = aios::kernel::serial;
    namespace arch = aios::kernel::arch;
    struct Ports {
        std::uint8_t inb(std::uint16_t port) const noexcept { return arch::inb(port); }
        void outb(std::uint16_t port, std::uint8_t v) noexcept { arch::outb(port, v); }
        // lfence on both sides keeps the read between the port accesses around it.
        std::uint64_t rdtsc() const noexcept {
            asm volatile("lfence" ::: "memory");
            const std::uint64_t t = __builtin_ia32_rdtsc();
            asm volatile("lfence" ::: "memory");
            return t;
        }
        void pause() noexcept { asm volatile("pause"); }
    } ports;
    std::uint32_t eax = 0x80000000;
    std::uint32_t ebx = 0;
    std::uint32_t ecx = 0;
    std::uint32_t edx = 0;
    asm volatile("cpuid" : "+a"(eax), "=b"(ebx), "+c"(ecx), "=d"(edx));
    bool invariant = false;
    if (eax >= 0x80000007) {
        eax = 0x80000007;
        ecx = 0;
        asm volatile("cpuid" : "+a"(eax), "=b"(ebx), "+c"(ecx), "=d"(edx));
        invariant = aios::kernel::time::invariant_tsc(edx);
    }
    const auto hz = aios::kernel::time::calibrate_tsc(ports);
    if (!hz) {
        serial::write(hz.error() == aios::kernel::time::TscError::Timeout
                          ? "AIOS kernel: TSC calibration timed out\n"
                          : "AIOS kernel: TSC calibration unstable, no countdown was bracketed tightly\n");
        return;
    }
    g_tsc_hz = *hz;
    serial::write("AIOS kernel: TSC calibrated at ");
    serial::write_dec(*hz / 1'000'000);
    serial::write(invariant ? " MHz, invariant\n" : " MHz, not invariant\n");
}

/// The MADT, from report_acpi(); unset without ACPI.
std::optional<aios::kernel::acpi::Madt> g_madt;

/// The vector ISA IRQ 1 (the PS/2 keyboard) is routed to (roadmap M14.1b1).
constexpr std::uint8_t kKeyboardVector = 0x31;

/// Where ISA IRQ 1 goes, once route_keyboard_irq() found it: its I/O APIC's register window and
/// pin, its polarity and trigger, and the boot CPU's APIC id.
struct KeyboardIrq {
    volatile std::uint32_t* window = nullptr;
    std::uint32_t pin = 0;
    aios::kernel::arch::ioapic::Route route;
    std::uint8_t apic_id = 0;
};
std::optional<KeyboardIrq> g_keyboard_irq;

/// Points IRQ 1's redirection entry at `vector`, masked or not. False before route_keyboard_irq().
bool program_keyboard_irq(std::uint8_t vector, bool masked) noexcept {
    namespace ioapic = aios::kernel::arch::ioapic;
    if (!g_keyboard_irq) {
        return false;
    }
    struct Regs {
        volatile std::uint32_t* base;
        void select(std::uint8_t reg) noexcept { base[0] = reg; }
        [[nodiscard]] std::uint32_t read() const noexcept { return base[4]; }  // IOWIN at +0x10
        void write(std::uint32_t v) noexcept { base[4] = v; }
    } regs{g_keyboard_irq->window};
    return ioapic::program(regs, g_keyboard_irq->pin,
                           ioapic::redirection_entry(vector, g_keyboard_irq->apic_id, g_keyboard_irq->route, masked));
}

/// Routes ISA IRQ 1 through its I/O APIC to kKeyboardVector on the boot CPU, masked until a
/// keyboard driver domain takes it (run_keyboard_domain), and prints where it went.
void route_keyboard_irq(const aios::kernel::acpi::Madt& madt) noexcept {
    namespace serial = aios::kernel::serial;
    namespace ioapic = aios::kernel::arch::ioapic;
    const auto route = ioapic::isa_route(madt, 1);
    const auto pin = ioapic::io_apic_for(madt, route.gsi);
    auto window =
        pin ? aios::kernel::mm::map_mmio(aios::kernel::mm::PhysAddr{madt.io_apics[pin->index].address})
            : std::expected<void*, aios::kernel::mm::MmError>(std::unexpected(aios::kernel::mm::MmError::OutOfMemory));
    if (!window) {
        serial::write("AIOS kernel: no I/O APIC for the keyboard's IRQ 1\n");
        return;
    }
    // The local APIC is not mapped yet: CPUID leaf 1 gives this CPU's initial APIC id.
    std::uint32_t eax = 1;
    std::uint32_t ebx = 0;
    std::uint32_t ecx = 0;
    std::uint32_t edx = 0;
    asm volatile("cpuid" : "+a"(eax), "=b"(ebx), "+c"(ecx), "=d"(edx));
    g_keyboard_irq = KeyboardIrq{.window = static_cast<volatile std::uint32_t*>(*window),
                                 .pin = pin->pin,
                                 .route = route,
                                 .apic_id = static_cast<std::uint8_t>(ebx >> 24U)};
    if (!program_keyboard_irq(kKeyboardVector, true)) {
        g_keyboard_irq.reset();
        serial::write("AIOS kernel: the keyboard's I/O APIC pin does not exist\n");
        return;
    }
    serial::write("AIOS kernel: ISA IRQ 1 routed to I/O APIC ");
    serial::write_dec(madt.io_apics[pin->index].id);
    serial::write(" pin ");
    serial::write_dec(pin->pin);
    serial::write(", vector 0x31, masked\n");
}

/// BAR0 of the first NVMe controller and how many of its pages reach the doorbells of I/O queue 1,
/// from identify_nvme(); 0 when there is none or bring-up failed.
std::uint64_t g_nvme_bar = 0;
std::uint64_t g_nvme_bar_pages = 0;

/// BAR0 of the NVMe controller through the kernel's uncached mapping, bounded by `limit`.
struct NvmeRegs {
    volatile std::uint8_t* bar;
    std::uint64_t limit;
    std::uint32_t read32(std::size_t off) const noexcept {
        return off + 4 <= limit ? *reinterpret_cast<volatile std::uint32_t*>(bar + off) : 0xFFFF'FFFFU;
    }
    void write32(std::size_t off, std::uint32_t v) const noexcept {
        if (off + 4 <= limit) {
            *reinterpret_cast<volatile std::uint32_t*>(bar + off) = v;
        }
    }
    std::uint64_t read64(std::size_t off) const noexcept {
        return *reinterpret_cast<volatile std::uint64_t*>(bar + off);
    }
    void write64(std::size_t off, std::uint64_t v) const noexcept {
        *reinterpret_cast<volatile std::uint64_t*>(bar + off) = v;
    }
    static void wait_ms() noexcept {
        // Without a calibrated TSC, assume 3 GHz: waits only get longer on slower machines.
        const std::uint64_t cycles = g_tsc_hz != 0 ? g_tsc_hz / 1000 : 3'000'000;
        const std::uint64_t start = __builtin_ia32_rdtsc();
        while (__builtin_ia32_rdtsc() - start < cycles) {
            asm volatile("pause");
        }
    }
};

/// Roadmap M14.4b: resets the first NVMe controller, enables it with a one-page admin queue, reads
/// its Identify Controller page and prints the model number, then disables it again so its memory
/// can be freed. M14.4c hands the controller to a driver domain instead.
bool identify_nvme() noexcept {
    namespace mm = aios::kernel::mm;
    namespace nvme = aios::kernel::nvme;
    namespace serial = aios::kernel::serial;
    if (g_nvme_config == 0) {
        serial::write("AIOS kernel: no NVMe controller\n");
        return true;
    }
    auto config_page = mm::map_mmio(mm::PhysAddr{g_nvme_config});
    if (!config_page) {
        return false;
    }
    auto* config = static_cast<volatile std::uint8_t*>(*config_page);
    auto* command = reinterpret_cast<volatile std::uint16_t*>(config + 4);
    auto* bars = reinterpret_cast<volatile std::uint32_t*>(config + 0x10);
    const std::uint32_t low = bars[0];
    if ((low & 1U) != 0) {
        serial::write("AIOS kernel: NVMe BAR0 is not memory\n");
        return false;
    }
    std::uint64_t base = low & ~0xFULL;
    if (((low >> 1) & 3U) == 2U) {
        base |= static_cast<std::uint64_t>(bars[1]) << 32;
    }
    if (base == 0 || base % mm::kPageSize != 0) {
        return false;
    }
    *command = static_cast<std::uint16_t>(*command | 0x6U);  // memory space, bus master

    // Registers and the admin doorbells: page 0 holds CAP, which says where the doorbells are.
    constexpr std::uint64_t kMaxPages = 16;
    std::uint64_t pages = 1;
    auto map_pages = [&](std::uint64_t from, std::uint64_t to) {
        for (std::uint64_t p = from; p < to; ++p) {
            if (!mm::map_mmio(mm::PhysAddr{base + p * mm::kPageSize})) {
                return false;
            }
        }
        return true;
    };
    if (!map_pages(0, pages)) {
        return false;
    }
    auto* bar = static_cast<volatile std::uint8_t*>(mm::phys_to_virt(mm::PhysAddr{base}));
    const nvme::Capabilities caps =
        nvme::decode_capabilities(*reinterpret_cast<volatile std::uint64_t*>(bar + nvme::kRegCapabilities));
    // Up to the doorbells of I/O queue 1, which the driver domain (M14.4c2) uses.
    pages = (nvme::completion_doorbell(caps, 1) + 4 + mm::kPageSize - 1) / mm::kPageSize;
    if (pages > kMaxPages || !map_pages(1, pages)) {
        serial::write("AIOS kernel: NVMe doorbells out of reach\n");
        return false;
    }
    const std::uint64_t limit = pages * mm::kPageSize;
    NvmeRegs regs{.bar = bar, .limit = limit};

    // Three zeroed frames: admin submission ring, admin completion ring, Identify page.
    std::array<mm::PhysAddr, 3> frames{};
    std::size_t got = 0;
    for (; got < frames.size(); ++got) {
        auto f = mm::frames().allocate();
        if (!f) {
            break;
        }
        frames[got] = *f;
        auto* bytes = static_cast<std::uint8_t*>(mm::phys_to_virt(*f));
        for (std::uint64_t i = 0; i < mm::kPageSize; ++i) {
            bytes[i] = 0;
        }
    }
    auto release = [&] {
        for (std::size_t i = 0; i < got; ++i) {
            (void)mm::frames().free(frames[i]);
        }
    };
    if (got != frames.size()) {
        release();
        return false;
    }
    constexpr std::size_t kEntries = 16;
    nvme::AdminMemory memory{.submission = {static_cast<nvme::Command*>(mm::phys_to_virt(frames[0])), kEntries},
                             .completion = {static_cast<nvme::Completion*>(mm::phys_to_virt(frames[1])), kEntries},
                             .submission_phys = frames[0].value,
                             .completion_phys = frames[1].value};
    auto admin = nvme::AdminQueue<NvmeRegs>::enable(regs, memory);
    bool ok = false;
    if (!admin) {
        serial::write("AIOS kernel: NVMe enable failed (");
        serial::write_dec(static_cast<std::uint64_t>(admin.error()));
        serial::write(")\n");
    } else if (auto done = admin->run(nvme::identify(0, nvme::kIdentifyController, 0, frames[2].value)); !done) {
        serial::write("AIOS kernel: NVMe identify failed (");
        serial::write_dec(static_cast<std::uint64_t>(done.error()));
        serial::write(")\n");
    } else {
        const auto page =
            std::span<const std::byte, 4096>(static_cast<const std::byte*>(mm::phys_to_virt(frames[2])), 4096);
        serial::write("AIOS kernel: NVMe controller \"");
        serial::write(nvme::model_number(page).text.data());
        serial::write("\", ");
        serial::write_dec(caps.max_queue_entries);
        serial::write(" queue entries, doorbell stride ");
        serial::write_dec(caps.doorbell_stride);
        serial::write("\n");
        ok = true;
    }
    // The controller must stop reading the rings before their frames go back to the allocator.
    if (!nvme::disable(regs, caps)) {
        serial::write("AIOS kernel: NVMe controller did not stop; its frames stay allocated\n");
        return false;
    }
    release();
    if (ok) {
        g_nvme_bar = base;
        g_nvme_bar_pages = pages;
    }
    return ok;
}

// Domain 54 is the NVMe driver (kernel/user/nvme.cpp, roadmap M14.4c2). It gets the console,
// five DMA pages, BAR0 as far as I/O queue 1's doorbells and its service endpoint, never the MSI-X
// table: the kernel refuses to start it if the table sits in those pages. The kernel aims MSI-X
// entry 0 at endpoint 17, on which the driver waits for I/O completions (M14.4c3b). Domain 55
// (kernel/user/nvme_client.cpp) reads through it over the block protocol (M14.4c3a).
bool run_nvme_domain(const char* cmdline) noexcept {
    namespace cap = aios::kernel::cap;
    namespace mm = aios::kernel::mm;
    namespace nvme = aios::kernel::nvme;
    namespace serial = aios::kernel::serial;
    // The client checks the test image's contents, so both run only when boot/kernel-tests.sh asks.
    if (g_nvme_bar == 0 || !aios::kernel::cmdline::has_flag(cmdline, "nvme-test")) {
        return true;
    }
    auto* config = static_cast<volatile std::uint8_t*>(mm::phys_to_virt(mm::PhysAddr{g_nvme_config}));
    // I/O completions raise MSI-X entry 0, which the kernel aims at a vector that notifies endpoint
    // 17 (M14.4c3b). Only the kernel writes the table: it must lie outside the driver's pages.
    constexpr std::uint32_t kIrqEndpoint = 17;
    auto msix = aios::kernel::pci::find_msix([&](std::size_t at) { return config[at]; });
    if (!msix || msix->table_bar != 0 ||
        !aios::kernel::pci::msix_entry0_placement_ok(g_nvme_bar + msix->table_offset, g_nvme_bar, g_nvme_bar_pages)) {
        serial::write("AIOS kernel: NVMe MSI-X table missing, not in BAR0, or inside the driver's pages\n");
        return false;
    }
    const std::uint64_t table_phys = g_nvme_bar + msix->table_offset;
    auto table_page = mm::map_mmio(mm::PhysAddr{table_phys & ~(mm::kPageSize - 1)});
    const auto vector = table_page ? aios::kernel::bind_device_interrupt(kIrqEndpoint, 1) : std::nullopt;
    if (!vector) {
        serial::write("AIOS kernel: no interrupt vector for the NVMe driver\n");
        return false;
    }
    auto* entry0 = reinterpret_cast<volatile std::uint32_t*>(static_cast<volatile std::uint8_t*>(*table_page) +
                                                             (table_phys & (mm::kPageSize - 1)));
    auto* msix_control = reinterpret_cast<volatile std::uint16_t*>(config + msix->cap_offset + 2);
    const auto e =
        aios::kernel::pci::msix_entry(static_cast<std::uint8_t>(aios::kernel::arch::lapic::local_apic_id()), *vector);
    entry0[0] = e.address_low;
    entry0[1] = e.address_high;
    entry0[2] = e.data;
    // `nvme-msix-masked` (a negative test) leaves the entry masked: no completion interrupt arrives.
    entry0[3] = aios::kernel::cmdline::has_flag(cmdline, "nvme-msix-masked") ? 1U : e.control;
    *msix_control = aios::kernel::pci::msix_control_enabled(*msix_control);
    constexpr cap::SpaceId kSpace = 54;
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    constexpr std::size_t kDmaPages = 5;
    constexpr std::uint64_t kMaxBarPages = 16;
    const auto rw = cap::KRights::Read | cap::KRights::Write;
    auto& t = cap::tables();
    cap::CapHandle roots[3 + kDmaPages + kMaxBarPages] = {};
    cap::CapHandle dma[kDmaPages] = {};
    std::size_t root_count = 0;
    std::size_t dma_count = 0;
    bool ok = true;
    auto give = [&](std::expected<cap::CapHandle, cap::CapError> root, cap::KRights rights) {
        if (!root) {
            ok = false;
            return;
        }
        if (root_count == std::size(roots)) {  // a miscount fails closed, never past the array
            (void)t.remove(cap::kBootRootSpace, *root);
            ok = false;
            return;
        }
        roots[root_count++] = *root;
        ok = ok && t.delegate(cap::kBootRootSpace, *root, kSpace, rights).has_value();
    };
    give(t.create(cap::kBootRootSpace, kConsole, cap::KRights::Write | cap::KRights::Delegate), cap::KRights::Write);
    for (std::size_t i = 0; i < kDmaPages; ++i) {
        auto frame = aios::kernel::create_dma_frame();
        if (frame) {
            dma[dma_count++] = *frame;
        }
        give(frame ? std::expected<cap::CapHandle, cap::CapError>(*frame)
                   : std::expected<cap::CapHandle, cap::CapError>(std::unexpected(cap::CapError::OutOfSlots)),
             rw);
    }
    for (std::uint64_t i = 0; i < g_nvme_bar_pages && i < kMaxBarPages; ++i) {
        give(aios::kernel::create_device_frame(mm::PhysAddr{g_nvme_bar + i * mm::kPageSize}), rw);
    }
    // The driver serves sector reads on endpoint 16 (Receive); domain 55, on CPU 1, is its client.
    constexpr std::uint32_t kServiceEndpoint = 16;
    constexpr cap::SpaceId kClientSpace = 55;
    auto service =
        t.create(cap::kBootRootSpace, cap::KObject{.type = cap::KObjectType::Endpoint, .id = kServiceEndpoint},
                 cap::KRights::Send | cap::KRights::Receive | cap::KRights::Delegate);
    give(service, cap::KRights::Receive);
    // Send too, for the driver's own timeouts on it (roadmap M14.9c); only this driver holds it.
    give(t.create(cap::kBootRootSpace, cap::KObject{.type = cap::KObjectType::Endpoint, .id = kIrqEndpoint},
                  cap::KRights::Send | cap::KRights::Receive | cap::KRights::Delegate),
         cap::KRights::Send | cap::KRights::Receive);
    auto client_service =
        service ? t.delegate(cap::kBootRootSpace, *service, kClientSpace, cap::KRights::Send) : service;
    auto client_console = t.delegate(cap::kBootRootSpace, roots[0], kClientSpace, cap::KRights::Write);
    auto client = aios::kernel::create_domain(55, kClientSpace, aios_nvme_client_image_start,
                                              image_size(aios_nvme_client_image_start, aios_nvme_client_image_end));
    auto client_sc = aios::kernel::create_sched_context(1, 10, 10, aios::kernel::arch::smp::cpus_online() > 1 ? 1 : 0);
    auto domain = aios::kernel::create_domain(54, kSpace, aios_nvme_image_start,
                                              image_size(aios_nvme_image_start, aios_nvme_image_end));
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    // The deadline (5 s) stops the driver if the controller never answers.
    const bool ran = ok && g_nvme_bar_pages <= kMaxBarPages && domain && sc && client_service && client_console &&
                     client && client_sc && aios::kernel::spawn(*domain, g_nvme_bar_pages, 0, *sc) &&
                     aios::kernel::spawn(*client, *client_console, *client_service, *client_sc) &&
                     aios::kernel::run_until_idle(aios::kernel::arch::lapic::ticks() + 5000) == 0;
    // Whatever the domain did, the controller must be stopped before its DMA pages are freed.
    NvmeRegs regs{.bar = static_cast<volatile std::uint8_t*>(mm::phys_to_virt(mm::PhysAddr{g_nvme_bar})),
                  .limit = g_nvme_bar_pages * mm::kPageSize};
    const nvme::Capabilities caps = nvme::decode_capabilities(regs.read64(nvme::kRegCapabilities));
    const bool stopped = nvme::disable(regs, caps).has_value();
    entry0[3] = 1;  // masked, and MSI-X off again until a driver needs it
    *msix_control = static_cast<std::uint16_t>(*msix_control & ~0x8000U);
    std::uint64_t dma_phys[kDmaPages] = {};
    for (std::size_t i = 0; i < dma_count; ++i) {
        dma_phys[i] = t.lookup(cap::kBootRootSpace, dma[i], cap::KRights::Read)->object.id;
    }
    for (std::size_t i = 0; i < root_count; ++i) {
        (void)t.remove(cap::kBootRootSpace, roots[i]);
    }
    for (auto* s_ctx : {&sc, &client_sc}) {
        if (*s_ctx) {
            (void)t.remove(cap::kBootRootSpace, **s_ctx);
        }
    }
    if (!stopped) {
        serial::write("AIOS kernel: NVMe controller did not stop; its frames stay allocated\n");
        return false;
    }
    for (std::size_t i = 0; i < dma_count; ++i) {
        (void)mm::frames().free(mm::PhysAddr{dma_phys[i]});
    }
    const auto exit = aios::kernel::exit_of(54);
    const auto client_exit = aios::kernel::exit_of(55);
    if (!ran || exit.faulted || exit.status != 0 || client_exit.faulted || client_exit.status != 0) {
        serial::write("AIOS kernel: the NVMe driver domain did not finish serving its client\n");
        return false;
    }
    // A completion already posted when the driver looks needs no wait, so success alone does not
    // show that MSI-X works: the kernel's own count of interrupts on the vector must too, and the
    // driver exits 0 only after it woke on at least one notification (kernel/user/nvme.cpp).
    const std::uint64_t interrupts = aios::kernel::device_interrupt_count(*vector);
    if (interrupts == 0) {
        serial::write("AIOS kernel: the NVMe driver domain finished without a single MSI-X interrupt\n");
        return false;
    }
    serial::write("AIOS kernel: NVMe MSI-X interrupts delivered to endpoint 17: ");
    serial::write_dec(interrupts);
    serial::write("\n");
    serial::write("AIOS kernel: the NVMe driver domain served a client, woken by MSI-X\n");
    return true;
}

// With the `keyboard` flag, domain 53 drives the PS/2 keyboard (roadmap M14.1b2b, kernel/user/
// keyboard.cpp) through its two port capabilities, woken through endpoint 15 on IRQ 1, which is
// unmasked only while it runs. It exits once it has read a line (QEMU types one: boot/sendkeys.py).
bool run_keyboard_domain(const char* cmdline) noexcept {
    namespace cap = aios::kernel::cap;
    namespace serial = aios::kernel::serial;
    if (!aios::kernel::cmdline::has_flag(cmdline, "keyboard")) {
        return true;
    }
    constexpr cap::SpaceId kSpace = 53;
    constexpr std::uint32_t kEndpoint = 15;
    constexpr auto kAll = cap::KRights::Read | cap::KRights::Write | cap::KRights::Delegate;
    constexpr auto kRw = cap::KRights::Read | cap::KRights::Write;
    const auto vector = aios::kernel::bind_device_interrupt(kEndpoint, 1);
    if (!vector) {
        serial::write("AIOS kernel: IRQ 1 could not be given to the keyboard domain\n");
        return false;
    }
    auto& t = cap::tables();
    auto console = t.create(cap::kBootRootSpace, {.type = cap::KObjectType::IoPort, .id = 0x3F8}, kAll);
    auto data = t.create(cap::kBootRootSpace, {.type = cap::KObjectType::IoPort, .id = 0x60}, kAll);
    auto command = t.create(cap::kBootRootSpace, {.type = cap::KObjectType::IoPort, .id = 0x64}, kAll);
    auto irq = t.create(cap::kBootRootSpace, {.type = cap::KObjectType::Endpoint, .id = kEndpoint},
                        cap::KRights::Receive | cap::KRights::Delegate);
    if (!console || !data || !command || !irq ||
        !t.delegate(cap::kBootRootSpace, *console, kSpace, cap::KRights::Write) ||
        !t.delegate(cap::kBootRootSpace, *data, kSpace, kRw) ||
        !t.delegate(cap::kBootRootSpace, *command, kSpace, kRw) ||
        !t.delegate(cap::kBootRootSpace, *irq, kSpace, cap::KRights::Receive)) {
        for (const auto& handle : {console, data, command, irq}) {
            if (handle) {
                (void)t.remove(cap::kBootRootSpace, *handle);
            }
        }
        return false;
    }
    // IRQ 1 stays masked until every capability the driver needs exists.
    if (!program_keyboard_irq(*vector, false)) {
        serial::write("AIOS kernel: IRQ 1 could not be given to the keyboard domain\n");
        for (const auto handle : {*console, *data, *command, *irq}) {
            (void)t.remove(cap::kBootRootSpace, handle);
        }
        return false;
    }
    auto domain = aios::kernel::create_domain(53, kSpace, aios_keyboard_image_start,
                                              image_size(aios_keyboard_image_start, aios_keyboard_image_end));
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    const bool ran = domain && sc && aios::kernel::spawn(*domain, 0, 0, *sc) && aios::kernel::run_until_idle() == 0;
    (void)program_keyboard_irq(kKeyboardVector, true);
    for (const auto handle : {*console, *data, *command, *irq}) {
        (void)t.remove(cap::kBootRootSpace, handle);
    }
    if (sc) {
        (void)t.remove(cap::kBootRootSpace, *sc);
    }
    const auto ended = aios::kernel::exit_of(53);
    if (!ran || ended.faulted || ended.status != 0) {
        serial::write("AIOS kernel: the keyboard domain failed step ");
        serial::write_dec(ended.status);
        serial::write("\n");
        return false;
    }
    serial::write("AIOS kernel: the keyboard domain read a line typed on IRQ 1\n");
    return true;
}

/// Prints what the MADT says about the machine. False when ACPI is present but unreadable.
bool report_acpi(const aios::kernel::limine::BootInfo& info) noexcept {
    namespace serial = aios::kernel::serial;
    if (info.rsdp_phys == 0) {
        serial::write("AIOS kernel: no ACPI tables\n");
        return true;
    }
    auto tables = acpi::Tables<FirmwareEnv>::open(FirmwareEnv{}, info.rsdp_phys);
    auto madt = tables ? tables->madt() : std::expected<acpi::Madt, acpi::AcpiError>(std::unexpected(tables.error()));
    if (!madt) {
        serial::write("AIOS kernel: ACPI tables unreadable, error ");
        serial::write_dec(static_cast<std::uint64_t>(madt.error()));
        serial::write("\n");
        return false;
    }
    if (auto plan = acpi::power_off_plan(*tables); plan) {
        g_power_off = *plan;
        serial::write("AIOS kernel: ACPI S5: PM1a control at port 0x");
        write_hex_digits(plan->pm1a_control, 4);
        serial::write(", sleep type ");
        serial::write_dec(plan->sleep_type_a);
        serial::write("\n");
    } else {
        serial::write("AIOS kernel: no ACPI S5 power-off, error ");
        serial::write_dec(static_cast<std::uint64_t>(plan.error()));
        serial::write("\n");
    }
    if (auto reset = acpi::read_reset_register(*tables); reset && *reset) {
        g_reset = **reset;
        serial::write(g_reset->space == acpi::kSystemIo ? "AIOS kernel: ACPI reset register: I/O port 0x"
                                                        : "AIOS kernel: ACPI reset register: memory at 0x");
        write_hex_digits(g_reset->address, g_reset->space == acpi::kSystemIo ? 4 : 16);
        serial::write(", value 0x");
        write_hex_digits(g_reset->value, 2);
        serial::write("\n");
    } else {
        serial::write("AIOS kernel: no ACPI reset register\n");
    }
    serial::write("AIOS kernel: ACPI MADT: ");
    serial::write_dec(madt->cpu_count);
    serial::write(" CPUs, ");
    serial::write_dec(madt->io_apic_count);
    serial::write(" I/O APICs");
    if (madt->io_apic_count > 0) {
        serial::write(", first at ");
        serial::write_hex(madt->io_apics[0].address);
    }
    serial::write(", local APIC at ");
    serial::write_hex(madt->lapic_address);
    serial::write("\n");
    g_madt = *madt;
    return report_pci(*tables);
}

// Each application processor starts its own LAPIC timer after the lock check. Wait until every one
// has taken 10 interrupts, then check that the kernel's clock counted the boot CPU's ticks only.
bool check_cpu_timers(std::uint32_t online) noexcept {
    namespace serial = aios::kernel::serial;
    namespace lapic = aios::kernel::arch::lapic;
    constexpr std::uint64_t kWanted = 10;
    const auto all_ticking = [online] {
        for (std::uint32_t cpu = 1; cpu < online; ++cpu) {
            if (lapic::cpu_ticks(cpu) < kWanted) {
                return false;
            }
        }
        return true;
    };
    const std::uint64_t deadline = lapic::ticks() + 1000;
    aios::kernel::arch::enable_interrupts();
    while (!all_ticking() && lapic::ticks() < deadline) {
        asm volatile("hlt");
    }
    aios::kernel::arch::disable_interrupts();
    if (!all_ticking() || lapic::ticks() != lapic::cpu_ticks(0)) {
        serial::write("AIOS kernel: SMP: per-CPU timer check failed\n");
        return false;
    }
    serial::write("AIOS kernel: SMP: LAPIC timer ticking on ");
    serial::write_dec(online);
    serial::write(" CPUs, the clock counts the boot CPU only\n");
    return true;
}

// Releases the application processors and waits up to a second (in timer ticks) for each to report.
bool bring_up_cpus(const aios::kernel::limine::BootInfo& info) noexcept {
    namespace serial = aios::kernel::serial;
    namespace smp = aios::kernel::arch::smp;
    namespace lapic = aios::kernel::arch::lapic;
    const smp::StartReport report = smp::start_application_processors(info);
    if (report.refused) {
        serial::write("AIOS kernel: SMP: inconsistent MP response, application processors left parked\n");
        return false;
    }
    const std::uint32_t expected = report.started + 1;
    const std::uint64_t deadline = lapic::ticks() + 1000;
    aios::kernel::arch::enable_interrupts();
    while (smp::cpus_online() < expected && lapic::ticks() < deadline) {
        asm volatile("hlt");
    }
    aios::kernel::arch::disable_interrupts();
    const std::uint32_t online = smp::cpus_online();
    serial::write("AIOS kernel: SMP: ");
    serial::write_dec(online);
    serial::write(" of ");
    serial::write_dec(report.listed == 0 ? 1 : report.listed);
    serial::write(" CPUs online\n");
    if (online != expected) {
        return false;
    }

    // Every processor adds to one plain counter under a shared ticket lock; a lost update shows.
    smp::start_lock_check();
    const std::uint64_t lock_deadline = lapic::ticks() + 1000;
    aios::kernel::arch::enable_interrupts();
    while (smp::lock_check_finished() < report.started && lapic::ticks() < lock_deadline) {
        asm volatile("hlt");
    }
    aios::kernel::arch::disable_interrupts();
    const std::uint64_t total = smp::lock_check_total();
    if (smp::lock_check_finished() != report.started || total != std::uint64_t{online} * smp::kLockRounds ||
        !smp::every_cpu_knew_its_index()) {
        serial::write("AIOS kernel: SMP: ticket lock check failed\n");
        return false;
    }
    serial::write("AIOS kernel: SMP: ticket lock exact across ");
    serial::write_dec(online);
    serial::write(" CPUs (");
    serial::write_dec(total);
    serial::write(" increments)\n");
    return check_cpu_timers(online);
}

std::uint64_t usable_bytes(const aios::kernel::limine::BootInfo& info) noexcept {
    std::uint64_t total = 0;
    for (std::uint64_t i = 0; i < info.memmap_count; ++i) {
        const auto* entry = info.memmap[i];
        if (entry->type == aios::kernel::limine::MemmapType::Usable) {
            total += entry->length;
        }
    }
    return total;
}

}  // namespace

// Entered by Limine in 64-bit long mode, higher half, interrupts off, on a bootloader stack.
extern "C" [[noreturn]] void kmain() {
    namespace serial = aios::kernel::serial;
    namespace limine = aios::kernel::limine;

    serial::init();
    if (!limine::base_revision_supported()) {
        serial::write("AIOS kernel: bootloader does not support Limine base revision 6\n");
        halt();
    }
    const limine::BootInfo info = limine::collect();
    if (aios::kernel::cmdline::has_flag(info.cmdline, "qemu-exit")) {
        aios::kernel::qemu::enable_exit();
    }
    if (info.hhdm_offset == 0 || info.memmap == nullptr) {
        serial::write("AIOS kernel: missing HHDM or memory map response\n");
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }

    serial::write("AIOS kernel: booted by Limine (base revision 6)\n");
    serial::write("AIOS kernel: hhdm offset ");
    serial::write_hex(info.hhdm_offset);
    serial::write("\nAIOS kernel: usable memory ");
    serial::write_dec(usable_bytes(info) / 1024);
    serial::write(" KiB in ");
    serial::write_dec(info.memmap_count);
    serial::write(" memory map entries\n");

    aios::kernel::arch::load_gdt();
    aios::kernel::arch::load_idt();
    aios::kernel::arch::init_usermode();
    serial::write("AIOS kernel: descriptor tables loaded\n");

    aios::kernel::rt::init();
    if (!aios::kernel::rt::cxx_selftest()) {
        serial::write("AIOS kernel: C++ runtime selftest failed\n");
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }
    serial::write("AIOS kernel: C++ runtime ok (throw, catch, RTTI)\n");

    namespace mm = aios::kernel::mm;
    const auto memory = mm::init(info);
    if (!memory) {
        serial::write("AIOS kernel: memory init failed\n");
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }
    serial::write("AIOS kernel: paging on, kernel page tables at ");
    serial::write_hex(memory->page_tables.value);
    serial::write(", ");
    serial::write_dec(memory->free_frames * mm::kPageSize / 1024);
    serial::write(" KiB free\n");
    if (!report_acpi(info)) {
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }
    const auto wall = report_rtc();
    report_tsc();
    // Test flags: clock-no-tsc leaves the clock unstarted, clock-no-rtc starts it without a wall time.
    const bool no_tsc = aios::kernel::cmdline::has_flag(info.cmdline, "clock-no-tsc");
    const auto clock_wall = aios::kernel::cmdline::has_flag(info.cmdline, "clock-no-rtc") ? std::nullopt : wall;
    if (!no_tsc &&
        aios::kernel::system_clock().start(clock_wall ? g_rtc_tsc : __builtin_ia32_rdtsc(), g_tsc_hz, clock_wall)) {
        serial::write("AIOS kernel: monotonic clock started for user domains\n");
        g_clock_expect = clock_wall && *clock_wall > 0 ? static_cast<std::uint64_t>(*clock_wall) : 0;
    } else {
        serial::write("AIOS kernel: no monotonic clock for user domains\n");
    }
    if (!frame_selftest()) {
        serial::write("AIOS kernel: frame allocator self-check failed\n");
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }
    serial::write("AIOS kernel: frame allocator self-check ok\n");
    if (g_madt) {
        route_keyboard_irq(*g_madt);  // needs the frame allocator for the window's page table
    }
    const bool reboot_kbc = aios::kernel::cmdline::has_flag(info.cmdline, "reboot-kbc");
    if (reboot_kbc || aios::kernel::cmdline::has_flag(info.cmdline, "reboot")) {
        acpi_reboot(reboot_kbc);
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }
    if (aios::kernel::cmdline::has_flag(info.cmdline, "acpi-poweroff")) {
        acpi_power_off();
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }

    namespace lapic = aios::kernel::arch::lapic;
    if (lapic::start_timer(0) || !lapic::start_timer(lapic::kTickHz)) {  // a zero rate must be refused
        serial::write("AIOS kernel: LAPIC timer setup failed\n");
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }
    serial::write("AIOS kernel: LAPIC timer at 1000 Hz\n");
    aios::kernel::arch::enable_interrupts();
    while (lapic::ticks() < 10) {
        asm volatile("hlt");
    }
    aios::kernel::arch::disable_interrupts();
    serial::write("AIOS kernel: 10 timer ticks observed\n");
    if (!bring_up_cpus(info)) {
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }

    if (!aios::kernel::cap::selftest()) {
        serial::write("AIOS kernel: capability tables self-check failed\n");
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }
    serial::write("AIOS kernel: capability tables ok (");
    serial::write_dec(aios::kernel::cap::kMaxCaps);
    serial::write(" slots, ");
    serial::write_dec(aios::kernel::cap::kMaxSpaces);
    serial::write(" spaces)\n");

    if (&aios_kernel_test_suite != nullptr && !aios_kernel_test_suite()) {
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }

    if (!run_keyboard_domain(info.cmdline) || !run_init_domain(info.cmdline) || !run_ipc_domains() ||
        !run_preemption_domains() || !run_deadline_domains() || !check_sched_context_slots() || !run_device_domain() ||
        !run_ports_domain() || !run_cxx_domain() || !run_stack_domains() || !run_clock_domain() ||
        !run_timeout_domain() || !run_slot_reuse() || !run_classify_domain() || !run_intent_domain() ||
        !run_complete_domain() || !identify_nvme() || !run_nvme_domain(info.cmdline) || !run_virtio_blk_domain() ||
        !run_ap_domain() || !run_cross_cpu_ipc() || !run_ipc_beside_kernel_lock() || !run_reverse_cross_cpu_ipc() ||
        !run_blocking_beside_kernel_lock()) {
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }
    run_selftests(info);

    serial::write("AIOS kernel: ready\n");
    aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Success);
    halt();
}
