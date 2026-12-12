#include <cstddef>
#include <cstdint>

#include "aios/kernel/acpi/acpi.hpp"
#include "aios/kernel/arch/x86_64/cpu.hpp"
#include "aios/kernel/arch/x86_64/gdt.hpp"
#include "aios/kernel/arch/x86_64/idt.hpp"
#include "aios/kernel/arch/x86_64/lapic.hpp"
#include "aios/kernel/arch/x86_64/usermode.hpp"
#include "aios/kernel/boot/limine.hpp"
#include "aios/kernel/cap/kernel_caps.hpp"
#include "aios/kernel/cmdline.hpp"
#include "aios/kernel/domain.hpp"
#include "aios/kernel/mm/kernel_memory.hpp"
#include "aios/kernel/pci/pci.hpp"
#include "aios/kernel/qemu.hpp"
#include "aios/kernel/rt.hpp"
#include "aios/kernel/serial.hpp"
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
extern "C" const std::byte aios_virtio_blk_image_start[];
extern "C" const std::byte aios_virtio_blk_image_end[];
extern "C" const std::byte aios_hello_image_start[];
extern "C" const std::byte aios_hello_image_end[];
extern "C" const std::byte aios_dma_image_start[];
extern "C" const std::byte aios_dma_image_end[];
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
    (void)t.remove(cap::kBootRootSpace, *ep);
    (void)t.remove(cap::kBootRootSpace, *console);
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
    const auto talked = aios::kernel::exit_of(5);
    return !talked.faulted && talked.status == 0;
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

// Physical address of PCI 0000:00:00.0's configuration page, once ECAM was found (0 before).
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::uint64_t g_host_bridge_config = 0;
// Physical address of the first modern virtio-blk function's configuration page (0 if none).
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::uint64_t g_virtio_blk_config = 0;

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
    const std::uint32_t low = bars[bar];
    if ((low & 1U) != 0) {
        return false;  // an I/O BAR, not memory
    }
    std::uint64_t base = low & ~0xFULL;
    if (((low >> 1) & 3U) == 2U && bar < 5) {
        base |= static_cast<std::uint64_t>(bars[bar + 1]) << 32;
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

    constexpr cap::SpaceId kSpace = 10;
    constexpr cap::KObject kConsole{.type = cap::KObjectType::IoPort, .id = 0x3F8};
    const auto rw = cap::KRights::Read | cap::KRights::Write;
    auto& t = cap::tables();
    // Delegated in this order, so the driver finds them at handles 0, 1, 2, 3...
    cap::CapHandle roots[3 + kMaxBarPages] = {};
    std::size_t root_count = 0;
    bool ok = true;
    auto give = [&](std::expected<cap::CapHandle, cap::CapError> root, cap::KRights rights) {
        if (!root) {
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
    auto domain = aios::kernel::create_domain(10, kSpace, aios_virtio_blk_image_start,
                                              image_size(aios_virtio_blk_image_start, aios_virtio_blk_image_end));
    auto sc = aios::kernel::create_sched_context(1, 10, 10);
    if (!ok || !domain || !sc || !aios::kernel::spawn(*domain, pages, bar, *sc) ||
        aios::kernel::run_until_idle() != 0) {
        return false;
    }
    const std::uint64_t dma_phys = dma ? t.lookup(cap::kBootRootSpace, *dma, cap::KRights::Read)->object.id : 0;
    for (std::size_t i = 0; i < root_count; ++i) {
        (void)t.remove(cap::kBootRootSpace, roots[i]);
    }
    (void)mm::frames().free(mm::PhysAddr{dma_phys});
    const auto exit = aios::kernel::exit_of(10);
    return !exit.faulted && exit.status == 0;
}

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

// Provoke CPU exceptions on request so kernel-tests.sh can check the handlers.
void run_selftests(const char* cmdline) noexcept {
    using aios::kernel::cmdline::has_flag;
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
    return report_pci(*tables);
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
    if (!frame_selftest()) {
        serial::write("AIOS kernel: frame allocator self-check failed\n");
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }
    serial::write("AIOS kernel: frame allocator self-check ok\n");

    namespace lapic = aios::kernel::arch::lapic;
    constexpr std::uint32_t kTickHz = 1000;
    if (!lapic::start_timer(kTickHz)) {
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

    if (!run_init_domain(info.cmdline) || !run_ipc_domains() || !run_preemption_domains() || !run_device_domain() ||
        !run_cxx_domain() || !run_virtio_blk_domain()) {
        aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
        halt();
    }
    run_selftests(info.cmdline);

    serial::write("AIOS kernel: ready\n");
    aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Success);
    halt();
}
