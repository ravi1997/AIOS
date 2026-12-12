// Limine requests. The bootloader scans the loaded image for these and fills in the responses
// before jumping to kmain, so they must stay in .limine_requests and must not be optimised away.

#include <cstdint>

#include "aios/kernel/boot/limine.hpp"

namespace aios::kernel::limine {

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
[[gnu::used, gnu::section(".limine_requests_start")]] volatile std::uint64_t g_requests_start[4] = {
    0xf6b8f4b39de7d1ae, 0xfab91a6940fcb9cf, 0x785c6ed015d3e316, 0x181e920a7852b9d9};

[[gnu::used, gnu::section(".limine_requests")]] volatile std::uint64_t g_base_revision[3] = {
    0xf9562b2d5c95a6c8, 0x6a7b384944536bdc, kBaseRevision};

[[gnu::used, gnu::section(".limine_requests")]] volatile HhdmRequest g_hhdm_request = {
    .id = {kCommonMagic0, kCommonMagic1, 0x48dcf1cb8ad2b852, 0x63984e959a98244b}, .revision = 0, .response = nullptr};

[[gnu::used, gnu::section(".limine_requests")]] volatile MemmapRequest g_memmap_request = {
    .id = {kCommonMagic0, kCommonMagic1, 0x67cf3d9d378a806f, 0xe304acdfc50c3c62}, .revision = 0, .response = nullptr};

[[gnu::used, gnu::section(".limine_requests")]] volatile ExecutableCmdlineRequest g_cmdline_request = {
    .id = {kCommonMagic0, kCommonMagic1, 0x4b161536e598651e, 0xb390ad4a2f1f303a}, .revision = 0, .response = nullptr};

[[gnu::used, gnu::section(".limine_requests")]] volatile ExecutableAddressRequest g_address_request = {
    .id = {kCommonMagic0, kCommonMagic1, 0x71ba76863cc55f63, 0xb2644a48c516a487}, .revision = 0, .response = nullptr};

[[gnu::used, gnu::section(".limine_requests")]] volatile RsdpRequest g_rsdp_request = {
    .id = {kCommonMagic0, kCommonMagic1, 0xc5e77b6b397e7b43, 0x27637845accdcf3c}, .revision = 0, .response = nullptr};

[[gnu::used, gnu::section(".limine_requests")]] volatile MpRequest g_mp_request = {
    .id = {kCommonMagic0, kCommonMagic1, 0x95a67b819a1b857e, 0xa0b61b723b6a73e0},
    .revision = 0,
    .response = nullptr,
    .flags = 0};

[[gnu::used, gnu::section(".limine_requests_end")]] volatile std::uint64_t g_requests_end[2] = {0xadc0e0531bb10d03,
                                                                                                0x9572709f31764c62};
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

/// The bootloader zeroes the third word when it honours our base revision.
bool base_revision_supported() noexcept {
    return g_base_revision[2] == 0;
}

BootInfo collect() noexcept {
    BootInfo info{};
    if (HhdmResponse* hhdm = g_hhdm_request.response; hhdm != nullptr) {
        info.hhdm_offset = hhdm->offset;
    }
    if (MemmapResponse* memmap = g_memmap_request.response; memmap != nullptr) {
        info.memmap = memmap->entries;
        info.memmap_count = memmap->entry_count;
    }
    if (ExecutableCmdlineResponse* cmdline = g_cmdline_request.response; cmdline != nullptr) {
        info.cmdline = cmdline->cmdline;
    }
    if (ExecutableAddressResponse* address = g_address_request.response; address != nullptr) {
        info.kernel_phys_base = address->physical_base;
        info.kernel_virt_base = address->virtual_base;
    }
    if (RsdpResponse* rsdp = g_rsdp_request.response; rsdp != nullptr && rsdp->address >= info.hhdm_offset) {
        info.rsdp_phys = rsdp->address - info.hhdm_offset;
    }
    info.mp = g_mp_request.response;
    return info;
}

}  // namespace aios::kernel::limine
