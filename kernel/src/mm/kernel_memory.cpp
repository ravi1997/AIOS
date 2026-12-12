#include "aios/kernel/mm/kernel_memory.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "aios/kernel/mm/page_mapper.hpp"

extern "C" {
extern const std::byte __kernel_start[];
extern const std::byte __text_start[];
extern const std::byte __text_end[];
extern const std::byte __rodata_start[];
extern const std::byte __rodata_end[];
extern const std::byte __data_start[];
extern const std::byte __kernel_end[];
}

namespace aios::kernel::mm {
namespace {

using limine::MemmapEntry;
using limine::MemmapType;

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
std::optional<FrameAllocator> g_frames;
std::uint64_t g_hhdm = 0;
PageFlags g_nx = PageFlags::None;
const limine::BootInfo* g_boot = nullptr;  // the memory map, for firmware_bytes (kmain's never ends)
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

struct KernelEnv {
    std::uint64_t hhdm;
    std::expected<PhysAddr, MmError> allocate_frame() noexcept { return g_frames->allocate(); }
    std::uint64_t* table(PhysAddr p) const noexcept { return reinterpret_cast<std::uint64_t*>(hhdm + p.value); }
};

// Regions that hold RAM or firmware data the kernel may touch through the HHDM.
bool in_hhdm(MemmapType t) noexcept {
    switch (t) {
        case MemmapType::Usable:
        case MemmapType::BootloaderReclaimable:
        case MemmapType::ExecutableAndModules:
        case MemmapType::AcpiReclaimable:
        case MemmapType::AcpiNvs:
        case MemmapType::Framebuffer:
        case MemmapType::ReservedMapped: return true;
        default: return false;
    }
}

std::uint64_t addr(const std::byte* p) noexcept {
    return reinterpret_cast<std::uint64_t>(p);
}

bool nx_enabled() noexcept {
    std::uint32_t lo = 0;
    std::uint32_t hi = 0;
    constexpr std::uint32_t kEfer = 0xC0000080;
    asm volatile("rdmsr" : "=a"(lo), "=d"(hi) : "c"(kEfer));
    return (lo & (1U << 11)) != 0;
}

std::expected<void, MmError> build_frames(const limine::BootInfo& boot) noexcept {
    std::uint64_t top = 0;
    for (std::uint64_t i = 0; i < boot.memmap_count; ++i) {
        const MemmapEntry& e = *boot.memmap[i];
        if (e.type == MemmapType::Usable || e.type == MemmapType::BootloaderReclaimable ||
            e.type == MemmapType::ExecutableAndModules) {
            top = std::max(top, e.base + e.length);
        }
    }
    const std::uint64_t frame_count = top / kPageSize;
    const std::uint64_t bitmap_bytes = FrameAllocator::words_for(frame_count) * sizeof(std::uint64_t);
    const std::uint64_t bitmap_span = (bitmap_bytes + kPageSize - 1) & ~(kPageSize - 1);

    // The bitmap lives at the start of the first usable region big enough to hold it.
    std::optional<Region> bitmap_region;
    for (std::uint64_t i = 0; i < boot.memmap_count && !bitmap_region; ++i) {
        const MemmapEntry& e = *boot.memmap[i];
        if (e.type == MemmapType::Usable && e.base != 0 && e.length >= bitmap_span) {
            bitmap_region = Region{.base = e.base, .length = bitmap_span};
        }
    }
    if (!bitmap_region) {
        return std::unexpected(MmError::OutOfMemory);
    }
    auto* words = static_cast<std::uint64_t*>(phys_to_virt(PhysAddr{bitmap_region->base}));
    g_frames.emplace(std::span<std::uint64_t>(words, FrameAllocator::words_for(frame_count)), frame_count);
    for (std::uint64_t i = 0; i < boot.memmap_count; ++i) {
        const MemmapEntry& e = *boot.memmap[i];
        if (e.type == MemmapType::Usable) {
            g_frames->add_free(Region{.base = e.base, .length = e.length});
        }
    }
    g_frames->reserve(*bitmap_region);
    // TODO(roadmap M6.8): reclaim BootloaderReclaimable memory once nothing uses the boot stack or responses.
    return {};
}

std::expected<void, MmError> map_range(PageMapper<KernelEnv>& space, std::uint64_t virt, std::uint64_t phys,
                                       std::uint64_t length, PageFlags flags) noexcept {
    std::uint64_t off = 0;
    while (off < length) {
        const std::uint64_t v = virt + off;
        const std::uint64_t p = phys + off;
        const bool large = v % kLargePageSize == 0 && p % kLargePageSize == 0 && length - off >= kLargePageSize;
        auto mapped = large ? space.map_large(v, PhysAddr{p}, flags) : space.map(v, PhysAddr{p}, flags);
        if (!mapped) {
            return mapped;
        }
        off += large ? kLargePageSize : kPageSize;
    }
    return {};
}

// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
std::optional<PageMapper<KernelEnv>> g_space;

}  // namespace

std::expected<void*, MmError> map_mmio(PhysAddr phys) noexcept {
    if (phys.value % kPageSize != 0) {
        return std::unexpected(MmError::Misaligned);
    }
    const std::uint64_t virt = g_hhdm + phys.value;
    if (auto entry = g_space->leaf_entry(virt); entry) {
        // Reuse an existing mapping only if it is this frame and already uncached: device registers
        // behind a write-back alias would see stale or combined accesses.
        const bool uncached = (*entry & std::to_underlying(PageFlags::CacheDisable)) != 0;
        if (uncached && *g_space->translate(virt) == phys) {
            return reinterpret_cast<void*>(virt);
        }
        return std::unexpected(MmError::AlreadyMapped);
    }
    auto mapped = g_space->map(virt, phys, PageFlags::Writable | PageFlags::CacheDisable | g_nx);
    if (!mapped) {
        return std::unexpected(mapped.error());
    }
    asm volatile("invlpg (%0)" : : "r"(virt) : "memory");
    return reinterpret_cast<void*>(virt);
}

std::expected<AddressSpace, MmError> new_user_space() noexcept {
    auto created = PageMapper<KernelEnv>::create(KernelEnv{.hhdm = g_hhdm});
    if (!created) {
        return std::unexpected(created.error());
    }
    created->share_upper_half(*g_space);
    return AddressSpace{created->root()};
}

void destroy_user_space(AddressSpace space) noexcept {
    auto mapper = PageMapper<KernelEnv>::adopt(KernelEnv{.hhdm = g_hhdm}, space.root);
    mapper.release_lower_half([](PhysAddr p) { (void)g_frames->free(p); });
    (void)g_frames->free(space.root);
}

const std::byte* firmware_bytes(std::uint64_t phys, std::uint64_t size) noexcept {
    if (g_boot == nullptr || size == 0 || phys > UINT64_MAX - size) {
        return nullptr;
    }
    for (std::uint64_t i = 0; i < g_boot->memmap_count; ++i) {
        const MemmapEntry& e = *g_boot->memmap[i];
        if (in_hhdm(e.type) && phys >= e.base && phys + size <= e.base + e.length) {
            return static_cast<const std::byte*>(phys_to_virt(PhysAddr{phys}));
        }
    }
    return nullptr;
}

std::expected<void, MmError> map_user_frame(AddressSpace space, std::uint64_t virt, PhysAddr phys,
                                            PageFlags flags) noexcept {
    if (virt % kPageSize != 0 || virt >= kUserTop) {
        return std::unexpected(MmError::OutOfRange);
    }
    const auto nx_bit = static_cast<std::uint64_t>(PageFlags::NoExecute);
    if (g_nx == PageFlags::None) {
        flags = static_cast<PageFlags>(static_cast<std::uint64_t>(flags) & ~nx_bit);
    }
    auto mapper = PageMapper<KernelEnv>::adopt(KernelEnv{.hhdm = g_hhdm}, space.root);
    return mapper.map(virt, phys, flags | PageFlags::User | PageFlags::Borrowed);
}

std::expected<void, MmError> map_user_page(AddressSpace space, std::uint64_t virt, PageFlags flags,
                                           const void* contents, std::uint64_t size) noexcept {
    if (virt % kPageSize != 0 || virt >= kUserTop || size > kPageSize) {
        return std::unexpected(MmError::Misaligned);
    }
    auto frame = g_frames->allocate();
    if (!frame) {
        return std::unexpected(frame.error());
    }
    auto* dst = static_cast<std::uint8_t*>(phys_to_virt(*frame));
    const auto* src = static_cast<const std::uint8_t*>(contents);
    for (std::uint64_t i = 0; i < kPageSize; ++i) {
        dst[i] = i < size ? src[i] : 0;
    }
    // Without EFER.NXE bit 63 is reserved, so NoExecute is only honoured where the CPU has it.
    const auto nx_bit = static_cast<std::uint64_t>(PageFlags::NoExecute);
    if (g_nx == PageFlags::None) {
        flags = static_cast<PageFlags>(static_cast<std::uint64_t>(flags) & ~nx_bit);
    }
    auto mapper = PageMapper<KernelEnv>::adopt(KernelEnv{.hhdm = g_hhdm}, space.root);
    auto mapped = mapper.map(virt, *frame, flags | PageFlags::User);
    if (!mapped) {
        (void)g_frames->free(*frame);
    }
    return mapped;
}

std::expected<void, MmError> copy_from_user(AddressSpace space, std::uint64_t virt, void* out,
                                            std::uint64_t size) noexcept {
    if (size > kUserTop || virt > kUserTop - size) {
        return std::unexpected(MmError::OutOfRange);
    }
    auto mapper = PageMapper<KernelEnv>::adopt(KernelEnv{.hhdm = g_hhdm}, space.root);
    auto* dst = static_cast<std::uint8_t*>(out);
    for (std::uint64_t done = 0; done < size;) {
        const std::uint64_t at = virt + done;
        if (!mapper.user_accessible(at, false)) {
            return std::unexpected(MmError::NotMapped);
        }
        const std::uint64_t chunk = std::min(size - done, kPageSize - at % kPageSize);
        const auto* src = static_cast<const std::uint8_t*>(phys_to_virt(*mapper.translate(at)));
        for (std::uint64_t i = 0; i < chunk; ++i) {
            dst[done + i] = src[i];
        }
        done += chunk;
    }
    return {};
}

std::expected<void, MmError> check_user_range(AddressSpace space, std::uint64_t virt, std::uint64_t size,
                                              bool write) noexcept {
    if (size > kUserTop || virt > kUserTop - size) {
        return std::unexpected(MmError::OutOfRange);
    }
    auto mapper = PageMapper<KernelEnv>::adopt(KernelEnv{.hhdm = g_hhdm}, space.root);
    for (std::uint64_t at = virt & ~(kPageSize - 1); at < virt + size; at += kPageSize) {
        if (!mapper.user_accessible(at, write)) {
            return std::unexpected(MmError::NotMapped);
        }
    }
    return {};
}

std::expected<void, MmError> copy_to_user(AddressSpace space, std::uint64_t virt, const void* in,
                                          std::uint64_t size) noexcept {
    if (auto ok = check_user_range(space, virt, size, true); !ok) {
        return ok;  // checked the whole range before writing a byte
    }
    auto mapper = PageMapper<KernelEnv>::adopt(KernelEnv{.hhdm = g_hhdm}, space.root);
    const auto* src = static_cast<const std::uint8_t*>(in);
    for (std::uint64_t done = 0; done < size;) {
        const std::uint64_t at = virt + done;
        const std::uint64_t chunk = std::min(size - done, kPageSize - at % kPageSize);
        auto* dst = static_cast<std::uint8_t*>(phys_to_virt(*mapper.translate(at)));
        for (std::uint64_t i = 0; i < chunk; ++i) {
            dst[i] = src[done + i];
        }
        done += chunk;
    }
    return {};
}

void activate(AddressSpace space) noexcept {
    asm volatile("mov %0, %%cr3" : : "r"(space.root.value) : "memory");
}

void activate_kernel() noexcept {
    activate(AddressSpace{g_space->root()});
}

FrameAllocator& frames() noexcept {
    return *g_frames;
}

void* phys_to_virt(PhysAddr p) noexcept {
    return reinterpret_cast<void*>(g_hhdm + p.value);
}

std::expected<MemoryReport, MmError> init(const limine::BootInfo& boot) noexcept {
    g_hhdm = boot.hhdm_offset;
    g_boot = &boot;
    if (auto built = build_frames(boot); !built) {
        return std::unexpected(built.error());
    }
    auto created = PageMapper<KernelEnv>::create(KernelEnv{.hhdm = g_hhdm});
    if (!created) {
        return std::unexpected(created.error());
    }
    g_space.emplace(std::move(*created));
    auto& space = g_space;

    g_nx = nx_enabled() ? PageFlags::NoExecute : PageFlags::None;
    const PageFlags nx = g_nx;
    const std::uint64_t to_phys = boot.kernel_phys_base - boot.kernel_virt_base;
    struct Section {
        const std::byte* begin;
        const std::byte* end;
        PageFlags flags;
    };
    const Section sections[] = {
        {__kernel_start, __text_start, PageFlags::Writable | nx},  // Limine requests and responses
        {__text_start, __text_end, PageFlags::None},
        {__rodata_start, __rodata_end, nx},
        {__data_start, __kernel_end, PageFlags::Writable | nx},
    };
    for (const Section& s : sections) {
        const std::uint64_t begin = addr(s.begin) & ~(kPageSize - 1);
        const std::uint64_t end = (addr(s.end) + kPageSize - 1) & ~(kPageSize - 1);
        if (auto r = map_range(*space, begin, begin + to_phys, end - begin, s.flags | PageFlags::Global); !r) {
            return std::unexpected(r.error());
        }
    }
    // The HHDM alias of the kernel's text and rodata is read-only too, or a stray write through the
    // HHDM could patch code that the higher-half mapping protects.
    const std::uint64_t ro_begin = (addr(__text_start) + to_phys) & ~(kPageSize - 1);
    const std::uint64_t ro_end = (addr(__rodata_end) + to_phys + kPageSize - 1) & ~(kPageSize - 1);
    for (std::uint64_t i = 0; i < boot.memmap_count; ++i) {
        const MemmapEntry& e = *boot.memmap[i];
        if (!in_hhdm(e.type)) {
            continue;
        }
        const std::uint64_t begin = e.base & ~(kPageSize - 1);
        const std::uint64_t end = (e.base + e.length + kPageSize - 1) & ~(kPageSize - 1);
        const std::uint64_t cut_begin = std::clamp(ro_begin, begin, end);
        const std::uint64_t cut_end = std::clamp(ro_end, cut_begin, end);
        const PageFlags part_flags[] = {PageFlags::Writable | nx, nx, PageFlags::Writable | nx};
        const std::uint64_t bounds[] = {begin, cut_begin, cut_end, end};
        for (int p = 0; p < 3; ++p) {
            const std::uint64_t from = bounds[p];
            const std::uint64_t to = bounds[p + 1];
            if (from == to) {
                continue;
            }
            if (auto r = map_range(*space, g_hhdm + from, from, to - from, part_flags[p]); !r) {
                return std::unexpected(r.error());
            }
        }
    }

    if (auto r = space->prebuild_upper_half(); !r) {
        return std::unexpected(r.error());
    }
    const std::uint64_t cr3 = space->root().value;
    asm volatile("mov %0, %%cr3" : : "r"(cr3) : "memory");
    return MemoryReport{.page_tables = space->root(), .free_frames = g_frames->free_frames()};
}

}  // namespace aios::kernel::mm
