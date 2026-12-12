#include "aios/kernel/arch/x86_64/gdt.hpp"

#include <cstddef>
#include <cstdint>

namespace aios::kernel::arch {
namespace {

struct [[gnu::packed]] Tss {
    std::uint32_t reserved0;
    std::uint64_t rsp[3];
    std::uint64_t reserved1;
    std::uint64_t ist[7];
    std::uint64_t reserved2;
    std::uint16_t reserved3;
    std::uint16_t iomap_base;
};
static_assert(sizeof(Tss) == 104);

struct [[gnu::packed]] DescriptorPointer {
    std::uint16_t limit;
    std::uint64_t base;
};

constexpr std::size_t kIstStackSize = 16 * 1024;

// Flat 64-bit segments. Access byte: present, DPL, code/data, type. Flags: L (long mode) for code.
constexpr std::uint64_t kKernelCode = 0x00af9a000000ffff;
constexpr std::uint64_t kKernelData = 0x00cf92000000ffff;
constexpr std::uint64_t kUserData = 0x00cff2000000ffff;
constexpr std::uint64_t kUserCode = 0x00affa000000ffff;

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
alignas(16) std::uint8_t g_ist_stacks[4][kIstStackSize];
Tss g_tss{};
alignas(8) std::uint64_t g_gdt[7] = {0, kKernelCode, kKernelData, kUserData, kUserCode, 0, 0};
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

void set_tss_descriptor() noexcept {
    const auto base = reinterpret_cast<std::uint64_t>(&g_tss);
    constexpr std::uint64_t limit = sizeof(Tss) - 1;
    constexpr std::uint64_t kAvailableTss64 = 0x89;  // present, DPL 0, type 9
    g_gdt[5] = (limit & 0xFFFF) | ((base & 0xFFFFFF) << 16) | (kAvailableTss64 << 40) | (((limit >> 16) & 0xF) << 48) |
               (((base >> 24) & 0xFF) << 56);
    g_gdt[6] = base >> 32;
}

}  // namespace

void set_ring0_stack(std::uint64_t top) noexcept {
    g_tss.rsp[0] = top;
}

void load_gdt() noexcept {
    for (std::size_t i = 0; i < 4; ++i) {
        g_tss.ist[i] = reinterpret_cast<std::uint64_t>(&g_ist_stacks[i][kIstStackSize]);
    }
    g_tss.iomap_base = sizeof(Tss);  // no I/O permission bitmap
    set_tss_descriptor();

    const DescriptorPointer gdtr{.limit = sizeof(g_gdt) - 1, .base = reinterpret_cast<std::uint64_t>(&g_gdt[0])};
    asm volatile(
        "lgdt %[gdtr]\n\t"
        "pushq %[code]\n\t"
        "leaq 1f(%%rip), %%rax\n\t"
        "pushq %%rax\n\t"
        "lretq\n"
        "1:\n\t"
        "movw %[data], %%ax\n\t"
        "movw %%ax, %%ds\n\t"
        "movw %%ax, %%es\n\t"
        "movw %%ax, %%ss\n\t"
        "xorw %%ax, %%ax\n\t"
        "movw %%ax, %%fs\n\t"
        "movw %%ax, %%gs\n\t"
        "ltrw %[tss]"
        :
        : [gdtr] "m"(gdtr), [code] "i"(static_cast<std::uint64_t>(selector::kKernelCode)),
          [data] "i"(selector::kKernelData), [tss] "r"(selector::kTss)
        : "rax", "memory");
}

}  // namespace aios::kernel::arch
