#include "aios/kernel/arch/x86_64/idt.hpp"

#include <cstddef>
#include <cstdint>

#include "aios/kernel/arch/x86_64/gdt.hpp"

extern "C" const std::uint64_t aios_isr_table[256];  // isr_stubs.cpp

namespace aios::kernel::arch {
namespace {

struct [[gnu::packed]] Gate {
    std::uint16_t offset_low;
    std::uint16_t selector;
    std::uint8_t ist;
    std::uint8_t type_attr;
    std::uint16_t offset_mid;
    std::uint32_t offset_high;
    std::uint32_t reserved;
};
static_assert(sizeof(Gate) == 16);

struct [[gnu::packed]] IdtPointer {
    std::uint16_t limit;
    std::uint64_t base;
};

constexpr std::uint8_t kInterruptGate = 0x8E;  // present, DPL 0, 64-bit interrupt gate (IF cleared)

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
alignas(16) Gate g_idt[256] = {};
InterruptHandler g_handlers[256] = {};
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

constexpr const char* kMnemonics[32] = {"#DE", "#DB", "NMI", "#BP", "#OF", "#BR", "#UD", "#NM", "#DF", "#CSO", "#TS",
                                        "#NP", "#SS", "#GP", "#PF", "#15", "#MF", "#AC", "#MC", "#XM", "#VE",  "#CP",
                                        "#22", "#23", "#24", "#25", "#26", "#27", "#HV", "#VC", "#SX", "#31"};

std::uint8_t ist_for(std::size_t vector) noexcept {
    switch (vector) {
        case 2: return ist::kNmi;
        case 8: return ist::kDoubleFault;
        case 18: return ist::kMachineCheck;
        default: return vector >= 32 ? ist::kInterrupt : 0;
    }
}

}  // namespace

void set_interrupt_handler(std::uint8_t vector, InterruptHandler handler) noexcept {
    if (vector >= 32) {
        g_handlers[vector] = handler;
    }
}

InterruptHandler interrupt_handler(std::uint64_t vector) noexcept {
    return vector < 256 ? g_handlers[vector] : nullptr;
}

const char* exception_mnemonic(std::uint64_t vector) noexcept {
    return vector < 32 ? kMnemonics[vector] : "#??";
}

void load_idt() noexcept {
    for (std::size_t v = 0; v < 256; ++v) {
        const std::uint64_t handler = aios_isr_table[v];
        g_idt[v] = Gate{.offset_low = static_cast<std::uint16_t>(handler & 0xFFFF),
                        .selector = selector::kKernelCode,
                        .ist = ist_for(v),
                        .type_attr = kInterruptGate,
                        .offset_mid = static_cast<std::uint16_t>((handler >> 16) & 0xFFFF),
                        .offset_high = static_cast<std::uint32_t>(handler >> 32),
                        .reserved = 0};
    }
    reload_idt();
}

void reload_idt() noexcept {
    const IdtPointer idtr{.limit = sizeof(g_idt) - 1, .base = reinterpret_cast<std::uint64_t>(&g_idt[0])};
    asm volatile("lidt %0" : : "m"(idtr) : "memory");
}

}  // namespace aios::kernel::arch
