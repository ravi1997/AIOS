#pragma once

// Kernel command line, as passed by the bootloader: space-separated flags.

namespace aios::kernel::cmdline {

/// True when `flag` appears as a whole space-separated token of `cmdline`. A null cmdline has no flags.
constexpr bool has_flag(const char* cmdline, const char* flag) noexcept {
    if (cmdline == nullptr || flag == nullptr || *flag == '\0') {
        return false;
    }
    const char* p = cmdline;
    while (*p != '\0') {
        while (*p == ' ') {
            ++p;
        }
        const char* f = flag;
        const char* t = p;
        while (*f != '\0' && *t == *f) {
            ++t;
            ++f;
        }
        if (*f == '\0' && (*t == ' ' || *t == '\0')) {
            return true;
        }
        while (*p != '\0' && *p != ' ') {
            ++p;
        }
    }
    return false;
}

static_assert(has_flag("qemu-exit", "qemu-exit"));
static_assert(has_flag("quiet qemu-exit", "qemu-exit"));
static_assert(has_flag("  qemu-exit  verbose", "qemu-exit"));
static_assert(!has_flag("qemu-exit-later", "qemu-exit"));
static_assert(!has_flag("xqemu-exit", "qemu-exit"));
static_assert(!has_flag("qemu", "qemu-exit"));
static_assert(!has_flag("", "qemu-exit"));
static_assert(!has_flag(nullptr, "qemu-exit"));
static_assert(!has_flag("qemu-exit", ""));

}  // namespace aios::kernel::cmdline
