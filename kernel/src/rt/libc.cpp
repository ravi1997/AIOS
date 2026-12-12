// The C library subset that GCC's libsupc++ and libgcc_eh need in the kernel. Nothing here is a
// general-purpose libc: formatted output covers only what the C++ demangler and terminate handler use.
// TODO(roadmap M6.5): back the heap with the frame allocator instead of a static arena.

#include <cstdarg>
#include <cstddef>
#include <cstdint>

#include "aios/kernel/qemu.hpp"
#include "aios/kernel/serial.hpp"

// NOLINTBEGIN(readability-identifier-naming, cppcoreguidelines-avoid-non-const-global-variables)
extern "C" {

void* memcpy(void* dst, const void* src, std::size_t n) {
    auto* d = static_cast<unsigned char*>(dst);
    const auto* s = static_cast<const unsigned char*>(src);
    for (std::size_t i = 0; i < n; ++i) {
        d[i] = s[i];
    }
    return dst;
}

void* memmove(void* dst, const void* src, std::size_t n) {
    auto* d = static_cast<unsigned char*>(dst);
    const auto* s = static_cast<const unsigned char*>(src);
    if (d < s) {
        for (std::size_t i = 0; i < n; ++i) {
            d[i] = s[i];
        }
    } else {
        for (std::size_t i = n; i > 0; --i) {
            d[i - 1] = s[i - 1];
        }
    }
    return dst;
}

void* memset(void* dst, int value, std::size_t n) {
    auto* d = static_cast<unsigned char*>(dst);
    for (std::size_t i = 0; i < n; ++i) {
        d[i] = static_cast<unsigned char>(value);
    }
    return dst;
}

int memcmp(const void* a, const void* b, std::size_t n) {
    const auto* x = static_cast<const unsigned char*>(a);
    const auto* y = static_cast<const unsigned char*>(b);
    for (std::size_t i = 0; i < n; ++i) {
        if (x[i] != y[i]) {
            return x[i] < y[i] ? -1 : 1;
        }
    }
    return 0;
}

std::size_t strlen(const char* s) {
    std::size_t n = 0;
    while (s[n] != '\0') {
        ++n;
    }
    return n;
}

int strncmp(const char* a, const char* b, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        const auto x = static_cast<unsigned char>(a[i]);
        const auto y = static_cast<unsigned char>(b[i]);
        if (x != y || x == '\0') {
            return x < y ? -1 : (x > y ? 1 : 0);
        }
    }
    return 0;
}

int strcmp(const char* a, const char* b) {
    return strncmp(a, b, SIZE_MAX);
}

char* strchr(const char* s, int c) {
    for (;; ++s) {
        if (*s == static_cast<char>(c)) {
            return const_cast<char*>(s);
        }
        if (*s == '\0') {
            return nullptr;
        }
    }
}

unsigned long __isoc23_strtoul(const char* s, char** end, int base) {
    unsigned long value = 0;
    if (base == 0) {
        base = 10;
    }
    for (; *s != '\0'; ++s) {
        int digit = 0;
        if (*s >= '0' && *s <= '9') {
            digit = *s - '0';
        } else if (*s >= 'a' && *s <= 'z') {
            digit = *s - 'a' + 10;
        } else if (*s >= 'A' && *s <= 'Z') {
            digit = *s - 'A' + 10;
        } else {
            break;
        }
        if (digit >= base) {
            break;
        }
        value = value * static_cast<unsigned long>(base) + static_cast<unsigned long>(digit);
    }
    if (end != nullptr) {
        *end = const_cast<char*>(s);
    }
    return value;
}

// The kernel has no environment, so GLIBCXX_TUNABLES and friends are always unset.
char* secure_getenv(const char* /*name*/) {
    return nullptr;
}

[[noreturn]] void abort() {
    aios::kernel::serial::write("AIOS kernel: abort called\nAIOS kernel: halted\n");
    aios::kernel::qemu::exit(aios::kernel::qemu::ExitCode::Failure);
    for (;;) {
        asm volatile("cli; hlt");
    }
}

[[noreturn]] void __stack_chk_fail() {
    abort();
}

// stdio: every stream is COM1.
struct FILE;
FILE* stderr = nullptr;

int fputc(int c, FILE* /*stream*/) {
    const char buf[2] = {static_cast<char>(c), '\0'};
    aios::kernel::serial::write(buf);
    return c;
}

int fputs(const char* s, FILE* /*stream*/) {
    aios::kernel::serial::write(s);
    return 0;
}

std::size_t fwrite(const void* data, std::size_t size, std::size_t count, FILE* stream) {
    const auto* p = static_cast<const char*>(data);
    for (std::size_t i = 0; i < size * count; ++i) {
        fputc(p[i], stream);
    }
    return count;
}

// Only "%d", "%u", "%ld", "%lu", "%s" and "%%", which is all the demangler asks for.
int __sprintf_chk(char* out, int /*flag*/, std::size_t cap, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    std::size_t n = 0;
    auto put = [&](char c) {
        if (n + 1 < cap) {
            out[n] = c;
        }
        ++n;
    };
    for (const char* p = fmt; *p != '\0'; ++p) {
        if (*p != '%') {
            put(*p);
            continue;
        }
        ++p;
        const bool is_long = *p == 'l';
        if (is_long) {
            ++p;
        }
        if (*p == 's') {
            for (const char* s = va_arg(args, const char*); *s != '\0'; ++s) {
                put(*s);
            }
        } else if (*p == 'd' || *p == 'u') {
            std::uint64_t v = 0;
            if (*p == 'd') {
                const long long sv = is_long ? va_arg(args, long) : va_arg(args, int);
                if (sv < 0) {
                    put('-');
                }
                v = sv < 0 ? 0ULL - static_cast<std::uint64_t>(sv) : static_cast<std::uint64_t>(sv);
            } else {
                v = is_long ? va_arg(args, unsigned long) : va_arg(args, unsigned int);
            }
            char digits[20];
            int k = 0;
            do {
                digits[k++] = static_cast<char>('0' + v % 10);
                v /= 10;
            } while (v != 0);
            while (k > 0) {
                put(digits[--k]);
            }
        } else {
            put(*p);
        }
    }
    if (cap > 0) {
        out[n < cap ? n : cap - 1] = '\0';
    }
    va_end(args);
    return static_cast<int>(n);
}

// The rest is what libstdc++.a (needed by images that run hosted test suites) asks for.

// The kernel never exits, so static destructors never run and need no registration.
int __cxa_atexit(void (* /*fn*/)(void*), void* /*arg*/, void* /*dso*/) {
    return 0;
}
void* __dso_handle = &__dso_handle;

// One CPU for now, so libstdc++ may skip atomic reference counting.
char __libc_single_threaded = 1;

// No message catalogues in the kernel.
char* gettext(const char* message) {
    return const_cast<char*>(message);
}

// GNU strerror_r: returns a message instead of filling the buffer.
char* strerror_r(int /*error*/, char* /*buf*/, std::size_t /*size*/) {
    return const_cast<char*>("error");
}

}  // extern "C"
// NOLINTEND(readability-identifier-naming, cppcoreguidelines-avoid-non-const-global-variables)
