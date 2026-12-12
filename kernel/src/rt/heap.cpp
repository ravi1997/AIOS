// malloc and friends over a fixed arena: first fit, split on allocate, coalesce on free.
// Single CPU, interrupts never allocate. TODO(roadmap M6.5): grow from the frame allocator.

#include <cstddef>
#include <cstdint>

extern "C" void* memcpy(void* dst, const void* src, std::size_t n);

namespace {

struct Block {
    std::size_t size;  // payload bytes
    bool free;
    Block* next;  // address order
};

constexpr std::size_t kAlign = 16;
constexpr std::size_t kHeader = (sizeof(Block) + kAlign - 1) & ~(kAlign - 1);
constexpr std::size_t kArenaSize = 1024 * 1024;

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
alignas(kAlign) std::byte g_arena[kArenaSize];
Block* g_head = nullptr;
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

void* payload(Block* b) noexcept {
    return reinterpret_cast<std::byte*>(b) + kHeader;
}
Block* header(void* p) noexcept {
    return reinterpret_cast<Block*>(static_cast<std::byte*>(p) - kHeader);
}

}  // namespace

// NOLINTBEGIN(readability-identifier-naming)
extern "C" {

void* malloc(std::size_t size) {
    if (g_head == nullptr) {
        g_head = reinterpret_cast<Block*>(g_arena);
        *g_head = Block{.size = kArenaSize - kHeader, .free = true, .next = nullptr};
    }
    if (size > kArenaSize - kHeader) {
        return nullptr;  // also keeps the rounding below from wrapping
    }
    size = size == 0 ? kAlign : (size + kAlign - 1) & ~(kAlign - 1);
    for (Block* b = g_head; b != nullptr; b = b->next) {
        if (!b->free || b->size < size) {
            continue;
        }
        if (b->size >= size + kHeader + kAlign) {
            auto* rest = reinterpret_cast<Block*>(static_cast<std::byte*>(payload(b)) + size);
            *rest = Block{.size = b->size - size - kHeader, .free = true, .next = b->next};
            b->size = size;
            b->next = rest;
        }
        b->free = false;
        return payload(b);
    }
    return nullptr;
}

void free(void* p) {
    if (p == nullptr) {
        return;
    }
    header(p)->free = true;
    for (Block* b = g_head; b != nullptr; b = b->next) {
        while (b->free && b->next != nullptr && b->next->free) {
            b->size += kHeader + b->next->size;
            b->next = b->next->next;
        }
    }
}

void* calloc(std::size_t count, std::size_t size) {
    if (size != 0 && count > SIZE_MAX / size) {
        return nullptr;
    }
    auto* p = static_cast<std::byte*>(malloc(count * size));
    if (p != nullptr) {
        for (std::size_t i = 0; i < count * size; ++i) {
            p[i] = std::byte{0};
        }
    }
    return p;
}

void* realloc(void* p, std::size_t size) {
    if (p == nullptr) {
        return malloc(size);
    }
    const std::size_t old = header(p)->size;
    if (size <= old) {
        return p;
    }
    void* q = malloc(size);
    if (q != nullptr) {
        memcpy(q, p, old);
        free(p);
    }
    return q;
}

}  // extern "C"
// NOLINTEND(readability-identifier-naming)
