// Links the freestanding NN inference with -nostdlib -static and no C or C++ runtime (roadmap M5.24a/b):
// any hosted dependency (malloc, memset, libstdc++, unwinder) fails the build. When run on x86-64
// Linux it exits with 10 + the small MLP's class (10 here), or 20 + the intent kind when the baked
// intent classifier does not say Cancel (4) for a Cancel sentence, or 30 when the slot tagger misses
// goal 42 in "cancel goal 42", or 40 when the baked command completer does not complete "hist" to
// "ory" (M5.42b); the test checks for 10.
#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/completer_model.hpp"
#include "aios/nn/freestanding/intent.hpp"
#include "aios/nn/freestanding/mlp.hpp"
#include "aios/nn/freestanding/slots.hpp"

// Plain arrays on purpose: no <array> or other library code in a no-runtime image.
// NOLINTBEGIN(cppcoreguidelines-pro-bounds-array-to-pointer-decay,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)

namespace {

// A 4 -> 3 -> 2 network: class 0 wins for this input (logits about 1.34 and -0.45).
constexpr float kW0[4 * 3] = {0.5F, -0.25F, 1.0F, 0.0F, 0.75F, -0.5F, 1.5F, 0.25F, 0.0F, -1.0F, 0.5F, 0.25F};
constexpr float kB0[3] = {0.0F, 0.1F, -0.1F};
constexpr float kW1[3 * 2] = {-1.0F, 1.0F, 0.5F, 0.5F, -0.25F, 0.75F};
constexpr float kB1[2] = {0.0F, 0.0F};
constexpr float kX[4] = {1.0F, 2.0F, -1.0F, 0.5F};
constexpr char kCancel[] = "cancel the running job";
constexpr char kGoal[] = "cancel goal 42";
constexpr char kHist[] = "hist";

constexpr aios::nn::fs::TransformerRef kCompleter = aios::nn::fs::completer_model();

}  // namespace

// Linux enters _start with rsp 16-byte aligned, not the 8 mod 16 of a call, so realign for SSE spills.
extern "C" [[noreturn]] __attribute__((force_align_arg_pointer)) void
_start() {  // NOLINT(bugprone-reserved-identifier,readability-identifier-naming)
    const aios::nn::fs::DenseRef layers[2] = {{.w = kW0, .b = kB0, .in = 4, .out = 3},
                                              {.w = kW1, .b = kB1, .in = 3, .out = 2}};
    float scratch[6];
    float logits[2];
    long code = 255;
    if (aios::nn::fs::mlp_forward(layers, 2, aios::nn::fs::Act::Tanh, kX, scratch, 6, logits)) {
        code = 10 + static_cast<long>(aios::nn::fs::argmax(logits, 2));
    }
    const std::size_t intent = aios::nn::fs::classify_intent(kCancel, sizeof kCancel - 1);
    if (intent != 4) {
        code = 20 + static_cast<long>(intent);
    }
    aios::nn::fs::TextSpan tokens[8];
    std::uint8_t tags[8];
    aios::nn::fs::SlotSpans slots;
    if (!aios::nn::fs::extract_slots(kGoal, sizeof kGoal - 1, tokens, tags, 8, slots) || !slots.has_goal ||
        slots.goal != 42) {
        code = 30;
    }
    // Left uninitialised on purpose: complete() writes every float before reading it, and zeroing
    // could compile to a memset call, which a no-runtime image cannot link.
    float kv[aios::nn::fs::kv_floats(kCompleter)];
    float work[aios::nn::fs::complete_floats(kCompleter)];
    char rest[8];
    float confidence = 0.0F;
    const long n = aios::nn::fs::complete(kCompleter, aios::nn::fs::kCompleterAlphabet,
                                          sizeof aios::nn::fs::kCompleterAlphabet - 1, kHist, sizeof kHist - 1, kv,
                                          work, rest, sizeof rest, &confidence);
    if (n != 3 || rest[0] != 'o' || rest[1] != 'r' || rest[2] != 'y') {
        code = 40;
    }
    asm volatile("syscall" : : "a"(60L), "D"(code) : "rcx", "r11", "memory");  // exit(code)
    __builtin_unreachable();
}
// NOLINTEND(cppcoreguidelines-pro-bounds-array-to-pointer-decay,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
