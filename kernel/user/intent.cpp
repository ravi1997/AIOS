// The whole native intent reading as an unprivileged user program (roadmap M5.35): the baked intent
// classifier (M5.24b) and slot tagger (M5.34) read a fixed request, and the program prints the kind
// and the goal it names over its console capability. It exits with 1000 * kind + goal, or 1 if
// either model's weights do not hash to the trained model's hash. Built -mno-avx -ffp-contract=off
// like aios-user-classify, so the result is bit-identical to the hosted IntentParser.

#include "aios/nn/freestanding/intent.hpp"

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/slots.hpp"
#include "aios/user/sys.hpp"

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t /*unused*/) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay,cppcoreguidelines-pro-bounds-constant-array-index)
    namespace fs = aios::nn::fs;
    namespace user = aios::user;
    constexpr char kRequest[] = "cancel goal 42";
    constexpr std::size_t kMaxTokens = 16;
    const fs::IntentModel intent = fs::intent_model();
    const fs::SlotModel slots = fs::slot_model();
    if (fs::param_hash(intent.layers, fs::IntentModel::kLayers) != fs::kIntentModelHash ||
        fs::param_hash(slots.layers, fs::SlotModel::kLayers) != fs::kSlotModelHash) {
        (void)user::print(console, "AIOS user: intent model weights do not match their hash\n");
        return 1;
    }
    const std::size_t kind = fs::classify_intent(kRequest, sizeof kRequest - 1);
    fs::TextSpan tokens[kMaxTokens];
    std::uint8_t tags[kMaxTokens];
    fs::SlotSpans found;
    if (!fs::extract_slots(kRequest, sizeof kRequest - 1, tokens, tags, kMaxTokens, found) || !found.has_goal ||
        kind != 4) {
        (void)user::print(console, "AIOS user: 'cancel goal 42' was not read as cancelling a goal\n");
        return 2;
    }
    // "... for goal <n>\n", the digits written on the stack.
    char line[] = "AIOS user: 'cancel goal 42' is a cancel request for goal                     ";
    std::size_t at = sizeof "AIOS user: 'cancel goal 42' is a cancel request for goal " - 1;
    char digits[20];
    std::size_t n = 0;
    std::uint64_t g = found.goal;
    do {
        digits[n++] = static_cast<char>('0' + (g % 10));
        g /= 10;
    } while (g != 0);
    while (n > 0) {
        line[at++] = digits[--n];
    }
    line[at++] = '\n';
    if (user::debug_write(console, line, at) != user::SysError::Ok) {
        return 1;
    }
    return (1000 * kind) + found.goal;
    // NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay,cppcoreguidelines-pro-bounds-constant-array-index)
}
