// The native intent classifier as an unprivileged user program (roadmap M5.24c). It runs the baked
// freestanding model (aios/nn/freestanding) on a fixed request, prints the intent over its console
// capability, and exits with 40 + the IntentKind index, or 1 if the baked weights do not hash to
// the trained model's hash. User domains have SSE/SSE2 (per-thread FXSAVE) but not AVX, and the image
// is built with -mno-avx -ffp-contract=off, so the result is bit-identical to the hosted classifier.

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/intent.hpp"
#include "aios/user/sys.hpp"

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t /*unused*/) noexcept {
    namespace fs = aios::nn::fs;
    namespace user = aios::user;
    constexpr char kRequest[] = "cancel the running job";
    const fs::IntentModel model = fs::intent_model();
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-array-to-pointer-decay)
    if (fs::param_hash(model.layers, fs::IntentModel::kLayers) != fs::kIntentModelHash) {
        (void)user::print(console, "AIOS user: intent model weights do not match their hash\n");
        return 1;
    }
    const std::size_t kind = fs::classify_intent(kRequest, sizeof kRequest - 1);
    user::SysError printed = user::SysError::Ok;
    switch (kind) {
        case 0: printed = user::print(console, "AIOS user: 'cancel the running job' is a find request\n"); break;
        case 1: printed = user::print(console, "AIOS user: 'cancel the running job' is an organize request\n"); break;
        case 2: printed = user::print(console, "AIOS user: 'cancel the running job' is a status request\n"); break;
        case 3: printed = user::print(console, "AIOS user: 'cancel the running job' is an explain request\n"); break;
        default: printed = user::print(console, "AIOS user: 'cancel the running job' is a cancel request\n"); break;
    }
    return printed == user::SysError::Ok ? 40 + kind : 1;
}
