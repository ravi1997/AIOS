// The native command completer as an unprivileged user program (roadmap M5.43): the baked
// CommandCompleter (M5.42b) completes the fixed prefix "hist" and prints the line over its console
// capability. It exits with 1700 + the number of characters it added (so 1703 for "ory"), 1 if it
// could not print, 2 if the completion is not the hosted one, or 3 if the baked weights do not hash to
// the trained model's hash (M5.48). Built -mno-avx -ffp-contract=off like
// aios-user-intent, so the completion is bit-identical to the hosted CommandCompleter.

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/completer_model.hpp"
#include "aios/nn/freestanding/transformer.hpp"
#include "aios/user/sys.hpp"

namespace {

namespace fs = aios::nn::fs;

// A user program has one 4 KiB stack page, and the full 24-position KV cache alone is 4.5 KiB. A
// 9-position window holds '\n', "hist" and "ory" and completes exactly like the full model.
// TODO(roadmap M7.1): larger user stacks would let it use the whole window.
constexpr fs::TransformerRef kModel = fs::with_context(fs::completer_model(), 9);
constexpr std::size_t kStackBytes = (fs::kv_floats(kModel) + fs::complete_floats(kModel)) * sizeof(float);
static_assert(kStackBytes <= 3328, "the completer's buffers must leave room for calls on the stack page");

}  // namespace

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t /*unused*/) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay,cppcoreguidelines-pro-bounds-constant-array-index)
    namespace user = aios::user;
    constexpr char kPrefix[] = "hist";
    if (fs::model_file_hash(fs::completer_model()) != fs::kCompleterModelHash) {
        (void)user::print(console, "AIOS user: completer weights do not match their hash\n");
        return 3;
    }
    // Left uninitialised on purpose: complete() writes every float before reading it, and zeroing
    // could compile to a memset call, which a user image cannot link.
    float kv[fs::kv_floats(kModel)];
    float work[fs::complete_floats(kModel)];
    char rest[8];
    float confidence = 0.0F;
    const long n =
        fs::complete(kModel, static_cast<const char*>(fs::kCompleterAlphabet), sizeof fs::kCompleterAlphabet - 1,
                     kPrefix, sizeof kPrefix - 1, kv, work, rest, sizeof rest, &confidence);
    if (n != 3 || rest[0] != 'o' || rest[1] != 'r' || rest[2] != 'y') {
        (void)user::print(console, "AIOS user: 'hist' did not complete to 'history'\n");
        return 2;
    }
    char line[] = "AIOS user: 'hist' completes to 'hist          ";
    std::size_t at = sizeof "AIOS user: 'hist' completes to 'hist" - 1;
    for (long i = 0; i < n; ++i) {
        line[at++] = rest[i];
    }
    line[at++] = '\'';
    line[at++] = '\n';
    if (user::debug_write(console, line, at) != user::SysError::Ok) {
        return 1;
    }
    return 1700 + static_cast<std::uint64_t>(n);
    // NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay,cppcoreguidelines-pro-bounds-constant-array-index)
}
