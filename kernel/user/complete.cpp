// The native command completer as an unprivileged service (roadmap M5.43, M5.45): the baked
// CommandCompleter (M5.42b) answers completion requests (aios/nn/freestanding/complete_service.hpp)
// on its service endpoint, the 3 best on kTopTag (M5.52b), and names its model on kInfoTag (M5.50), until a client
// sends kStopTag. rdi is the console, rsi the service endpoint (Receive). A one-way Send gets no answer and does not
// stop it. Exits 0 after a stop (the tag alone; its payload is ignored), 1 if Recv failed, or 3 if the baked weights do
// not hash to the trained model's hash (M5.48), before it answers anything. Built -mno-avx -ffp-contract=off like
// aios-user-intent, so every answer is bit-identical to the hosted CommandCompleter. Since M5.46c3 it serves the
// Q8_0 completer (completer_q8_model.hpp, 20/21 held out like the F32 one), bit-identical to the hosted
// Q8Transformer, and Info names its GGUF Q8_0 file; only the F32 embeddings and gains are linked in.

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/complete_service.hpp"
#include "aios/nn/freestanding/completer_q8_model.hpp"
#include "aios/nn/freestanding/gguf_hash.hpp"
#include "aios/nn/freestanding/q8_transformer.hpp"
#include "aios/user/sys.hpp"

namespace {

namespace fs = aios::nn::fs;
namespace svc = aios::nn::fs::completion;

// User programs have four 4 KiB stack pages above a guard page (M6.17), so the full 24-position
// window fits: the KV cache is 4.5 KiB and the step buffers under 2 KiB.
constexpr fs::Q8TransformerRef kModel = fs::completer_q8_model();
static_assert(fs::q8_shapes_ok(kModel));
constexpr std::size_t kStackBytes = (fs::kv_floats(kModel) + fs::complete_floats(kModel)) * sizeof(float);
static_assert(kStackBytes <= 12 * 1024, "the completer's buffers must leave room for calls on the stack");

}  // namespace

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t service) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
    namespace user = aios::user;
    // M5.46d: the weights must be the GGUF Q8_0 file Info names, as M5.48 checked the F32 file.
    if (fs::gguf_q8_file_hash(kModel) != fs::kCompleterQ8FileHash) {
        (void)user::print(console, "AIOS user: completer weights do not match their hash\n");
        return 3;
    }
    // Left uninitialised on purpose: complete() writes every float before reading it, and zeroing
    // could compile to a memset call, which a user image cannot link.
    float kv[fs::kv_floats(kModel)];
    float work[fs::complete_floats(kModel)];
    fs::ServiceStats stats;  // M5.56
    user::Message m;
    for (;;) {
        if (user::recv(service, m) != user::SysError::Ok) {
            return 1;
        }
        if (m.tag == svc::kStopTag) {  // the tag alone stops it; any payload is ignored
            (void)user::reply(user::Message::of(svc::kStopTag, std::uint64_t{0}));
            return 0;
        }
        if (m.tag == svc::kInfoTag) {  // M5.50: which model answers, and what it was scored on
            (void)user::reply(user::Message::of(svc::kInfoTag, svc::info(kModel)));
            continue;
        }
        if (m.tag == svc::kStatsTag) {  // M5.56: what it answered, refused and could not parse
            (void)user::reply(user::Message::of(svc::kStatsTag, stats));
            continue;
        }
        if (!svc::known_tag(m.tag)) {  // M5.62: refused under its own tag, not parsed as work
            const svc::Reply unknown{};
            fs::count(stats, unknown.status);
            (void)user::reply(user::Message::of(m.tag, unknown));
            continue;
        }
        if (m.tag == svc::kTopTag) {                               // M5.52b: the k best completions in one reply
            const auto top = m.as<svc::TopRequest>(svc::kTopTag);  // M5.58: the request names k
            const svc::TopReply t = top ? svc::answer_top(kModel, static_cast<const char*>(fs::kCompleterAlphabet),
                                                          sizeof fs::kCompleterAlphabet - 1, *top, kv, work)
                                        : svc::TopReply{};
            fs::count(stats, t.status, t.steps);
            (void)user::reply(user::Message::of(svc::kTopTag, t));
            continue;
        }
        const auto req = m.as<svc::Request>(svc::kCompleteTag);
        const svc::Reply r = req ? svc::answer(kModel, static_cast<const char*>(fs::kCompleterAlphabet),
                                               sizeof fs::kCompleterAlphabet - 1, *req, kv, work)
                                 : svc::Reply{};
        fs::count(stats, r.status, r.steps);
        // A one-way Send owes no reply, so Reply fails: drop the answer and keep serving.
        (void)user::reply(user::Message::of(svc::kCompleteTag, r));
    }
    // NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay)
}
