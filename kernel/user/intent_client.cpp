// A client of the intent service (roadmap M5.51). rdi is the console, rsi the intent domain's
// service endpoint (Send). Sends a one-way request (which must not stop the server), checks that
// the service names the trained models and their eval sets (M5.55), reads "cancel goal 42" and a
// move request, checks that a line with too many words is refused and that the server counted
// every read (M5.56), then stops the server. Exits 1000 * kind + goal for "cancel goal 42" (4042), or 10 + the step
// that failed.

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/intent_service.hpp"
#include "aios/user/sys.hpp"

namespace user = aios::user;
namespace svc = aios::nn::fs::intent_service;

namespace {

template <std::size_t N>
svc::Request request(const char (&text)[N]) noexcept {
    svc::Request req;
    req.length = N - 1;
    for (std::size_t i = 0; i + 1 < N && i < svc::kMaxText; ++i) {
        req.text[i] = text[i];  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
    }
    return req;
}

bool read(std::uint64_t service, const svc::Request& req, svc::Reply& out) noexcept {
    user::Message answer;
    if (user::call(service, user::Message::of(svc::kReadTag, req), answer) != user::SysError::Ok) {
        return false;
    }
    auto r = answer.as<svc::Reply>(svc::kReadTag);
    if (!r) {
        return false;
    }
    out = *r;
    return true;
}

// Writes the decimal digits of v at line[at...] and returns the new end.
std::size_t put_decimal(char* line, std::size_t at, std::uint64_t v) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-constant-array-index)
    char digits[20];
    std::size_t n = 0;
    do {
        digits[n++] = static_cast<char>('0' + (v % 10));
        v /= 10;
    } while (v != 0);
    while (n > 0) {
        line[at++] = digits[--n];
    }
    return at;
    // NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-pointer-arithmetic,cppcoreguidelines-pro-bounds-constant-array-index)
}

}  // namespace

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t service) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay,cppcoreguidelines-pro-bounds-pointer-arithmetic)
    if (user::send(service, user::Message::of(svc::kReadTag, request("find the budget"))) != user::SysError::Ok) {
        return 10;
    }
    // M5.55: the service names the models it runs and the held-out sets they were scored against.
    user::Message named;
    if (user::call(service, user::Message::of(svc::kInfoTag, std::uint64_t{0}), named) != user::SysError::Ok) {
        return 16;
    }
    const auto info = named.as<svc::Info>(svc::kInfoTag);
    if (!info || info->classifier_hash != aios::nn::fs::kIntentModelHash ||
        info->slot_tagger_hash != aios::nn::fs::kSlotModelHash ||
        info->intent_eval_set_hash != svc::kIntentEvalSetHash || info->slot_eval_set_hash != svc::kSlotEvalSetHash ||
        info->intent_eval_floor != svc::kIntentEvalFloor || info->slot_eval_floor != svc::kSlotEvalFloor) {
        return 17;
    }
    // M5.66: and which rule its slot confidences follow.
    if (info->slot_confidence_rule != svc::kSlotConfidenceRule || info->reserved != 0) {
        return 23;
    }
    (void)user::print(console,
                      "AIOS user: intent service runs the trained classifier and slot tagger (eval floors 32, 62)\n");
    svc::Reply r;
    if (!read(service, request("cancel goal 42"), r) || !svc::valid(r, sizeof "cancel goal 42" - 1) || r.kind != 4 ||
        r.has_goal == 0) {
        return 11;
    }
    // M5.54: the reply carries the classifier's confidence, a probability.
    const float confidence = __builtin_bit_cast(float, r.confidence_bits);
    if (!(confidence > 0.0F && confidence <= 1.0F)) {
        return 15;
    }
    char line[] = "AIOS user: 'cancel goal 42' is a cancel request for goal                     ";
    std::size_t at = put_decimal(line, sizeof "AIOS user: 'cancel goal 42' is a cancel request for goal " - 1, r.goal);
    line[at++] = '\n';
    (void)user::debug_write(console, line, at);
    const std::uint64_t status = (1000 * std::uint64_t{r.kind}) + r.goal;

    constexpr char kMove[] = "move ~/downloads/a.pdf into ~/docs";
    // The spans come from the peer: check them without overflow before forming any pointer.
    if (!read(service, request(kMove), r) || !svc::valid(r, sizeof kMove - 1) || r.object_len == 0 ||
        r.destination_len == 0) {
        return 12;
    }
    // M5.61: the found slots carry the tagger's confidence, a probability; the absent goal has none.
    const auto probability = [](std::uint32_t bits) {
        const float p = __builtin_bit_cast(float, bits);
        return p > 0.0F && p <= 1.0F;
    };
    if (!probability(r.object_confidence_bits) || !probability(r.destination_confidence_bits) ||
        r.goal_confidence_bits != 0) {
        return 22;
    }
    (void)user::print(console, "AIOS user: intent service: move '");
    (void)user::debug_write(console, kMove + r.object_begin, r.object_len);
    (void)user::print(console, "' to '");
    (void)user::debug_write(console, kMove + r.destination_begin, r.destination_len);
    (void)user::print(console, "'\n");

    if (!read(service, request("a b c d e f g h i j k l m n o p q"), r) || r.status != svc::kRefused) {
        return 13;
    }
    (void)user::print(console, "AIOS user: intent service refused a line with too many words\n");
    // M5.56: a read whose payload is not a Request is malformed, and the server counted every read
    // above: the one-way request and two answers, the refusal and this one. Info is not counted.
    user::Message bad;
    if (user::call(service, user::Message::of(svc::kReadTag, std::uint64_t{0}), bad) != user::SysError::Ok) {
        return 18;
    }
    const auto rejected = bad.as<svc::Reply>(svc::kReadTag);
    if (!rejected || rejected->status != svc::kBadRequest) {
        return 18;
    }
    // M5.62: a tag the server does not know is refused under that same tag and counted as malformed.
    constexpr std::uint64_t kUnknownTag = 0x1A7E'00FF;
    user::Message unknown;
    if (user::call(service, user::Message::of(kUnknownTag, std::uint64_t{0}), unknown) != user::SysError::Ok) {
        return 21;
    }
    const auto unknown_reply = unknown.as<svc::Reply>(kUnknownTag);
    if (!unknown_reply || unknown_reply->status != svc::kBadRequest) {
        return 21;
    }
    (void)user::print(console, "AIOS user: intent service refused an unknown tag as malformed\n");
    user::Message counted;
    if (user::call(service, user::Message::of(svc::kStatsTag, std::uint64_t{0}), counted) != user::SysError::Ok) {
        return 19;
    }
    const auto stats = counted.as<aios::nn::fs::ServiceStats>(svc::kStatsTag);
    if (!stats || stats->answered != 3 || stats->refused != 1 || stats->malformed != 2) {
        return 20;
    }
    (void)user::print(console, "AIOS user: intent service counted 3 answered, 1 refused, 2 malformed\n");
    user::Message done;
    if (user::call(service, user::Message::of(svc::kStopTag, std::uint64_t{0}), done) != user::SysError::Ok) {
        return 14;
    }
    return status;
    // NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay,cppcoreguidelines-pro-bounds-pointer-arithmetic)
}
