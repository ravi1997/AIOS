// A client of the completer service (roadmap M5.45). rdi is the console, rsi the completer's service
// endpoint (Send). Asks for "hist" and prints the completion, checks that a prefix outside the
// alphabet is refused and a malformed request is rejected, checks the server counted every request
// (M5.56), then stops the server. Exits 1700 + the
// characters added to "hist" (1703 for "ory"), or 10 + the step that failed. A 12-character prefix
// checks that the server uses the full window, then asks for the top 3 (M5.52b); it first asks which model answers
// (M5.50); one-way sends first check that they do not stop it.

#include <cstddef>
#include <cstdint>

#include "aios/nn/freestanding/complete_service.hpp"
#include "aios/nn/freestanding/completer_q8_model.hpp"
#include "aios/user/sys.hpp"

namespace user = aios::user;
namespace svc = aios::nn::fs::completion;

namespace {

bool ask(std::uint64_t service, const user::Message& request, svc::Reply& out) noexcept {
    user::Message answer;
    if (user::call(service, request, answer) != user::SysError::Ok) {
        return false;
    }
    auto r = answer.as<svc::Reply>(svc::kCompleteTag);
    if (!r) {
        return false;
    }
    out = *r;
    return true;
}

svc::Request request(const char* prefix, std::uint32_t length) noexcept {
    svc::Request req;
    req.length = length;
    for (std::uint32_t i = 0; i < length && i < svc::kMaxText; ++i) {
        req.prefix[i] = prefix
            [i];  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index,cppcoreguidelines-pro-bounds-pointer-arithmetic)
    }
    return req;
}

// M5.87: the window comes from the baked model, not a pinned 22; the exporter bakes only windows
// whose replies fit and that leave room for the 12-character prefix below.
constexpr std::uint32_t kMaxPrefix = static_cast<std::uint32_t>(aios::nn::fs::completer_q8_model().max_seq - 2);
static_assert(svc::service_window_ok(aios::nn::fs::completer_q8_model().max_seq));
static_assert(svc::kClientPrefix == 12, "the long-prefix check below sends 12 characters");

svc::TopRequest top_request(std::uint32_t k, const char* prefix, std::uint32_t length) noexcept {
    svc::TopRequest req;
    req.k = k;
    req.request = request(prefix, length);
    return req;
}

}  // namespace

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t service) noexcept {
    // NOLINTBEGIN(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay,cppcoreguidelines-pro-bounds-constant-array-index)
    // One-way requests, well formed or not, owe no reply: the server must keep serving after them.
    if (user::send(service, user::Message::of(svc::kCompleteTag, request("hist", 4))) != user::SysError::Ok ||
        user::send(service, user::Message::of(svc::kCompleteTag, std::uint64_t{4})) != user::SysError::Ok) {
        return 15;
    }
    // M5.50: the server names the model that answers; only the trained one is trusted here.
    user::Message named;
    if (user::call(service, user::Message::of(svc::kInfoTag, std::uint64_t{0}), named) != user::SysError::Ok) {
        return 16;
    }
    const auto info = named.as<svc::Info>(svc::kInfoTag);
    if (!info || info->model_hash != aios::nn::fs::kCompleterQ8FileHash ||
        info->eval_set_hash != svc::kCompleterEvalSetHash || info->eval_floor != svc::kCompleterEvalFloor ||
        info->max_prefix != kMaxPrefix || info->weights != svc::kWeightsQ8_0 || info->reserved != 0) {
        return 17;
    }
    (void)user::print(console, "AIOS user: completer service runs the trained Q8_0 model (eval floor 20)\n");
    svc::Reply r;
    if (!ask(service, user::Message::of(svc::kCompleteTag, request("hist", 4)), r) || r.status != svc::kOk ||
        r.length != 3 || r.rest[0] != 'o' || r.rest[1] != 'r' || r.rest[2] != 'y') {
        return 10;
    }
    char line[] = "AIOS user: completer over IPC: 'hist' completes to 'hist          ";
    std::size_t at = sizeof "AIOS user: completer over IPC: 'hist' completes to 'hist" - 1;
    for (std::uint32_t i = 0; i < r.length; ++i) {
        line[at++] = r.rest[i];
    }
    line[at++] = '\'';
    line[at++] = '\n';
    (void)user::debug_write(console, line, at);
    const std::uint32_t added = r.length;
    const std::uint32_t one_steps = r.steps;  // M5.63: what one completion of "hist" cost
    // M5.75: every model step a reply reported; the one-way "hist" above cost the same as this one,
    // and the malformed one-way send none.
    std::uint64_t steps_seen = std::uint64_t{one_steps} * 2;

    // A 12-character prefix needs a window of at least 14 positions: a 9-position one (M5.43) refuses it.
    if (!ask(service, user::Message::of(svc::kCompleteTag, request("say cancel g", 12)), r) || r.status != svc::kOk) {
        return 14;
    }
    steps_seen += r.steps;
    (void)user::print(console, "AIOS user: completer answered a 12-character prefix\n");
    // M5.52b: the 3 best completions of "hist"; the first is the one above.
    user::Message top_answer;
    if (user::call(service, user::Message::of(svc::kTopTag, top_request(svc::kTop, "hist", 4)), top_answer) !=
        user::SysError::Ok) {
        return 18;
    }
    const auto top = top_answer.as<svc::TopReply>(svc::kTopTag);
    // Every length comes from the peer: check them all before printing (svc::valid).
    if (!top || !svc::valid(*top) || top->count != svc::kTop || top->alternatives[0].length != added) {
        return 19;
    }
    steps_seen += top->steps;
    (void)user::print(console, "AIOS user: completer's top 3 for 'hist':");
    for (std::uint32_t i = 0; i < top->count; ++i) {
        const svc::Alternative& a = top->alternatives[i];
        (void)user::print(console, " 'hist");
        (void)user::debug_write(console, a.rest, a.length);
        (void)user::print(console, "'");
    }
    (void)user::print(console, "\n");
    // M5.63: the top 3 read the prompt once, so they cost fewer steps than three completions. The
    // counts come from the peer: bounded by the window and compared in 64 bits (M5.69).
    if (!svc::top_saves(*info, one_steps, top->steps, svc::kTop)) {
        return 25;
    }
    (void)user::print(console, "AIOS user: completer's top 3 for 'hist' took fewer model steps than 3 completions\n");
    if (!ask(service, user::Message::of(svc::kCompleteTag, request("DO", 2)), r) || r.status != svc::kRefused) {
        return 11;
    }
    steps_seen += r.steps;  // a refusal reports the steps it ran before refusing
    if (!ask(service, user::Message::of(svc::kCompleteTag, std::uint64_t{4}), r) || r.status != svc::kBadRequest) {
        return 12;
    }
    steps_seen += r.steps;
    (void)user::print(console, "AIOS user: completer refused 'DO' and rejected a malformed request\n");
    // M5.58: a request names k; k = 2 gets two alternatives, k = 0 is malformed.
    if (user::call(service, user::Message::of(svc::kTopTag, top_request(2, "hist", 4)), top_answer) !=
        user::SysError::Ok) {
        return 22;
    }
    const auto two = top_answer.as<svc::TopReply>(svc::kTopTag);
    if (!two || !svc::valid(*two) || two->count != 2 || two->alternatives[0].length != added) {
        return 22;
    }
    steps_seen += two->steps;
    if (user::call(service, user::Message::of(svc::kTopTag, top_request(0, "hist", 4)), top_answer) !=
        user::SysError::Ok) {
        return 23;
    }
    const auto none = top_answer.as<svc::TopReply>(svc::kTopTag);
    if (!none || none->status != svc::kBadRequest) {
        return 23;
    }
    steps_seen += none->steps;
    (void)user::print(console, "AIOS user: completer gave the top 2 when asked for 2 and rejected k = 0\n");

    // M5.62: a tag the server does not know is refused under that same tag and counted as malformed.
    constexpr std::uint64_t kUnknownTag = 0xC0'3E'00FF;
    user::Message unknown;
    if (user::call(service, user::Message::of(kUnknownTag, std::uint64_t{0}), unknown) != user::SysError::Ok) {
        return 24;
    }
    const auto unknown_reply = unknown.as<svc::Reply>(kUnknownTag);
    if (!unknown_reply || unknown_reply->status != svc::kBadRequest) {
        return 24;
    }
    steps_seen += unknown_reply->steps;
    (void)user::print(console, "AIOS user: completer refused an unknown tag as malformed\n");

    // M5.56: the server counted exactly the requests above: both one-way sends (one answered, one
    // malformed), the four answers, the refusal and the three malformed calls. Info is not counted.
    user::Message counted;
    if (user::call(service, user::Message::of(svc::kStatsTag, std::uint64_t{0}), counted) != user::SysError::Ok) {
        return 20;
    }
    const auto stats = counted.as<aios::nn::fs::ServiceStats>(svc::kStatsTag);
    if (!stats || stats->answered != 5 || stats->refused != 1 || stats->malformed != 4) {
        return 21;
    }
    (void)user::print(console, "AIOS user: completer service counted 5 answered, 1 refused, 4 malformed\n");
    // M5.75: and the model steps its replies reported, in total.
    if (stats->model_steps != steps_seen || steps_seen == 0) {
        return 26;
    }
    (void)user::print(console, "AIOS user: completer service's step total matches its replies\n");

    user::Message done;
    if (user::call(service, user::Message::of(svc::kStopTag, std::uint64_t{0}), done) != user::SysError::Ok) {
        return 13;
    }
    return 1700 + std::uint64_t{added};
    // NOLINTEND(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,cppcoreguidelines-pro-bounds-array-to-pointer-decay,cppcoreguidelines-pro-bounds-constant-array-index)
}
