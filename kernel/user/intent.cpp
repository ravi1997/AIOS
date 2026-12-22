// The native intent reading as an unprivileged service (roadmap M5.35, M5.51): the baked intent
// classifier (M5.24b) and slot tagger (M5.34) read each line a client sends with kReadTag
// (aios/nn/freestanding/intent_service.hpp) and reply with the kind and the slots, until a client
// sends kStopTag. kInfoTag answers which models and eval sets it serves (M5.55). rdi is the console, rsi the service
// endpoint (Receive). A one-way Send gets no answer and does not stop it. Exits 0 after a stop, 1 if either model's
// weights do not hash to the trained model's hash (before it answers anything), or 2 if Recv failed. Built -mno-avx
// -ffp-contract=off like aios-user-classify, so every answer is bit-identical to the hosted
// IntentParser.

#include "aios/nn/freestanding/intent.hpp"

#include <cstdint>

#include "aios/nn/freestanding/intent_service.hpp"
#include "aios/nn/freestanding/slots.hpp"
#include "aios/user/sys.hpp"

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t service) noexcept {
    namespace fs = aios::nn::fs;
    namespace svc = aios::nn::fs::intent_service;
    namespace user = aios::user;
    const fs::IntentModel intent = fs::intent_model();
    const fs::SlotModel slots = fs::slot_model();
    if (fs::param_hash(intent.layers, fs::IntentModel::kLayers) != fs::kIntentModelHash ||
        fs::param_hash(slots.layers, fs::SlotModel::kLayers) != fs::kSlotModelHash) {
        (void)user::print(console, "AIOS user: intent model weights do not match their hash\n");
        return 1;
    }
    fs::ServiceStats stats;  // M5.56
    user::Message m;
    for (;;) {
        if (user::recv(service, m) != user::SysError::Ok) {
            return 2;
        }
        if (m.tag == svc::kStopTag) {  // the tag alone stops it; any payload is ignored
            (void)user::reply(user::Message::of(svc::kStopTag, std::uint64_t{0}));
            return 0;
        }
        if (m.tag == svc::kInfoTag) {  // any payload
            (void)user::reply(user::Message::of(svc::kInfoTag, svc::info()));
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
        const auto req = m.as<svc::Request>(svc::kReadTag);
        const svc::Reply r = req ? svc::answer(*req) : svc::Reply{};
        fs::count(stats, r.status);
        // A one-way Send owes no reply, so Reply fails: drop the answer and keep serving.
        (void)user::reply(user::Message::of(svc::kReadTag, r));
    }
}
