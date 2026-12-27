// M5.51: the intent service's answers equal the hosted IntentClassifier and SlotTagger.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include <doctest/doctest.h>

#include "aios/nn/eval.hpp"
#include "aios/nn/freestanding/intent_service.hpp"
#include "aios/nn/intent_classifier.hpp"
#include "aios/nn/slot_tagger.hpp"

using namespace aios::nn;
namespace svc = aios::nn::fs::intent_service;

static_assert(sizeof(svc::Request) <= 112 && sizeof(svc::Reply) <= 112, "each fits one IPC message");

namespace {

const IntentClassifier& trained() {
    static const IntentClassifier c = IntentClassifier::train_default();
    return c;
}

svc::Request request(std::string_view text, std::uint32_t length) {
    svc::Request req;
    for (std::size_t i = 0; i < text.size() && i < svc::kMaxText; ++i) {
        req.text[i] = text[i];  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
    }
    req.length = length;
    return req;
}

}  // namespace

TEST_CASE("the intent service reads a line like the hosted classifier and slot tagger (M5.51)") {
    for (const std::string_view t :
         {"", "cancel goal 42", "stop goal #15 now", "move ~/downloads/a.pdf into ~/docs", "find the budget",
          "why did goal 21 fail?", "how much disk space is left", "abort goal 99999999999999999999999",
          "group my pictures into folders by year", "send the minutes to the team"}) {
        CAPTURE(t);
        const svc::Reply r = svc::answer(request(t, static_cast<std::uint32_t>(t.size())));
        REQUIRE(r.status == svc::kOk);
        const auto hosted = trained().classify(t);
        CHECK(r.kind == static_cast<std::uint32_t>(hosted.kind));
        CHECK(r.confidence_bits == std::bit_cast<std::uint32_t>(hosted.confidence));  // M5.54
        const IntentSlots slots = SlotTagger::default_model().extract(t);
        CHECK(t.substr(r.object_begin, r.object_len) == slots.object);
        CHECK(t.substr(r.destination_begin, r.destination_len) == slots.destination);
        CHECK((r.has_goal != 0) == slots.goal.has_value());
        CHECK(r.object_confidence_bits == std::bit_cast<std::uint32_t>(slots.object_confidence));  // M5.61
        CHECK(r.destination_confidence_bits == std::bit_cast<std::uint32_t>(slots.destination_confidence));
        CHECK(r.goal_confidence_bits == std::bit_cast<std::uint32_t>(slots.goal_confidence));
        if (slots.goal) {
            CHECK(r.goal == *slots.goal);
        }
    }
}

TEST_CASE("the intent service refuses lines it cannot read in full (M5.51)") {
    CHECK(svc::answer(request("cancel goal 42", svc::kMaxText + 1)).status == svc::kBadRequest);
    const std::string many = "a b c d e f g h i j k l m n o p q";  // 17 tokens
    CHECK(svc::answer(request(many, static_cast<std::uint32_t>(many.size()))).status == svc::kRefused);
    CHECK(svc::Reply{}.status == svc::kBadRequest);
}

TEST_CASE("a client accepts only spans inside its own line, with no wraparound (M5.51 review)") {
    constexpr std::uint32_t kSize = 34;    // "move ~/downloads/a.pdf into ~/docs"
    CHECK(svc::span_ok(0, kSize, kSize));  // the whole line
    CHECK(svc::span_ok(kSize, 0, kSize));  // empty at the end
    CHECK(svc::span_ok(5, 17, kSize));
    CHECK_FALSE(svc::span_ok(kSize + 1, 0, kSize));         // begins past the end
    CHECK_FALSE(svc::span_ok(30, 5, kSize));                // runs past the end
    CHECK_FALSE(svc::span_ok(0xFFFF'FFF0U, 0x20U, kSize));  // begin + len wraps to 0x10
    CHECK_FALSE(svc::span_ok(1, 0xFFFF'FFFFU, kSize));      // wraps to 0
    svc::Reply r;
    CHECK_FALSE(svc::valid(r, kSize));  // the default is kBadRequest
    r.status = svc::kOk;
    r.object_begin = 5;
    r.object_len = 17;
    r.destination_begin = 28;
    r.destination_len = 6;
    CHECK(svc::valid(r, kSize));
    r.destination_begin = 0xFFFF'FFF0U;
    r.destination_len = 0x20U;
    CHECK_FALSE(svc::valid(r, kSize));
    r.destination_begin = 28;
    r.destination_len = 6;
    r.kind = 5;  // not an IntentKind
    CHECK_FALSE(svc::valid(r, kSize));
}

TEST_CASE("the intent service names its models and eval sets (M5.55)") {
    static_assert(sizeof(svc::Info) <= 112, "fits one IPC message");
    const svc::Info info = svc::info();
    CHECK(info.classifier_hash == trained().model_hash());
    CHECK(info.slot_tagger_hash == SlotTagger::default_model().model_hash());
    CHECK(info.intent_eval_set_hash == intent_eval_set_hash());
    CHECK(info.slot_eval_set_hash == slot_eval_set_hash());
    CHECK(info.intent_eval_floor == kIntentEvalFloor);
    CHECK(info.slot_eval_floor == kSlotEvalFloor);
    // The pinned set hashes are the hosted ones, and the two sets differ.
    CHECK(svc::kIntentEvalSetHash == intent_eval_set_hash());
    CHECK(svc::kSlotEvalSetHash == slot_eval_set_hash());
    CHECK(intent_eval_set_hash() != slot_eval_set_hash());
    CHECK(intent_eval_set_hash() != completer_eval_set_hash());
    // The floors are the ones the eval gate applies.
    const auto scores = evaluate_default_models();
    REQUIRE(scores.size() == 3);
    CHECK(scores[0].floor == kIntentEvalFloor);
    CHECK(scores[1].floor == kSlotEvalFloor);
}
