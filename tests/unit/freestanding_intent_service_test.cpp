// M5.51: the intent service's answers equal the hosted IntentClassifier and SlotTagger.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include <doctest/doctest.h>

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
