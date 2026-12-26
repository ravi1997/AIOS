// M5.56: the NN services count what they answered, refused and could not parse.
#include <cstdint>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/freestanding/complete_service.hpp"
#include "aios/nn/freestanding/intent_service.hpp"
#include "aios/nn/freestanding/service_stats.hpp"

namespace fs = aios::nn::fs;

static_assert(sizeof(fs::ServiceStats) <= 112, "fits one IPC message");

TEST_CASE("ServiceStats sorts each reply status into one count (M5.56)") {
    fs::ServiceStats s;
    CHECK(s.answered == 0);
    CHECK(s.refused == 0);
    CHECK(s.malformed == 0);
    fs::count(s, fs::kServiceOk);
    fs::count(s, fs::kServiceOk);
    fs::count(s, fs::kServiceRefused);
    fs::count(s, fs::kServiceBadRequest);
    fs::count(s, 7);  // an unknown status is never an answer
    CHECK(s.answered == 2);
    CHECK(s.refused == 1);
    CHECK(s.malformed == 2);
    // Both services use the shared status codes, so one counter serves both.
    CHECK(fs::completion::kOk == fs::kServiceOk);
    CHECK(fs::completion::kRefused == fs::kServiceRefused);
    CHECK(fs::completion::kBadRequest == fs::kServiceBadRequest);
    CHECK(fs::intent_service::kOk == fs::kServiceOk);
    CHECK(fs::intent_service::kRefused == fs::kServiceRefused);
    CHECK(fs::intent_service::kBadRequest == fs::kServiceBadRequest);
    // Each service has its own stats tag, distinct from its other tags.
    CHECK(fs::completion::kStatsTag != fs::completion::kInfoTag);
    CHECK(fs::completion::kStatsTag != fs::completion::kTopTag);
    CHECK(fs::intent_service::kStatsTag != fs::intent_service::kInfoTag);
    CHECK(fs::intent_service::kStatsTag != fs::intent_service::kStopTag);
}

TEST_CASE("the intent service's counts follow the statuses of its answers (M5.56)") {
    namespace svc = fs::intent_service;
    const auto request = [](std::string_view text, std::uint32_t length) {
        svc::Request req;
        for (std::size_t i = 0; i < text.size() && i < svc::kMaxText; ++i) {
            req.text[i] = text[i];  // NOLINT(cppcoreguidelines-pro-bounds-constant-array-index)
        }
        req.length = length;
        return req;
    };
    fs::ServiceStats s;
    for (const std::string_view line : {"cancel goal 42", "find the budget", "a b c d e f g h i j k l m n o p q"}) {
        fs::count(s, svc::answer(request(line, static_cast<std::uint32_t>(line.size()))).status);
    }
    fs::count(s, svc::answer(request("x", svc::kMaxText + 1)).status);
    CHECK(s.answered == 2);
    CHECK(s.refused == 1);
    CHECK(s.malformed == 1);
}

TEST_CASE("each NN service knows exactly its own tags (M5.62)") {
    namespace completion = fs::completion;
    namespace intent = fs::intent_service;
    for (const std::uint64_t tag : {completion::kCompleteTag, completion::kStopTag, completion::kInfoTag,
                                    completion::kTopTag, completion::kStatsTag}) {
        CHECK(completion::known_tag(tag));
        CHECK_FALSE(intent::known_tag(tag));
    }
    for (const std::uint64_t tag : {intent::kReadTag, intent::kStopTag, intent::kInfoTag, intent::kStatsTag}) {
        CHECK(intent::known_tag(tag));
        CHECK_FALSE(completion::known_tag(tag));
    }
    for (const std::uint64_t tag : {std::uint64_t{0}, std::uint64_t{0xC0'3E'0006}, std::uint64_t{0x1A7E'0005}}) {
        CHECK_FALSE(completion::known_tag(tag));
        CHECK_FALSE(intent::known_tag(tag));
    }
    // An unknown tag is answered with a default reply, which is malformed and counted so.
    fs::ServiceStats s;
    fs::count(s, completion::Reply{}.status);
    fs::count(s, intent::Reply{}.status);
    CHECK(s.malformed == 2);
}
