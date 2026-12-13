// M5.39/M5.40: held-out evaluation of the intent classifier, slot tagger and command completer, with
// pinned accuracy floors.
#include <string>

#include <doctest/doctest.h>

#include "aios/nn/eval.hpp"

using namespace aios::nn;

TEST_CASE("every default model is scored on its held-out set and meets its floor") {
    const auto scores = evaluate_default_models();
    REQUIRE(scores.size() == 3);
    CHECK(scores[0].model == "intent_classifier");
    CHECK(scores[1].model == "slot_tagger");
    CHECK(scores[2].model == "command_completer");
    for (const auto& s : scores) {
        CAPTURE(s.model);
        CAPTURE(s.correct);
        CHECK(s.total >= 20);  // a real sample, not a handful
        CHECK(s.floor <= s.total);
        CHECK(s.passes());
    }
}

TEST_CASE("evaluation is deterministic") {
    const auto a = evaluate_default_models();
    const auto b = evaluate_default_models();
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i].correct == b[i].correct);
    }
}

TEST_CASE("a score below its floor fails, and the report says so") {
    const EvalScore low{.model = "m", .correct = 3, .total = 10, .floor = 4};
    CHECK_FALSE(low.passes());
    const std::string json = to_json(std::vector<EvalScore>{low});
    CHECK(json.find("\"passes\":false") != std::string::npos);
    CHECK(json.find("\"model\":\"m\"") != std::string::npos);
}
