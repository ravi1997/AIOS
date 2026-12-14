// M5.39/M5.40: held-out evaluation of the intent classifier, slot tagger and command completer, with
// pinned accuracy floors.
#include <optional>
#include <string>
#include <string_view>

#include <doctest/doctest.h>

#include "aios/nn/command_completer.hpp"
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

TEST_CASE("any completer can be scored on the held-out lines, refusals counting as misses (M5.47a)") {
    const CommandCompleter builtin = CommandCompleter::train_default();
    const EvalScore good = evaluate_completer([&](std::string_view line) -> std::optional<std::string> {
        const auto c = builtin.complete(line);
        return c ? std::optional<std::string>(c->text) : std::nullopt;
    });
    CHECK(good.model == "command_completer");
    CHECK(good.correct == evaluate_default_models()[2].correct);
    CHECK(good.total == 21);
    CHECK(good.floor == 20);
    CHECK(good.passes());

    const EvalScore refuses = evaluate_completer([](std::string_view) { return std::optional<std::string>{}; });
    CHECK(refuses.correct == 0);
    CHECK_FALSE(refuses.passes());
    const EvalScore runs_on = evaluate_completer([](std::string_view) { return std::optional<std::string>{"x"}; });
    CHECK(runs_on.correct == 0);
}

TEST_CASE("the completer eval set has a fixed hash, so an activation can name what it was scored on") {
    CHECK(completer_eval_set_hash() == completer_eval_set_hash());
    CHECK(completer_eval_set_hash() != 0);
}
