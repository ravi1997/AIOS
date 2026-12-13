// M5.44b: `complete` runs registered candidate completers in shadow and `shadow` lists where they
// disagree with the active one. A candidate never answers the user and never acts.

#include <cstdint>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/command_completer.hpp"
#include "aios/nn/model_file.hpp"
#include "aios/shell/shell.hpp"

using aios::shell::Shell;

namespace {
bool has(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

/// The default architecture with untrained weights: it disagrees with the built-in completer.
std::vector<std::uint8_t> untrained_completer() {
    return aios::nn::save_model(
        aios::nn::TinyTransformer(aios::nn::CommandCompleter::train_default().model().config(), 99));
}
}  // namespace

TEST_CASE("with no candidates there is nothing to shadow") {
    Shell sh;
    CHECK(has(sh.handle("complete hist"), "suggestion: history"));
    CHECK(sh.handle("shadow") == "no shadow disagreements\n");
}

TEST_CASE("a disagreeing candidate is recorded but the suggestion is still the active model's") {
    Shell sh;
    REQUIRE(sh.add_completer_file(2, untrained_completer()).has_value());
    const auto out = sh.handle("complete hist");
    CHECK(has(out, "suggestion: history"));
    CHECK(has(out, "completer v1"));
    CHECK(!has(out, "completer v2"));

    const auto log = sh.handle("shadow");
    CHECK(has(log, "1 shadow disagreement"));
    CHECK(has(log, "'hist'"));
    CHECK(has(log, "v1 'history'"));
    CHECK(has(log, "completer v2"));
    CHECK(sh.models().active("completer")->version == 1);  // NOLINT(bugprone-unchecked-optional-access)
}

TEST_CASE("after a swap the old active model becomes the shadow") {
    Shell sh;
    REQUIRE(sh.add_completer_file(2, untrained_completer()).has_value());
    REQUIRE(has(sh.handle("model use completer 2"), "completer v2 is active"));
    CHECK(has(sh.handle("complete hist"), "completer v2"));
    const auto log = sh.handle("shadow");
    CHECK(has(log, "1 shadow disagreement"));
    CHECK(has(log, "completer v1 'history'"));
}

TEST_CASE("every complete adds its disagreements, in order, and help names the command") {
    Shell sh;
    REQUIRE(sh.add_completer_file(2, untrained_completer()).has_value());
    (void)sh.handle("complete hist");
    (void)sh.handle("complete do r");
    const auto log = sh.handle("shadow");
    CHECK(has(log, "2 shadow disagreements"));
    CHECK(log.find("'hist'") < log.find("'do r'"));
    CHECK(has(sh.handle("help"), "shadow"));
}

TEST_CASE("candidates still run in shadow when the active model refuses the prefix") {
    Shell sh;
    auto config = aios::nn::CommandCompleter::train_default().model().config();
    config.max_seq = 3;  // takes prefixes of at most one character
    REQUIRE(sh.add_completer_file(2, aios::nn::save_model(aios::nn::TinyTransformer(config, 7))).has_value());
    REQUIRE(has(sh.handle("model use completer 2"), "completer v2 is active"));
    CHECK(sh.handle("complete hist") == "no suggestion for that prefix\n");
    const auto log = sh.handle("shadow");
    CHECK(has(log, "1 shadow disagreement"));
    CHECK(has(log, "completer v2 '(no answer)'"));
    CHECK(has(log, "completer v1 'history'"));
}
