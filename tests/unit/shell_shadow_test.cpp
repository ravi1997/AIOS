// M5.44b: `complete` runs registered candidate completers in shadow and `shadow` lists where they
// disagree with the active one. A candidate never answers the user and never acts.

#include <cstddef>
#include <cstdint>
#include <span>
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

/// The built-in completer with one output weight's lowest bit flipped: another model file that
/// completes like the built-in, so it passes the eval gate on `model use` (M5.47b).
std::vector<std::uint8_t> nudged_completer() {
    auto file = aios::nn::save_model(aios::nn::CommandCompleter::train_default().model());
    file[file.size() - 12] ^= 1U;  // w_out's last weight sits just before the 8-byte checksum
    std::uint64_t sum = aios::nn::fnv1a64(std::span(file).first(file.size() - 8));
    for (std::size_t i = file.size() - 8; i < file.size(); ++i, sum >>= 8U) {
        file[i] = static_cast<std::uint8_t>(sum & 0xffU);
    }
    return file;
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

TEST_CASE("after a swap the shadows are compared with the new active model") {
    Shell sh;
    REQUIRE(sh.add_completer_file(2, nudged_completer()).has_value());
    REQUIRE(sh.add_completer_file(3, untrained_completer()).has_value());
    REQUIRE(has(sh.handle("model use completer 2"), "completer v2 is active"));
    CHECK(has(sh.handle("complete hist"), "completer v2"));
    const auto log = sh.handle("shadow");
    CHECK(has(log, "1 shadow disagreement"));  // v1, now a shadow, agrees; untrained v3 does not
    CHECK(has(log, "completer v2 'history' but completer v3"));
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

TEST_CASE("a candidate that refuses the prefix is logged as giving no answer") {
    // Since M5.47b `model use` only activates a completer that passes the held-out lines, so a model
    // this small can no longer become active; as a candidate its refusal is still a disagreement.
    Shell sh;
    auto config = aios::nn::CommandCompleter::train_default().model().config();
    config.max_seq = 3;  // takes prefixes of at most one character
    REQUIRE(sh.add_completer_file(2, aios::nn::save_model(aios::nn::TinyTransformer(config, 7))).has_value());
    CHECK(has(sh.handle("model use completer 2"), "not activated"));
    CHECK(has(sh.handle("complete hist"), "suggestion: history"));
    const auto log = sh.handle("shadow");
    CHECK(has(log, "1 shadow disagreement"));
    CHECK(has(log, "completer v1 'history' but completer v2 '(no answer)'"));
}
