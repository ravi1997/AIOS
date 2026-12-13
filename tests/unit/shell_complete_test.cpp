// M5.38b: `complete <prefix>` in the shell. The command completer proposes the rest of a line; the
// shell only shows it, with its confidence and the model that proposed it, and never runs it.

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
}  // namespace

TEST_CASE("complete shows one suggestion with its confidence and model, and runs nothing") {
    Shell sh;
    const auto out = sh.handle("complete hist");
    CHECK(has(out, "suggestion: history"));
    CHECK(has(out, "confidence 0."));
    CHECK(has(out, "model a4f0735909d1bdcf"));  // 11885126242884763087
    CHECK(has(out, "not run"));
    CHECK(has(sh.handle("history"), "no intents"));  // the suggestion was not stated as an intent
}

TEST_CASE("complete keeps the prefix exactly as typed, trailing space included") {
    Shell sh;
    CHECK(has(sh.handle("complete do r"), "suggestion: do read 1"));
}

TEST_CASE("complete refuses what the completer cannot read") {
    Shell sh;
    CHECK(has(sh.handle("complete"), "usage: complete <prefix>"));
    CHECK(has(sh.handle("complete DO"), "no suggestion"));
    CHECK(has(sh.handle("complete " + std::string(200, 'a')), "no suggestion"));
}

TEST_CASE("complete does not drop the question waiting for yes or no") {
    Shell sh;
    CHECK(has(sh.handle("say find the budget"), "yes/no"));
    CHECK(has(sh.handle("complete hist"), "suggestion:"));
    CHECK(has(sh.handle("yes"), "completed"));
}

TEST_CASE("complete runs the active completer from the shell's model registry (M5.41a)") {
    Shell sh;
    const auto active = sh.models().active("completer");
    REQUIRE(active.has_value());
    CHECK(active->version == 1);  // NOLINT(bugprone-unchecked-optional-access)
    CHECK(has(sh.handle("complete hist"), "completer v1"));

    // A registered file is only a candidate: the built-in version stays active, and complete names it.
    const auto file = aios::nn::save_model(
        aios::nn::TinyTransformer(aios::nn::CommandCompleter::train_default().model().config(), 99));
    const auto added = sh.add_completer_file(2, file);
    REQUIRE(added.has_value());
    CHECK(sh.models().active("completer")->id == active->id);  // NOLINT(bugprone-unchecked-optional-access)
    CHECK(has(sh.handle("complete hist"), "completer v1"));

    // The same file twice, or a garbage file, is refused.
    CHECK(sh.add_completer_file(3, file).error() == aios::nn::ModelFileRegistration::DuplicateId);
    const std::vector<std::uint8_t> garbage{1, 2, 3};
    CHECK(sh.add_completer_file(4, garbage).error() == aios::nn::ModelFileRegistration::Malformed);
}
