// M5.41b: `models` and `model use <name> <version>` in the shell. Activating a model version is an
// ordinary Step (contract model.activate) that the Governor authorises and audits; the shell only
// proposes it, on the user's typed command.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/command_completer.hpp"
#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/model_file.hpp"
#include "aios/shell/shell.hpp"

using aios::shell::Shell;

namespace {
bool has(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

/// The built-in completer with one output weight nudged by an ulp: another model file (another
/// hash) that still completes like the built-in, so it passes the held-out eval gate (M5.47b).
std::vector<std::uint8_t> other_completer() {
    auto file = aios::nn::save_model(aios::nn::CommandCompleter::train_default().model());
    // The last float before the 8-byte checksum is w_out's last weight: flip its lowest mantissa bit,
    // then rewrite the checksum.
    file[file.size() - 12] ^= 1U;
    std::uint64_t sum = aios::nn::fnv1a64(std::span(file).first(file.size() - 8));
    for (std::size_t i = file.size() - 8; i < file.size(); ++i, sum >>= 8U) {
        file[i] = static_cast<std::uint8_t>(sum & 0xffU);
    }
    return file;
}

/// The default architecture with untrained weights: it fails the held-out eval.
std::vector<std::uint8_t> untrained_completer() {
    return aios::nn::save_model(
        aios::nn::TinyTransformer(aios::nn::CommandCompleter::train_default().model().config(), 99));
}
}  // namespace

TEST_CASE("models lists every version with its hash and marks the active one") {
    Shell sh;
    const auto file = other_completer();
    REQUIRE(sh.add_completer_file(2, file).has_value());
    const auto out = sh.handle("models");
    const auto v1 = out.find("completer v1 ");
    const auto v2 = out.find("completer v2 ");
    REQUIRE(v1 != std::string::npos);
    REQUIRE(v2 != std::string::npos);
    const auto active = out.find("(active)");
    CHECK(active > v1);
    CHECK(active < v2);  // only v1, the built-in, is active
    CHECK(out.find("(active)", active + 1) == std::string::npos);
}

TEST_CASE("model use activates a version through an audited Step, and undo is the same command") {
    Shell sh;
    REQUIRE(sh.add_completer_file(2, other_completer()).has_value());
    const auto records = [&] { return std::stoul(sh.handle("audit")); };
    const auto before = records();

    const auto out = sh.handle("model use completer 2");
    CHECK(has(out, "completer v2 is active"));
    CHECK(sh.models().active("completer")->version == 2);  // NOLINT(bugprone-unchecked-optional-access)
    CHECK(records() == before + 1);                        // the Governor's decision on the activation Step
    CHECK(has(sh.handle("audit"), "chain verified"));
    CHECK(has(sh.handle("complete hist"), "completer v2"));

    CHECK(has(sh.handle("model use completer 1"), "completer v1 is active"));
    CHECK(has(sh.handle("complete hist"), "suggestion: history"));
}

TEST_CASE("model use refuses unknown models and bad usage, changing nothing") {
    Shell sh;
    CHECK(has(sh.handle("model use completer 7"), "no version 7 of completer"));
    CHECK(has(sh.handle("model use nothing 1"), "no version 1 of nothing"));
    CHECK(has(sh.handle("model use completer x"), "usage: model use <name> <version>"));
    CHECK(has(sh.handle("model"), "usage: model use <name> <version>"));
    CHECK(sh.models().active("completer")->version == 1);  // NOLINT(bugprone-unchecked-optional-access)
}

TEST_CASE("an activation names the step in the history of model swaps") {
    Shell sh;
    REQUIRE(sh.add_completer_file(2, other_completer()).has_value());
    REQUIRE(has(sh.handle("model use completer 2"), "is active"));
    const auto out = sh.handle("models");
    CHECK(has(out, "completer v2 activated by step "));
}

TEST_CASE("model use scores the candidate first and refuses one below the floor, proposing nothing (M5.47b)") {
    Shell sh;
    REQUIRE(sh.add_completer_file(2, untrained_completer()).has_value());
    const auto records = [&] { return std::stoul(sh.handle("audit")); };
    const auto before = records();
    const auto out = sh.handle("model use completer 2");
    CHECK(has(out, "completer v2 scored 0/21 on the held-out lines (floor 20); not activated"));
    CHECK(records() == before);                            // no Step was proposed, so the Governor decided nothing
    CHECK(sh.models().active("completer")->version == 1);  // NOLINT(bugprone-unchecked-optional-access)
}

TEST_CASE("a passing activation records its score and the eval set in the Claim") {
    Shell sh;
    REQUIRE(sh.add_completer_file(2, other_completer()).has_value());
    const auto out = sh.handle("model use completer 2");
    CHECK(has(out, "completer v2 is active"));
    CHECK(has(out, "scored 20/21"));
    CHECK(has(sh.handle("models"), "completer v2 activated by step "));
    CHECK(has(sh.handle("models"), "eval 20/21 floor 20 set "));
}

TEST_CASE("model use accepts a GGUF Q8_0 completer, scores it and activates it above the floor (M5.73)") {
    Shell sh;
    const auto gguf =
        aios::nn::save_gguf(aios::nn::CommandCompleter::train_default().model(), aios::nn::GgufWeights::Q8_0);
    const auto added = sh.add_completer_file(2, gguf);
    REQUIRE(added.has_value());
    CHECK(added->v == aios::nn::fnv1a64(gguf));  // identified by the whole GGUF file
    const auto out = sh.handle("model use completer 2");
    CHECK(has(out, "completer v2 is active"));
    CHECK(has(out, "scored 20/21"));
    CHECK(has(sh.handle("complete hist"), "suggestion: history"));
    // An F32 GGUF file of the same model loads too, under its own id.
    const auto f32 =
        aios::nn::save_gguf(aios::nn::CommandCompleter::train_default().model(), aios::nn::GgufWeights::F32);
    CHECK(sh.add_completer_file(3, f32).has_value());
    // Untrained weights as GGUF are refused by the eval gate, like native files.
    const auto weak =
        aios::nn::save_gguf(aios::nn::TinyTransformer(aios::nn::CommandCompleter::train_default().model().config(), 99),
                            aios::nn::GgufWeights::Q8_0);
    REQUIRE(sh.add_completer_file(4, weak).has_value());
    CHECK(has(sh.handle("model use completer 4"), "not activated"));
    // A GGUF file that is not a completer, or is cut short, is refused at load.
    const auto other =
        aios::nn::save_gguf(aios::nn::TinyTransformer(
                                aios::nn::TransformerConfig{
                                    .vocab = 7, .d_model = 32, .n_heads = 2, .d_ff = 32, .n_layers = 1, .max_seq = 8},
                                5),
                            aios::nn::GgufWeights::Q8_0);
    CHECK(sh.add_completer_file(5, other).error() == aios::nn::ModelFileRegistration::NotACompleter);
    const std::vector<std::uint8_t> cut(gguf.begin(), gguf.begin() + 100);
    CHECK(sh.add_completer_file(6, cut).error() == aios::nn::ModelFileRegistration::Malformed);
}

TEST_CASE("a GGUF completer too big for the judge's budget is refused at load (M5.73 review)") {
    using namespace aios::nn;
    // Fits the alphabet and the context, but its KV caches alone pass CommandCompleter::kCost's 512 KiB.
    const TransformerConfig big{
        .vocab = kCommandAlphabet.size(), .d_model = 512, .n_heads = 8, .d_ff = 512, .n_layers = 4, .max_seq = 64};
    CHECK(completer_working_set_bytes(big) > CommandCompleter::kCost.memory_bytes);
    Shell sh;
    CHECK(sh.add_completer_file(2, save_gguf(TinyTransformer(big, 3), GgufWeights::Q8_0)).error() ==
          ModelFileRegistration::NotACompleter);
    // The shipped shape is well inside both bounds.
    const TransformerConfig shipped = CommandCompleter::train_default().model().config();
    CHECK(completer_working_set_bytes(shipped) <= CommandCompleter::kCost.memory_bytes);
    CHECK(completer_macs(shipped) <= kMaxCompleterMacs);
    // So is a model that is only too slow: many layers of a wide FFN at the full context.
    const TransformerConfig slow{
        .vocab = kCommandAlphabet.size(), .d_model = 32, .n_heads = 4, .d_ff = 2048, .n_layers = 8, .max_seq = 64};
    CHECK(completer_working_set_bytes(slow) <= CommandCompleter::kCost.memory_bytes);
    CHECK(completer_macs(slow) > kMaxCompleterMacs);
    CHECK(sh.add_completer_file(3, save_gguf(TinyTransformer(slow, 3), GgufWeights::Q8_0)).error() ==
          ModelFileRegistration::NotACompleter);
    // A declared shape whose products would wrap 64 bits is over budget, never small (review).
    const TransformerConfig huge{.vocab = kCommandAlphabet.size(),
                                 .d_model = std::size_t{1} << 40,
                                 .n_heads = 8,
                                 .d_ff = std::size_t{1} << 40,
                                 .n_layers = std::size_t{1} << 30,
                                 .max_seq = 64};
    CHECK(completer_working_set_bytes(huge) > CommandCompleter::kCost.memory_bytes);
    CHECK(completer_macs(huge) > kMaxCompleterMacs);
}

TEST_CASE("a native completer file over the judge's budget is refused at load like a GGUF one (M5.81)") {
    using namespace aios::nn;
    const TransformerConfig big{
        .vocab = kCommandAlphabet.size(), .d_model = 512, .n_heads = 8, .d_ff = 512, .n_layers = 4, .max_seq = 64};
    const TransformerConfig slow{
        .vocab = kCommandAlphabet.size(), .d_model = 32, .n_heads = 4, .d_ff = 2048, .n_layers = 8, .max_seq = 64};
    Shell sh;
    const auto too_big = sh.add_completer_file(2, save_model(TinyTransformer(big, 3)));
    REQUIRE_FALSE(too_big.has_value());
    CHECK(too_big.error() == ModelFileRegistration::NotACompleter);
    const auto too_slow = sh.add_completer_file(3, save_model(TinyTransformer(slow, 3)));
    REQUIRE_FALSE(too_slow.has_value());
    CHECK(too_slow.error() == ModelFileRegistration::NotACompleter);
    // The shipped completer still loads from its native file.
    CHECK(load_completer_file(save_model(CommandCompleter::train_default().model())).has_value());
}
