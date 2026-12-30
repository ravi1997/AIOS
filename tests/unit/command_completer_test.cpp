#include "aios/nn/command_completer.hpp"

#include <bit>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "aios/core/judge.hpp"
#include "aios/nn/avx2_ops.hpp"
#include "aios/nn/eval.hpp"
#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/model_file.hpp"
#include "aios/nn/model_registry.hpp"
#include "aios/nn/transformer.hpp"

using namespace aios;

namespace {

const nn::CommandCompleter& completer() {
    static const nn::CommandCompleter c = nn::CommandCompleter::train_default();
    return c;
}

core::Claim prefix_claim(std::string text, core::Label label = core::kTrusted) {
    core::Claim c{};
    c.id = core::ClaimId{7};
    c.predicate = "command_prefix";
    c.object = std::move(text);
    c.status = core::EpistemicStatus::UserAsserted;
    c.label = label;
    return c;
}

constexpr core::Budget kEnough{.cpu_ns = 100'000'000, .memory_bytes = 10'000'000, .tokens = 1'000};

}  // namespace

static_assert(core::Judge<nn::CommandCompleter>);

TEST_CASE("the trained completer finishes commands from its corpus") {
    const auto text = [](std::string_view prefix) {
        const auto c = completer().complete(prefix);
        REQUIRE(c.has_value());
        return c ? c->text : std::string();  // NOLINT(bugprone-unchecked-optional-access): REQUIRE above
    };
    // The AIOS shell's own commands (M5.38a).
    CHECK(text("hist") == "ory");
    CHECK(text("appr") == "ove");
    CHECK(text("outb") == "ox");
    CHECK(text("do r") == "ead 1");
    // A complete line completes to nothing.
    CHECK(text("explain").empty());
    const auto make = completer().complete("hist");
    REQUIRE(make.has_value());
    if (make) {
        CHECK(make->confidence > 0.5F);
        CHECK(make->confidence <= 1.0F);
    }
}

TEST_CASE("training is deterministic: the completer's model hash is pinned") {
    const nn::CommandCompleter again = nn::CommandCompleter::train_default();
    CHECK(again.model_hash() == completer().model_hash());
    CHECK(completer().model_hash() == nn::model_file_hash(nn::save_model(completer().model())));
    // Identical under GCC -O3, Clang and GCC -march=x86-64-v3; re-pin only if all three agree.
    CHECK(completer().model_hash() == 11862698832489997592ULL);  // 32 wide since M5.46a
}

TEST_CASE("prefixes outside the alphabet or too long for the context are refused") {
    CHECK_FALSE(completer().complete("MAKE").has_value());
    CHECK_FALSE(completer().complete("ls\nrm").has_value());
    const std::string longest(completer().max_prefix(), 'l');
    CHECK(completer().complete(longest).has_value());
    CHECK_FALSE(completer().complete(longest + "l").has_value());
}

TEST_CASE("a model with another vocabulary is refused") {
    const nn::TransformerConfig wrong{.vocab = 5, .d_model = 8, .n_heads = 2, .d_ff = 8, .n_layers = 1, .max_seq = 8};
    CHECK_THROWS_AS(nn::CommandCompleter(nn::TinyTransformer(wrong, 1)), std::invalid_argument);
}

TEST_CASE("as a Judge it proposes a completion justified by the prefix claim") {
    const core::ContextView view({prefix_claim("hist", core::kUntrusted)}, kEnough);
    const auto p = completer().judge(view, kEnough);
    REQUIRE(p.has_value());
    CHECK(p->value == "ory");
    CHECK(p->justification == std::vector<core::ClaimId>{core::ClaimId{7}});
    CHECK(p->label == core::kUntrusted);
    CHECK(p->judge == core::JudgeId{completer().model_hash()});
    CHECK(p->cost == nn::CommandCompleter::kCost);
    const auto direct = completer().complete("hist");
    const std::optional<float> confidence = p->confidence;
    REQUIRE(confidence.has_value());
    REQUIRE(direct.has_value());
    if (confidence && direct) {
        CHECK(*confidence == direct->confidence);
    }
}

TEST_CASE("the judge refuses missing claims, small budgets and bad prefixes") {
    core::Claim inferred = prefix_claim("hist");
    inferred.status = core::EpistemicStatus::Derived;
    const core::ContextView none({inferred}, kEnough);
    CHECK(completer().judge(none, kEnough).error().code == core::JudgeErrorCode::NoAnswer);

    const core::ContextView view({prefix_claim("hist")}, kEnough);
    CHECK(completer().judge(view, core::Budget{}).error().code == core::JudgeErrorCode::OverBudget);

    const core::ContextView odd({prefix_claim("MAKE")}, kEnough);
    CHECK(completer().judge(odd, kEnough).error().code == core::JudgeErrorCode::NoAnswer);
    const core::ContextView longer({prefix_claim(std::string(completer().max_prefix() + 1, 'l'))}, kEnough);
    CHECK(completer().judge(longer, kEnough).error().code == core::JudgeErrorCode::OverBudget);
}

TEST_CASE("registered by model hash, its proposals resolve to the exact model") {
    nn::ModelRegistry<std::string> registry;
    const core::JudgeId id{completer().model_hash()};
    REQUIRE(registry
                .add("command-completer", 1, id,
                     [](const core::ContextView& v, core::Budget b) { return completer().judge(v, b); })
                .has_value());
    const core::ContextView view({prefix_claim("appr")}, kEnough);
    const auto p = registry.judge("command-completer", view, kEnough);
    REQUIRE(p.has_value());
    CHECK(p->value == "ove");
    const auto info = registry.find(p->judge);
    REQUIRE(info.has_value());
    if (info) {
        CHECK(info->name == "command-completer");
    }
}

TEST_CASE("completer model files register by file hash, and versions swap by file (M5.28a)") {
    nn::ModelRegistry<std::string> registry;
    const std::vector<std::uint8_t> trained = nn::save_model(completer().model());
    const auto v1 = nn::register_completer_file(registry, "command-completer", 1, trained);
    REQUIRE(v1.has_value());
    CHECK(*v1 == core::JudgeId{nn::model_file_hash(trained)});  // NOLINT(bugprone-unchecked-optional-access)

    const core::ContextView view({prefix_claim("hist")}, kEnough);
    const auto p = registry.judge("command-completer", view, kEnough);
    REQUIRE(p.has_value());
    CHECK(p->value == "ory");  // the loaded weights complete exactly like the trained ones
    CHECK(p->judge == *v1);    // NOLINT(bugprone-unchecked-optional-access)

    // An untrained model with the completer's shape is a different file, so a different version.
    const std::vector<std::uint8_t> other = nn::save_model(nn::TinyTransformer(completer().model().config(), 99));
    const auto v2 = nn::register_completer_file(registry, "command-completer", 2, other);
    REQUIRE(v2.has_value());
    CHECK(*v2 != *v1);                                       // NOLINT(bugprone-unchecked-optional-access)
    CHECK(registry.active("command-completer")->id == *v1);  // NOLINT(bugprone-unchecked-optional-access)
    REQUIRE(registry.activate("command-completer", 2).has_value());
    const auto q = registry.judge("command-completer", view, kEnough);
    if (q) {
        CHECK(q->judge == *v2);  // NOLINT(bugprone-unchecked-optional-access)
    } else {
        CHECK(q.error().code == core::JudgeErrorCode::NoAnswer);  // an untrained model may emit nothing useful
    }
}

TEST_CASE("bad completer files are refused without touching the registry") {
    nn::ModelRegistry<std::string> registry;
    const std::vector<std::uint8_t> trained = nn::save_model(completer().model());
    REQUIRE(nn::register_completer_file(registry, "c", 1, trained).has_value());

    CHECK(nn::register_completer_file(registry, "c", 2, trained).error() == nn::ModelFileRegistration::DuplicateId);
    const std::vector<std::uint8_t> other = nn::save_model(nn::TinyTransformer(completer().model().config(), 98));
    CHECK(nn::register_completer_file(registry, "c", 1, other).error() == nn::ModelFileRegistration::DuplicateVersion);
    const std::vector<std::uint8_t> garbage{1, 2, 3};
    CHECK(nn::register_completer_file(registry, "c", 3, garbage).error() == nn::ModelFileRegistration::Malformed);
    const nn::TransformerConfig wrong{.vocab = 5, .d_model = 8, .n_heads = 2, .d_ff = 8, .n_layers = 1, .max_seq = 8};
    CHECK(nn::register_completer_file(registry, "c", 4, nn::save_model(nn::TinyTransformer(wrong, 1))).error() ==
          nn::ModelFileRegistration::NotACompleter);
    CHECK(registry.size() == 1);
}

TEST_CASE("complete_k gives the k best first characters, each continued greedily (M5.52)") {
    for (const std::string_view prefix : {"hist", "appr", "do r", "", "say cancel g"}) {
        CAPTURE(prefix);
        const auto one = completer().complete(prefix);
        const auto top = completer().complete_k(prefix, 3);
        REQUIRE(one.has_value());
        REQUIRE(top.has_value());
        REQUIRE(top->size() == 3);  // NOLINT(bugprone-unchecked-optional-access)
        // The first alternative is complete(), bit for bit.
        CHECK((*top)[0].text == one->text);  // NOLINT(bugprone-unchecked-optional-access)
        CHECK(std::bit_cast<std::uint32_t>((*top)[0].confidence) ==
              std::bit_cast<std::uint32_t>(one->confidence));  // NOLINT(bugprone-unchecked-optional-access)
        // Different first characters (an empty text is the line ending at once).
        for (std::size_t i = 0; i < top->size(); ++i) {  // NOLINT(bugprone-unchecked-optional-access)
            for (std::size_t j = 0; j < i; ++j) {
                CHECK((*top)[i].text.substr(0, 1) !=
                      (*top)[j].text.substr(0, 1));  // NOLINT(bugprone-unchecked-optional-access)
            }
        }
    }
    CHECK(completer().complete_k("hist", 0)->empty());  // NOLINT(bugprone-unchecked-optional-access)
    CHECK(completer().complete_k("hist", 1000)->size() ==
          nn::kCommandAlphabet.size());  // NOLINT(bugprone-unchecked-optional-access)
    CHECK_FALSE(completer().complete_k("DO", 3).has_value());
    CHECK_FALSE(completer().complete_k(std::string(completer().max_prefix() + 1, 'a'), 3).has_value());
}

// Measured once and pinned (M5.94): a change to training, quantisation or decoding shows up here.
constexpr std::size_t kQ4CompleterScore = 19;

TEST_CASE("a Q4_0 completer decodes like the Q8_0 one and its held-out score is recorded (M5.94)") {
    const nn::CommandCompleter& f32 = completer();
    const std::vector<std::uint8_t> file = nn::save_gguf(f32.model(), nn::GgufWeights::Q4_0);
    auto model = nn::load_gguf_q4_transformer(file);
    REQUIRE(model.has_value());
    const nn::Q4CommandCompleter q4(std::move(*model),
                                    nn::fnv1a64(file));  // NOLINT(bugprone-unchecked-optional-access)
    CHECK(q4.model_hash() == nn::fnv1a64(file));
    CHECK(q4.max_prefix() == f32.max_prefix());
    // Same refusals as every completer: characters outside the alphabet, prefixes past the window.
    CHECK_FALSE(q4.complete("HIST").has_value());
    CHECK_FALSE(q4.complete(std::string(q4.max_prefix() + 1, 'a')).has_value());
    const auto top = q4.complete_k("hist", 3);
    REQUIRE(top.has_value());
    CHECK(top->size() == 3);  // NOLINT(bugprone-unchecked-optional-access)
    const auto one = q4.complete("hist");
    REQUIRE(one.has_value());
    CHECK(one->text == top->front().text);  // NOLINT(bugprone-unchecked-optional-access)

    // The score on the held-out lines (M5.94). Q4_0 keeps 4 bits a weight against Q8_0's 8; recorded so
    // M5.85 knows whether a baked Q4_0 completer could pass the floor.
    const nn::EvalScore score = nn::evaluate_completer([&q4](std::string_view line) -> std::optional<std::string> {
        auto done = q4.complete(line);
        return done ? std::optional<std::string>(std::move(done->text)) : std::nullopt;
    });
    CHECK(score.total == 21);
    MESSAGE("Q4_0 completer held-out score: " << score.correct << "/" << score.total);
    CHECK(score.correct == kQ4CompleterScore);
    CHECK_FALSE(score.passes());  // 19/21 is below the 20/21 floor: a Q4_0 completer may not be activated

    // A Q4_0 completer file loads as a completer too, and its judge scores the same.
    const auto loaded = nn::evaluate_completer_file(file);
    REQUIRE(loaded.has_value());
    CHECK(loaded->correct == score.correct);  // NOLINT(bugprone-unchecked-optional-access)
    CHECK_FALSE(loaded->passes());            // NOLINT(bugprone-unchecked-optional-access)
}

TEST_CASE("a Q4_0 completer file loads as a Q4CommandCompleter, not a dequantised dense one (M5.94 review)") {
    const std::vector<std::uint8_t> file = nn::save_gguf(completer().model(), nn::GgufWeights::Q4_0);
    const core::JudgeId file_id{nn::fnv1a64(file)};
    const auto loaded = nn::load_completer_file(file);
    REQUIRE(loaded.has_value());
    CHECK(loaded->id == file_id);  // NOLINT(bugprone-unchecked-optional-access)
    // The judge that answers is the Q4_0 engine: its proposals carry the file's id, as the hosted
    // Q4CommandCompleter's do. A dense CommandCompleter over dequantised weights would name its own
    // native model hash instead.
    auto direct = nn::load_gguf_q4_transformer(file);
    REQUIRE(direct.has_value());
    const nn::Q4CommandCompleter q4(std::move(*direct),
                                    nn::fnv1a64(file));  // NOLINT(bugprone-unchecked-optional-access)
    const core::ContextView view({prefix_claim("hist")}, kEnough);
    const auto via_file = loaded->judge(view, kEnough);  // NOLINT(bugprone-unchecked-optional-access)
    const auto via_q4 = q4.judge(view, kEnough);
    REQUIRE(via_file.has_value());
    REQUIRE(via_q4.has_value());
    CHECK(via_file->judge == file_id);                  // NOLINT(bugprone-unchecked-optional-access)
    CHECK(via_file->value == via_q4->value);            // NOLINT(bugprone-unchecked-optional-access)
    CHECK(via_file->confidence == via_q4->confidence);  // NOLINT(bugprone-unchecked-optional-access)
}

TEST_CASE("a dense F32 GGUF completer file answers under the file's id (M5.98)") {
    const std::vector<std::uint8_t> file = nn::save_gguf(completer().model(), nn::GgufWeights::F32);
    const core::JudgeId file_id{nn::fnv1a64(file)};
    REQUIRE(file_id != core::JudgeId{completer().model_hash()});  // the two ids differ, so the check bites
    const auto loaded = nn::load_completer_file(file);
    REQUIRE(loaded.has_value());
    CHECK(loaded->id == file_id);  // NOLINT(bugprone-unchecked-optional-access)
    // Its proposals name the id it was registered under, as the Q8_0 and Q4_0 completers' do, and the
    // answer is the native completer's: same weights, same decoding.
    const core::ContextView view({prefix_claim("hist")}, kEnough);
    const auto via_file = loaded->judge(view, kEnough);  // NOLINT(bugprone-unchecked-optional-access)
    const auto native = completer().judge(view, kEnough);
    REQUIRE(via_file.has_value());
    REQUIRE(native.has_value());
    CHECK(via_file->judge == file_id);                  // NOLINT(bugprone-unchecked-optional-access)
    CHECK(via_file->value == native->value);            // NOLINT(bugprone-unchecked-optional-access)
    CHECK(via_file->confidence == native->confidence);  // NOLINT(bugprone-unchecked-optional-access)

    // A hosted CommandCompleter can be given the id it is known by; without one it keeps its model hash.
    auto model = nn::load_gguf_transformer(file);
    REQUIRE(model.has_value());
    const nn::CommandCompleter named(std::move(*model), file_id.v);  // NOLINT(bugprone-unchecked-optional-access)
    CHECK(named.model_hash() == file_id.v);
}

TEST_CASE("the completer trains to the same bits on the reference backend and on AVX2 (M5.107)") {
    std::uint64_t reference = 0;
    {
        const nn::avx2::ForceReference force;
        reference = nn::CommandCompleter::train_default().model_hash();
    }
    const std::uint64_t before = nn::avx2::matmul_kernel_calls();
    CHECK(reference == nn::CommandCompleter::train_default().model_hash());
    CHECK(reference == 11862698832489997592ULL);
    // Witness that the second training really ran the AVX2 row kernel (transformer forward and
    // backward both multiply through mm() -> avx2::matmul), so the replay compares two backends.
    if (nn::avx2::available()) {
        CHECK(nn::avx2::matmul_kernel_calls() > before);
    } else {
        CHECK(nn::avx2::matmul_kernel_calls() == before);
    }
}
