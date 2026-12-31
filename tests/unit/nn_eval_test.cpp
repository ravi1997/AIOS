// M5.39/M5.40: held-out evaluation of the intent classifier, slot tagger and command completer, with
// pinned accuracy floors.
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/avx2_ops.hpp"
#include "aios/nn/command_completer.hpp"
#include "aios/nn/eval.hpp"
#include "aios/nn/freestanding/intent.hpp"
#include "aios/nn/freestanding/slots.hpp"
#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/intent_classifier.hpp"
#include "aios/nn/model_file.hpp"
#include "aios/nn/slot_tagger.hpp"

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

TEST_CASE("evaluate_completer_file scores native and GGUF completer files through their judge (M5.77)") {
    using namespace aios::nn;
    const TinyTransformer trained = CommandCompleter::train_default().model();
    for (const auto& file :
         {save_model(trained), save_gguf(trained, GgufWeights::F32), save_gguf(trained, GgufWeights::Q8_0)}) {
        const auto score = evaluate_completer_file(file);
        REQUIRE(score.has_value());
        CHECK(score->model == "command_completer");
        CHECK(score->total == 21);
        CHECK(score->correct == 20);
        CHECK(score->passes());
    }
    // M5.102: the score names the weight type of the engine that was scored.
    const auto weights_of = [](const std::vector<std::uint8_t>& file) {
        const auto score = evaluate_completer_file(file);
        return score ? score->weights : std::string("<refused>");
    };
    CHECK(weights_of(save_model(trained)) == "f32");
    CHECK(weights_of(save_gguf(trained, GgufWeights::F32)) == "f32");
    CHECK(weights_of(save_gguf(trained, GgufWeights::Q8_0)) == "q8_0");
    CHECK(weights_of(save_gguf(trained, GgufWeights::Q4_0)) == "q4_0");
    const auto q8 = evaluate_completer_file(save_gguf(trained, GgufWeights::Q8_0));
    REQUIRE(q8.has_value());
    CHECK(to_json(std::vector{*q8}).find(R"("weights":"q8_0")") !=
          std::string::npos);  // NOLINT(bugprone-unchecked-optional-access)
    // The built-in models' scores carry no weight type, and their JSON is unchanged.
    for (const EvalScore& s : evaluate_default_models()) {
        CHECK(s.weights.empty());
    }
    CHECK(to_json(std::vector{EvalScore{.model = "m", .correct = 1, .total = 2, .floor = 1}}) ==
          R"({"eval":[{"model":"m","correct":1,"total":2,"floor":1,"passes":true}]})");
    // Untrained weights load but fail the floor, like `model use` refuses them.
    const auto weak = evaluate_completer_file(save_gguf(TinyTransformer(trained.config(), 99), GgufWeights::Q8_0));
    REQUIRE(weak.has_value());
    CHECK_FALSE(weak->passes());
    // A file that is no completer is refused before scoring.
    const auto gguf = save_gguf(trained, GgufWeights::Q8_0);
    const std::vector<std::uint8_t> cut(gguf.begin(), gguf.begin() + 100);
    CHECK(evaluate_completer_file(cut).error() == ModelFileRegistration::Malformed);
}

TEST_CASE("the intent bench times the classifier and slot tagger per held-out input beside their scores (M5.96)") {
    const std::vector<IntentEvalCost> costs = measure_intent_eval(2);
    const std::vector<EvalScore> scores = evaluate_default_models();
    REQUIRE(costs.size() == 7);
    // The same scores as --eval, for the same two models in the same order.
    for (std::size_t i = 0; i < 2; ++i) {
        CAPTURE(i);
        CHECK(costs[i].score.model == scores[i].model);
        CHECK(costs[i].score.correct == scores[i].correct);
        CHECK(costs[i].score.total == scores[i].total);
        CHECK(costs[i].score.floor == scores[i].floor);
        CHECK(costs[i].worst_ns > 0);
        CHECK(costs[i].total_ns >= costs[i].worst_ns);
    }
    CHECK(costs[0].inputs == 36);  // one classify() per held-out sentence
    CHECK(costs[1].inputs == 20);  // one tag() per held-out sentence (scored per token)
    CHECK_THROWS_AS((void)measure_intent_eval(0), std::invalid_argument);

    const std::string json = to_json(costs);
    CHECK(json.starts_with(R"({"intent":[{"model":"intent_classifier","correct":)"));
    CHECK(json.find(R"("model":"slot_tagger")") != std::string::npos);
    CHECK(json.find(R"("inputs":36,"worst_ns":)") != std::string::npos);
    CHECK(json.find(R"("passes":true)") != std::string::npos);
}

TEST_CASE("each bench entry keeps every input's time and reports their median beside the worst (M5.112)") {
    IntentEvalCost cost;
    CHECK(cost.median_ns() == 0);  // nothing timed yet
    cost.input_ns = {9, 3, 5};
    CHECK(cost.median_ns() == 5);
    cost.input_ns = {9, 3, 5, 7};
    CHECK(cost.median_ns() == 5);  // the lower middle on an even count: always a time some input took
    CHECK(cost.input_ns == std::vector<std::uint64_t>{9, 3, 5, 7});  // median_ns() leaves the order alone

    for (const auto& costs : {measure_intent_eval(1), measure_completer_eval(1)}) {
        for (const IntentEvalCost& c : costs) {
            CAPTURE(c.score.model);
            REQUIRE(c.input_ns.size() == c.inputs);
            CHECK(std::ranges::max(c.input_ns) == c.worst_ns);
            std::uint64_t sum = 0;
            for (const std::uint64_t ns : c.input_ns) {
                CHECK(ns > 0);
                sum += ns;
            }
            CHECK(sum == c.total_ns);
            CHECK(c.median_ns() > 0);
            CHECK(c.median_ns() <= c.worst_ns);
            const std::string json = to_json(costs, "k");
            CHECK(
                json.find(std::format(
                    R"("model":"{}","correct":{},"total":{},"floor":{},"passes":{},"inputs":{},"worst_ns":{},"total_ns":{},"median_ns":{},"backend":"{}")",
                    c.score.model, c.score.correct, c.score.total, c.score.floor, c.score.passes() ? "true" : "false",
                    c.inputs, c.worst_ns, c.total_ns, c.median_ns(), c.backend)) != std::string::npos);
        }
    }
}

namespace {

// What one held-out sentence comes to: the intent and its confidence bits, then each token's tag and
// confidence bits (M5.101).
struct SentenceBits {
    std::size_t kind{0};
    std::uint32_t confidence{0};
    std::vector<std::size_t> tags;
    std::vector<std::uint32_t> tag_confidences;
    bool operator==(const SentenceBits&) const = default;
};

std::vector<SentenceBits> replay(const aios::nn::IntentClassifier& classifier, const aios::nn::SlotTagger& tagger,
                                 const std::vector<std::string_view>& sentences) {
    std::vector<SentenceBits> out;
    for (const std::string_view text : sentences) {
        SentenceBits bits;
        const auto prediction = classifier.classify(text);
        bits.kind = static_cast<std::size_t>(prediction.kind);
        bits.confidence = std::bit_cast<std::uint32_t>(prediction.confidence);
        for (const auto tag : tagger.tag(text)) {
            bits.tags.push_back(static_cast<std::size_t>(tag));
        }
        for (const float c : tagger.confidences(text)) {
            bits.tag_confidences.push_back(std::bit_cast<std::uint32_t>(c));
        }
        out.push_back(std::move(bits));
    }
    return out;
}

}  // namespace

TEST_CASE("every held-out sentence classifies and tags to the same bits on both backends (M5.101)") {
    using namespace aios::nn;
    const std::vector<std::string_view> intents = intent_eval_inputs();
    const std::vector<std::string_view> slots = slot_eval_inputs();
    CHECK(intents.size() == 36);
    CHECK_FALSE(slots.empty());
    const IntentClassifier classifier = IntentClassifier::train_default();
    const SlotTagger& tagger = SlotTagger::default_model();
    for (const auto* sentences : {&intents, &slots}) {
        std::vector<SentenceBits> reference;
        {
            const avx2::ForceReference force;
            const std::uint64_t before = avx2::matmul_kernel_calls();
            reference = replay(classifier, tagger, *sentences);
            CHECK(avx2::matmul_kernel_calls() == before);  // the reference run never touched the kernel
        }
        const std::uint64_t before = avx2::matmul_kernel_calls();
        const std::vector<SentenceBits> fast = replay(classifier, tagger, *sentences);
        if (avx2::available()) {
            // Every classify, tag and confidences call ran its layers through the AVX2 kernel.
            CHECK(avx2::matmul_kernel_calls() - before >= 3 * sentences->size());
        } else {
            MESSAGE("AVX2 unavailable here: both runs used the reference backend");
        }
        CHECK(reference.size() == sentences->size());
        CHECK(reference == fast);
    }
}

TEST_CASE("the intent bench also times the freestanding intent service on the held-out sentences (M5.100)") {
    const std::vector<IntentEvalCost> costs = measure_intent_eval(1);
    REQUIRE(costs.size() == 7);
    const IntentEvalCost& service = costs[2];
    CHECK(service.score.model == "intent_service");
    CHECK(service.inputs == 36);  // one fs::intent_service::answer per held-out sentence
    CHECK(service.score.total == costs[0].score.total);
    CHECK(service.score.floor == costs[0].score.floor);
    // The baked blob is the hosted classifier's weights, so the service judges every sentence alike.
    CHECK(service.score.correct == costs[0].score.correct);
    CHECK(service.score.passes());
    CHECK(service.worst_ns > 0);
    CHECK(service.total_ns >= service.worst_ns);
    CHECK(to_json(costs).find(R"({"model":"intent_service","correct":)") != std::string::npos);
}

TEST_CASE("the intent bench names the backend each entry ran on (M5.105)") {
    const std::string hosted = aios::nn::avx2::available() ? "avx2" : "reference";
    std::vector<IntentEvalCost> costs = measure_intent_eval(1);
    REQUIRE(costs.size() == 7);
    CHECK(costs[0].backend == hosted);
    CHECK(costs[1].backend == hosted);
    CHECK(costs[2].backend == "scalar");  // the freestanding service never uses AVX2
    CHECK(costs[3].backend == "scalar");
    CHECK(to_json(costs).find(R"(,"backend":"scalar"})") != std::string::npos);
    const std::string spans = to_json(costs).substr(to_json(costs).find(R"({"model":"slot_spans")"));
    CHECK(spans.substr(0, spans.find('}') + 1).ends_with(R"(,"backend":")" + hosted + R"("})"));  // M5.108
    CHECK(costs[5].backend == "scalar");  // M5.122's freestanding steps
    CHECK(costs[6].backend == "scalar");
    {
        const aios::nn::avx2::ForceReference force;
        costs = measure_intent_eval(1);
    }
    CHECK(costs[0].backend == "reference");
    CHECK(costs[1].backend == "reference");
    const std::string json = to_json(costs);
    const auto first = json.find('}');
    REQUIRE(first != std::string::npos);
    // The classifier's first_layer_macs follows its backend (M5.129).
    CHECK(json.substr(0, first + 1)
              .ends_with(std::format(R"(,"backend":"reference","first_layer_macs":{},"second_layer_macs":{}}})",
                                     costs[0].first_layer_macs, costs[0].second_layer_macs)));
}

TEST_CASE("the intent bench scores the intent service's slot spans on the slot tagger's held-out set (M5.106)") {
    const std::vector<IntentEvalCost> costs = measure_intent_eval(1);
    REQUIRE(costs.size() == 7);
    const IntentEvalCost& slots = costs[3];
    CHECK(slots.score.model == "intent_service_slots");
    CHECK(slots.inputs == 20);       // one fs::intent_service::answer per held-out slot sentence
    CHECK(slots.score.total == 60);  // object, destination and goal of each sentence
    CHECK(slots.score.floor == 60);  // every labelled slot comes back exactly (span and goal id)
    CHECK(slots.score.passes());
    CHECK(slots.backend == "scalar");
    CHECK(slots.total_ns >= slots.worst_ns);
    CHECK(to_json(costs).find(R"({"model":"intent_service_slots","correct":60,"total":60,)") != std::string::npos);
}

TEST_CASE("the intent bench scores the hosted slot tagger's spans beside the service's (M5.108)") {
    const std::vector<IntentEvalCost> costs = measure_intent_eval(1);
    REQUIRE(costs.size() == 7);
    const IntentEvalCost& hosted = costs[4];
    CHECK(hosted.score.model == "slot_spans");
    CHECK(hosted.inputs == 20);  // one SlotTagger::extract per held-out slot sentence
    CHECK(hosted.score.total == costs[3].score.total);
    CHECK(hosted.score.floor == costs[3].score.floor);
    // The kernel blob is the hosted tagger's weights, so both read every slot alike.
    CHECK(hosted.score.correct == costs[3].score.correct);
    CHECK(hosted.backend == (aios::nn::avx2::available() ? "avx2" : "reference"));
    CHECK(to_json(costs).find(R"({"model":"slot_spans","correct":60,"total":60,)") != std::string::npos);
}

TEST_CASE("the intent bench times the intent service's two steps on their own (M5.122)") {
    const std::vector<IntentEvalCost> costs = measure_intent_eval(1);
    REQUIRE(costs.size() == 7);
    const IntentEvalCost& classify = costs[5];
    CHECK(classify.score.model == "fs_classify_intent");
    CHECK(classify.inputs == 36);  // one fs::classify_intent per held-out sentence
    CHECK(classify.score.total == costs[2].score.total);
    CHECK(classify.score.floor == costs[2].score.floor);
    CHECK(classify.score.correct == costs[2].score.correct);  // the service's kind is this step's
    const IntentEvalCost& slots = costs[6];
    CHECK(slots.score.model == "fs_extract_slots");
    CHECK(slots.inputs == 20);  // one fs::extract_slots per held-out slot sentence
    CHECK(slots.score.total == costs[3].score.total);
    CHECK(slots.score.floor == costs[3].score.floor);
    CHECK(slots.score.correct == costs[3].score.correct);  // the service's spans are this step's
    for (const IntentEvalCost* c : {&classify, &slots}) {
        CHECK(c->backend == "scalar");
        CHECK(c->worst_ns > 0);
        CHECK(c->total_ns >= c->worst_ns);
    }
    const std::string json = to_json(costs);
    CHECK(json.find(R"({"model":"fs_classify_intent","correct":)") != std::string::npos);
    CHECK(json.find(R"({"model":"fs_extract_slots","correct":60,"total":60,)") != std::string::npos);
}

TEST_CASE("the freestanding steps report their first-layer multiply-adds, the same on every run (M5.124)") {
    const std::vector<IntentEvalCost> a = measure_intent_eval(1);
    const std::vector<IntentEvalCost> b = measure_intent_eval(1);
    REQUIRE(a.size() == 7);
    // The freestanding steps and the hosted classifier and tagger count them (M5.129); the services
    // and slot_spans leave 0 and print no field.
    for (const std::size_t i : std::array<std::size_t, 3>{2, 3, 4}) {
        CAPTURE(i);
        CHECK(a[i].first_layer_macs == 0);
    }
    // Each is a whole number of first-layer rows: set features times the layer's width.
    CHECK(a[5].first_layer_macs > 0);
    CHECK(a[5].first_layer_macs % fs::kIntentHidden == 0);
    CHECK(a[6].first_layer_macs > 0);
    CHECK(a[6].first_layer_macs % fs::kSlotHidden == 0);
    // Fewer than the dense pass would do: every sentence leaves most features unset.
    CHECK(a[5].first_layer_macs < a[5].inputs * fs::kIntentFeatures * fs::kIntentHidden / 2);
    CHECK(a[5].first_layer_macs == b[5].first_layer_macs);  // counted, not timed: no runner noise
    CHECK(a[6].first_layer_macs == b[6].first_layer_macs);
    const std::string json = to_json(a);
    CHECK(json.find(std::format(R"("backend":"scalar","first_layer_macs":{},)", a[5].first_layer_macs)) !=
          std::string::npos);
    CHECK(json.find(std::format(R"("backend":"scalar","first_layer_macs":{},)", a[6].first_layer_macs)) !=
          std::string::npos);
    CHECK(json.find(R"("first_layer_macs":0)") == std::string::npos);
}

TEST_CASE("the completer bench scores and times the kernel completer service on the held-out lines (M5.111)") {
    const std::vector<IntentEvalCost> costs = measure_completer_eval(1);
    REQUIRE(costs.size() == 3);
    const EvalScore hosted = evaluate_default_models().at(2);
    CHECK(costs[0].score.model == "command_completer");
    CHECK(costs[0].score.correct == hosted.correct);  // the same score as --eval
    CHECK(costs[0].score.total == hosted.total);
    CHECK(costs[0].backend == (aios::nn::avx2::available() ? "avx2" : "reference"));
    const IntentEvalCost& service = costs[1];
    CHECK(service.score.model == "completer_service");
    CHECK(service.score.weights == "q8_0");  // the blob the kernel serves (M5.46c3)
    CHECK(service.backend == "scalar");
    CHECK(service.inputs == hosted.total);  // one fs::completion::answer per held-out line
    CHECK(service.score.total == hosted.total);
    CHECK(service.score.floor == hosted.floor);
    CHECK(service.score.passes());
    CHECK(service.total_ns >= service.worst_ns);
    const std::string json = to_json(costs, "completer_eval");
    CHECK(json.starts_with(R"({"completer_eval":[{"model":"command_completer",)"));
    CHECK(json.find(R"({"model":"completer_service","correct":)") != std::string::npos);
}

TEST_CASE("the completer bench also times the hosted Q8_0 completer over the file the kernel blob came from (M5.113)") {
    const std::vector<IntentEvalCost> costs = measure_completer_eval(1);
    REQUIRE(costs.size() == 3);
    const IntentEvalCost& q8 = costs[2];
    CHECK(q8.score.model == "completer_q8");
    CHECK(q8.score.weights == "q8_0");
    CHECK(q8.backend == (aios::nn::avx2::available() ? "avx2" : "reference"));
    CHECK(q8.inputs == costs[1].inputs);  // the same held-out lines as the service
    CHECK(q8.score.total == costs[1].score.total);
    CHECK(q8.score.floor == costs[1].score.floor);
    // The same Q8_0 weights greedy-decoded both ways (M5.46c2), so both get the same lines right.
    CHECK(q8.score.correct == costs[1].score.correct);
    CHECK(q8.score.passes());
    CHECK(to_json(costs, "completer_eval").find(R"(,{"model":"completer_q8","correct":)") != std::string::npos);
}

TEST_CASE("the hosted classifier and tagger do the freestanding steps' first-layer work (M5.129)") {
    const std::vector<IntentEvalCost> a = measure_intent_eval(1);
    REQUIRE(a.size() == 7);
    // Same held-out sets and features, so the same set rows times the same widths.
    CHECK(a[0].first_layer_macs > 0);
    CHECK(a[0].first_layer_macs == a[5].first_layer_macs);
    CHECK(a[1].first_layer_macs > 0);
    CHECK(a[1].first_layer_macs == a[6].first_layer_macs);
    const std::string json = to_json(a);
    CHECK(json.find(R"({"model":"intent_classifier",)") != std::string::npos);
    CHECK(json.find(std::format(R"(,"first_layer_macs":{},)", a[0].first_layer_macs)) != std::string::npos);
    // Per sentence: the classifier's count is its nonzero features times its hidden width.
    const IntentClassifier classifier = IntentClassifier::train_default();
    CHECK(classifier.first_layer_macs("") == 0);
    CHECK(classifier.first_layer_macs("find my notes") % fs::kIntentHidden == 0);
    CHECK(classifier.first_layer_macs("find my notes") > 0);
    CHECK(SlotTagger::default_model().first_layer_macs("") == 0);
    CHECK(SlotTagger::default_model().first_layer_macs("move it to docs") % fs::kSlotHidden == 0);
    CHECK(SlotTagger::default_model().first_layer_macs("move it to docs") > 0);
}

TEST_CASE("the intent bench counts the second layer's multiply-adds too (M5.131)") {
    const std::vector<IntentEvalCost> a = measure_intent_eval(1);
    REQUIRE(a.size() == 7);
    // A dense hidden-to-output layer: hidden width times outputs, once per sentence for intents and
    // once per token for slots; hosted and freestanding do the same work.
    CHECK(a[5].second_layer_macs == a[5].inputs * fs::kIntentHidden * fs::kIntentKinds);
    CHECK(a[0].second_layer_macs == a[5].second_layer_macs);
    CHECK(a[6].second_layer_macs > 0);
    CHECK(a[6].second_layer_macs % (fs::kSlotHidden * fs::kSlotTags) == 0);
    CHECK(a[1].second_layer_macs == a[6].second_layer_macs);
    for (const std::size_t i : std::array<std::size_t, 3>{2, 3, 4}) {
        CAPTURE(i);
        CHECK(a[i].second_layer_macs == 0);
    }
    const std::string json = to_json(a);
    CHECK(json.find(std::format(R"(,"first_layer_macs":{},"second_layer_macs":{}}})", a[5].first_layer_macs,
                                a[5].second_layer_macs)) != std::string::npos);
    CHECK(json.find(R"("second_layer_macs":0)") == std::string::npos);
}
