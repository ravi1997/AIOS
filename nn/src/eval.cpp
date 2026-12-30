#include "aios/nn/eval.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "aios/nn/avx2_ops.hpp"
#include "aios/nn/command_completer.hpp"
#include "aios/nn/freestanding/complete_service.hpp"
#include "aios/nn/freestanding/completer_model.hpp"
#include "aios/nn/freestanding/completer_q8_model.hpp"
#include "aios/nn/freestanding/intent_service.hpp"
#include "aios/nn/gguf_transformer.hpp"
#include "aios/nn/intent_classifier.hpp"
#include "aios/nn/q8_transformer.hpp"
#include "aios/nn/slot_tagger.hpp"

namespace aios::nn {
namespace {

using enum IntentKind;

struct IntentCase {
    std::string_view text;
    IntentKind kind;
};

// Never in intent_classifier.cpp's training set.
constexpr std::array kIntentHeldOut{
    IntentCase{"where did I put the tax forms", Find},
    IntentCase{"look up the slides from monday", Find},
    IntentCase{"find the recipe my sister sent", Find},
    IntentCase{"search for anything about the lease", Find},
    IntentCase{"where are my holiday pictures", Find},
    IntentCase{"show me the notes from the meeting", Find},
    IntentCase{"locate last year's tax return", Find},
    IntentCase{"clean up the downloads folder", Organize},
    IntentCase{"group my pictures into folders by year", Organize},
    IntentCase{"sort my music into playlists", Organize},
    IntentCase{"archive everything older than a year", Organize},
    IntentCase{"move the receipts into one folder", Organize},
    IntentCase{"tidy the documents folder", Organize},
    IntentCase{"put the old reports away", Organize},
    IntentCase{"how busy is the machine right now", Status},
    IntentCase{"show me the memory usage", Status},
    IntentCase{"is the disk almost full", Status},
    IntentCase{"what is running at the moment", Status},
    IntentCase{"how much battery is left", Status},
    IntentCase{"check the system health", Status},
    IntentCase{"what is the cpu doing", Status},
    IntentCase{"why did you move my file", Explain},
    IntentCase{"explain the last decision", Explain},
    IntentCase{"why was my photo deleted", Explain},
    IntentCase{"what made you archive that", Explain},
    IntentCase{"explain what you just did", Explain},
    IntentCase{"why did that request fail", Explain},
    IntentCase{"tell me the reason for that", Explain},
    IntentCase{"stop doing that", Cancel},
    IntentCase{"abort the current task", Cancel},
    IntentCase{"cancel the cleanup", Cancel},
    IntentCase{"stop the archive job", Cancel},
    IntentCase{"please stop now", Cancel},
    IntentCase{"do not go on with it", Cancel},
    IntentCase{"cancel everything you are doing", Cancel},
    IntentCase{"halt that goal", Cancel},
};

struct SlotCase {
    std::string_view text;
    std::string_view tags;  ///< one letter per token: n(one) o(bject) d(estination) g(oal)
};

// Never in slot_tagger.cpp's training set.
constexpr std::array kSlotHeldOut{
    SlotCase{"find ~/music/song.mp3", "no"},
    SlotCase{"delete ./build/cache.bin", "no"},
    SlotCase{"copy notes.txt to ~/backup", "nond"},
    SlotCase{"put report.pdf in /srv/share", "nond"},
    SlotCase{"stop goal 8", "nng"},
    SlotCase{"explain goal 12", "nng"},
    SlotCase{"how is the disk doing", "nnnnn"},
    SlotCase{"archive /home/me/old", "no"},
    SlotCase{"status of goal 99", "nnng"},
    SlotCase{"open ~/work/plan.odt", "no"},
    SlotCase{"move ~/tmp/b.txt into ~/keep", "nond"},
    SlotCase{"cancel goal 314", "nng"},
    SlotCase{"read the memo", "nno"},
    SlotCase{"delete the drafts", "nno"},
    SlotCase{"find the warranty", "nno"},
    SlotCase{"archive object#5", "no"},
    SlotCase{"read object#21", "no"},
    SlotCase{"is the printer working", "nnnn"},
    SlotCase{"show memory usage", "nnn"},
    SlotCase{"copy ./a.cfg to /etc/app", "nond"},
};

// Whole shell lines never in command_completer.cpp's corpus (other object ids, goals and requests).
// Each is already complete, so the right completion ends the line at once: the completer must have
// learned where a command ends, not just replay the corpus lines it saw.
constexpr std::array<std::string_view, 21> kCompleterHeldOut{
    "do read 5",          "do archive 7",        "do mail 9",         "do delete 6",       "do read 12",
    "do read 3",          "do archive 4",        "do mail 1",         "do delete 8",       "do archive 10",
    "say find the notes", "say find the photos", "say cancel goal 7", "say cancel goal 2", "say organize photos",
    "say find a receipt", "say move the notes",  "do read 7",         "do mail 3",         "do delete 2",
    "say find the memo",
};

// Pinned from the deterministic score: raise it when a training change improves it.
constexpr std::size_t kCompleterFloor = 20;  // M5.40b: the corpus has varied ids (was 12)

// FNV-1a 64, one byte at a time.
class Fnv {
public:
    void byte(std::uint64_t b) noexcept { h_ = (h_ ^ b) * 0x100000001b3ULL; }
    void line(std::string_view text) noexcept {
        for (const char c : text) {
            byte(static_cast<std::uint8_t>(c));
        }
        byte('\n');
    }
    [[nodiscard]] std::uint64_t value() const noexcept { return h_; }

private:
    std::uint64_t h_ = 0xcbf29ce484222325ULL;
};

std::size_t argmax_kind(const IntentClassifier& c, std::string_view text) {
    return static_cast<std::size_t>(c.classify(text).kind);
}

// Scores the classifier on its held-out sentences; `judge` runs each one (so a caller can time it).
template <typename Judge>
EvalScore score_intent(const IntentClassifier& classifier, const Judge& judge) {
    EvalScore intent{
        .model = "intent_classifier", .correct = 0, .total = kIntentHeldOut.size(), .floor = kIntentEvalFloor};
    for (const auto& c : kIntentHeldOut) {
        const std::size_t kind = judge([&] { return argmax_kind(classifier, c.text); });
        intent.correct += kind == static_cast<std::size_t>(c.kind) ? 1U : 0U;
    }
    return intent;
}

template <typename Judge>
EvalScore score_slots(const SlotTagger& tagger, const Judge& judge) {
    EvalScore slots{.model = "slot_tagger", .correct = 0, .total = 0, .floor = kSlotEvalFloor};
    constexpr std::string_view kLetters = "nodg";
    for (const auto& c : kSlotHeldOut) {
        const auto tags = judge([&] { return tagger.tag(c.text); });
        if (tags.size() != c.tags.size()) {
            throw std::logic_error(
                std::format("eval: '{}' has {} tokens, labelled {}", c.text, tags.size(), c.tags.size()));
        }
        for (std::size_t i = 0; i < tags.size(); ++i) {
            slots.correct += kLetters.at(static_cast<std::size_t>(tags[i])) == c.tags.at(i) ? 1U : 0U;
        }
        slots.total += tags.size();
    }
    return slots;
}

// M5.100: the freestanding intent service (the kernel's) on the classifier's held-out sentences, one
// fs::intent_service::answer per sentence, scored on the reply's kind.
template <typename Judge>
EvalScore score_service(const Judge& judge) {
    namespace svc = aios::nn::fs::intent_service;
    EvalScore score{.model = "intent_service", .correct = 0, .total = kIntentHeldOut.size(), .floor = kIntentEvalFloor};
    for (const auto& c : kIntentHeldOut) {
        if (c.text.size() > svc::kMaxText) {
            throw std::logic_error(std::format("eval: '{}' does not fit an intent service request", c.text));
        }
        svc::Request req;
        req.length = static_cast<std::uint32_t>(c.text.size());
        std::ranges::copy(c.text, static_cast<char*>(req.text));
        const std::uint32_t kind = judge([&] { return svc::answer(req).kind; });
        score.correct += kind == static_cast<std::uint32_t>(c.kind) ? 1U : 0U;
    }
    return score;
}

// The slots the labels name, by the rule SlotTagger::extract applies to its own tags: the first run
// of each tag is that slot, written from its first token's start to its last token's end; a goal run
// is a goal only when it reads as a (#-prefixed) decimal id.
struct LabelledSlots {
    std::string_view object;
    std::string_view destination;
    std::optional<std::uint64_t> goal;
};

LabelledSlots labelled_slots(std::string_view text, std::string_view tags) {
    const auto tokens = slot_tokens(text);
    if (tokens.size() != tags.size()) {
        throw std::logic_error(std::format("eval: '{}' has {} tokens, labelled {}", text, tokens.size(), tags.size()));
    }
    LabelledSlots out;
    bool seen_goal = false;
    for (std::size_t i = 0; i < tokens.size();) {
        std::size_t j = i + 1;
        while (j < tokens.size() && tags[j] == tags[i]) {
            ++j;
        }
        const auto begin = static_cast<std::size_t>(tokens[i].data() - text.data());
        const auto end = static_cast<std::size_t>(tokens[j - 1].data() - text.data()) + tokens[j - 1].size();
        const std::string_view span = text.substr(begin, end - begin);
        if (tags[i] == 'o' && out.object.empty()) {
            out.object = span;
        } else if (tags[i] == 'd' && out.destination.empty()) {
            out.destination = span;
        } else if (tags[i] == 'g' && !seen_goal) {
            seen_goal = true;
            std::string_view digits = span;
            if (digits.starts_with('#')) {
                digits.remove_prefix(1);
            }
            std::uint64_t id = 0;
            const auto r = std::from_chars(digits.data(), digits.data() + digits.size(), id);
            if (!digits.empty() && r.ec == std::errc{} && r.ptr == digits.data() + digits.size()) {
                out.goal = id;
            }
        }
        i = j;
    }
    return out;
}

// M5.106: the freestanding intent service on the slot tagger's held-out sentences, one answer per
// sentence, scored per slot (object span, destination span, goal id; absent must come back absent).
template <typename Judge>
EvalScore score_service_slots(const Judge& judge) {
    namespace svc = aios::nn::fs::intent_service;
    EvalScore score{
        .model = "intent_service_slots", .correct = 0, .total = 3 * kSlotHeldOut.size(), .floor = kSlotServiceFloor};
    for (const auto& c : kSlotHeldOut) {
        if (c.text.size() > svc::kMaxText) {
            throw std::logic_error(std::format("eval: '{}' does not fit an intent service request", c.text));
        }
        svc::Request req;
        req.length = static_cast<std::uint32_t>(c.text.size());
        std::ranges::copy(c.text, static_cast<char*>(req.text));
        const svc::Reply r = judge([&] { return svc::answer(req); });
        if (!svc::valid(r, req.length)) {  // kOk, known kind, both spans inside the request
            throw std::logic_error(std::format("eval: the intent service gave no valid reply to '{}'", c.text));
        }
        const LabelledSlots want = labelled_slots(c.text, c.tags);
        const std::string_view object = c.text.substr(r.object_begin, r.object_len);
        const std::string_view destination = c.text.substr(r.destination_begin, r.destination_len);
        const std::optional<std::uint64_t> goal = r.has_goal == 1 ? std::optional<std::uint64_t>(r.goal) : std::nullopt;
        score.correct += (object == want.object ? 1U : 0U) + (destination == want.destination ? 1U : 0U) +
                         (goal == want.goal ? 1U : 0U);
    }
    return score;
}

// M5.108: the hosted tagger's SlotTagger::extract on the same sentences, scored by the same per-slot rule
// as score_service_slots, so the two numbers sit side by side.
template <typename Judge>
EvalScore score_slot_spans(const SlotTagger& tagger, const Judge& judge) {
    EvalScore score{.model = "slot_spans", .correct = 0, .total = 3 * kSlotHeldOut.size(), .floor = kSlotServiceFloor};
    for (const auto& c : kSlotHeldOut) {
        const IntentSlots got = judge([&] { return tagger.extract(c.text); });
        const LabelledSlots want = labelled_slots(c.text, c.tags);
        score.correct += (got.object == want.object ? 1U : 0U) + (got.destination == want.destination ? 1U : 0U) +
                         (got.goal == want.goal ? 1U : 0U);
    }
    return score;
}

// M5.122: the intent service's two steps on their own, so `--intent` shows which one its time goes
// to (M5.117 found the slot pass took about 90%). Scored as score_service and score_service_slots.
template <typename Judge>
EvalScore score_fs_classify(const Judge& judge) {
    EvalScore score{
        .model = "fs_classify_intent", .correct = 0, .total = kIntentHeldOut.size(), .floor = kIntentEvalFloor};
    for (const auto& c : kIntentHeldOut) {
        const std::size_t kind = judge([&] {
            float confidence = 0.0F;  // the service asks for it, so the step pays for it here too
            return fs::classify_intent(c.text.data(), c.text.size(), &confidence);
        });
        score.correct += kind == static_cast<std::size_t>(c.kind) ? 1U : 0U;
    }
    return score;
}

template <typename Judge>
EvalScore score_fs_slots(const Judge& judge) {
    constexpr std::size_t kMaxTokens = fs::intent_service::kMaxTokens;
    EvalScore score{
        .model = "fs_extract_slots", .correct = 0, .total = 3 * kSlotHeldOut.size(), .floor = kSlotServiceFloor};
    std::array<fs::TextSpan, kMaxTokens> tokens{};
    std::array<std::uint8_t, kMaxTokens> tags{};
    std::array<float, kMaxTokens> confidences{};
    for (const auto& c : kSlotHeldOut) {
        const fs::SlotSpans found = judge([&] {
            fs::SlotSpans out;
            if (!fs::extract_slots(c.text.data(), c.text.size(), tokens.data(), tags.data(), tokens.size(), out,
                                   confidences.data())) {
                throw std::logic_error(std::format("eval: fs::extract_slots refused '{}'", c.text));
            }
            return out;
        });
        const LabelledSlots want = labelled_slots(c.text, c.tags);
        const std::string_view object = c.text.substr(found.object.begin, found.object.len);
        const std::string_view destination = c.text.substr(found.destination.begin, found.destination.len);
        const std::optional<std::uint64_t> goal =
            found.has_goal ? std::optional<std::uint64_t>(found.goal) : std::nullopt;
        score.correct += (object == want.object ? 1U : 0U) + (destination == want.destination ? 1U : 0U) +
                         (goal == want.goal ? 1U : 0U);
    }
    return score;
}

// M5.124: the first-layer multiply-adds the freestanding steps do on one input: each set feature is
// one row of the first layer (fs::matvec_rows), as wide as its hidden layer.
std::uint64_t intent_first_layer_macs(std::string_view text) {
    std::array<float, fs::kIntentFeatures> x{};
    fs::intent_features(text.data(), text.size(), x.data());
    return static_cast<std::uint64_t>(std::ranges::count_if(x, [](float v) { return v != 0.0F; })) * fs::kIntentHidden;
}

std::uint64_t slot_first_layer_macs(std::string_view text) {
    constexpr std::size_t kMaxTokens = fs::intent_service::kMaxTokens;
    std::array<fs::TextSpan, kMaxTokens> tokens{};
    const std::size_t count = fs::slot_tokens(text.data(), text.size(), tokens.data(), tokens.size());
    if (count == fs::kTooManyTokens) {
        throw std::logic_error(std::format("eval: '{}' has too many tokens for the slot service", text));
    }
    std::uint64_t macs = 0;
    std::array<float, fs::kSlotFeatures> x{};
    for (std::size_t i = 0; i < count; ++i) {
        // The tokens bound every read of text, so it needs no terminator.
        // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage)
        fs::slot_features(text.data(), tokens.data(), count, i, x.data());
        macs +=
            static_cast<std::uint64_t>(std::ranges::count_if(x, [](float v) { return v != 0.0F; })) * fs::kSlotHidden;
    }
    return macs;
}

// M5.131: the tagger's output layer runs once per token.
std::uint64_t slot_second_layer_macs(std::string_view text) {
    std::array<fs::TextSpan, fs::intent_service::kMaxTokens> tokens{};
    const std::size_t count = fs::slot_tokens(text.data(), text.size(), tokens.data(), tokens.size());
    if (count == fs::kTooManyTokens) {
        throw std::logic_error(std::format("eval: '{}' has too many tokens for the slot service", text));
    }
    return static_cast<std::uint64_t>(count) * fs::kSlotHidden * fs::kSlotTags;
}

constexpr auto kUntimed = [](const auto& once) { return once(); };

/// Records one input's best time on its bench entry (M5.112 keeps every time for median_ns()).
void note_input(IntentEvalCost& cost, std::uint64_t ns) {
    cost.input_ns.push_back(ns);
    ++cost.inputs;
    cost.worst_ns = std::max(cost.worst_ns, ns);
    cost.total_ns += ns;
}

}  // namespace

std::vector<EvalScore> evaluate_default_models() {
    const IntentClassifier classifier = IntentClassifier::train_default();
    const EvalScore intent = score_intent(classifier, kUntimed);
    const EvalScore slots = score_slots(SlotTagger::default_model(), kUntimed);
    const CommandCompleter completer = CommandCompleter::train_default();
    const EvalScore lines = evaluate_completer([&completer](std::string_view line) -> std::optional<std::string> {
        const auto done = completer.complete(line);
        if (!done) {
            throw std::logic_error(std::format("eval: the completer cannot read '{}'", line));
        }
        return done->text;
    });
    return {intent, slots, lines};
}

EvalScore evaluate_completer(const std::function<std::optional<std::string>(std::string_view)>& complete) {
    EvalScore lines{
        .model = "command_completer", .correct = 0, .total = kCompleterHeldOut.size(), .floor = kCompleterFloor};
    for (const std::string_view line : kCompleterHeldOut) {
        const auto rest = complete(line);
        lines.correct += rest && rest->empty() ? 1U : 0U;
    }
    return lines;
}

std::expected<EvalScore, ModelFileRegistration> evaluate_completer_file(std::span<const std::uint8_t> file) {
    auto loaded = load_completer_file(file);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    EvalScore score = evaluate_completer([&loaded](std::string_view line) -> std::optional<std::string> {
        core::Claim typed{};
        typed.predicate = "command_prefix";
        typed.object = std::string(line);
        typed.status = core::EpistemicStatus::UserAsserted;
        const core::ContextView view({typed}, CommandCompleter::kCost);
        auto r = loaded->judge(view, CommandCompleter::kCost);
        return r ? std::optional<std::string>(std::move(r->value)) : std::nullopt;
    });
    score.weights = loaded->weights;
    return score;
}

std::uint64_t completer_eval_set_hash() noexcept {
    Fnv h;
    for (const std::string_view line : kCompleterHeldOut) {
        h.line(line);
    }
    h.byte(kCompleterFloor);
    return h.value();
}

std::vector<std::string_view> intent_eval_inputs() {
    std::vector<std::string_view> out;
    out.reserve(kIntentHeldOut.size());
    for (const auto& c : kIntentHeldOut) {
        out.push_back(c.text);
    }
    return out;
}

std::vector<std::string_view> slot_eval_inputs() {
    std::vector<std::string_view> out;
    out.reserve(kSlotHeldOut.size());
    for (const auto& c : kSlotHeldOut) {
        out.push_back(c.text);
    }
    return out;
}

std::uint64_t intent_eval_set_hash() noexcept {
    Fnv h;
    for (const auto& c : kIntentHeldOut) {
        h.line(c.text);
        h.byte(static_cast<std::uint64_t>(c.kind));
    }
    h.byte(kIntentEvalFloor);
    return h.value();
}

std::uint64_t slot_eval_set_hash() noexcept {
    Fnv h;
    for (const auto& c : kSlotHeldOut) {
        h.line(c.text);
        h.line(c.tags);
    }
    h.byte(kSlotEvalFloor);
    return h.value();
}

std::uint64_t IntentEvalCost::median_ns() const {
    if (input_ns.empty()) {
        return 0;
    }
    std::vector<std::uint64_t> sorted = input_ns;
    const auto mid = sorted.begin() + static_cast<std::ptrdiff_t>((sorted.size() - 1) / 2);
    std::ranges::nth_element(sorted, mid);
    return *mid;
}

std::vector<IntentEvalCost> measure_intent_eval(std::size_t repeats) {
    if (repeats == 0) {
        throw std::invalid_argument("measure_intent_eval: repeats must be at least 1");
    }
    // Runs one input `repeats` times, keeps its fastest time, and returns its (deterministic) result.
    const auto timed = [repeats](IntentEvalCost& cost) {
        return [&cost, repeats](const auto& once) {
            std::uint64_t best = UINT64_MAX;
            auto result = once();
            for (std::size_t r = 0; r < repeats; ++r) {
                const auto start = std::chrono::steady_clock::now();
                result = once();
                const auto ns =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start);
                best = std::min(best, static_cast<std::uint64_t>(std::max<std::int64_t>(ns.count(), 1)));
            }
            note_input(cost, best);
            return result;
        };
    };
    std::vector<IntentEvalCost> out(7);
    const IntentClassifier classifier = IntentClassifier::train_default();
    out[0].score = score_intent(classifier, timed(out[0]));
    out[1].score = score_slots(SlotTagger::default_model(), timed(out[1]));
    out[2].score = score_service(timed(out[2]));
    out[3].score = score_service_slots(timed(out[3]));
    out[4].score = score_slot_spans(SlotTagger::default_model(), timed(out[4]));
    out[5].score = score_fs_classify(timed(out[5]));
    out[6].score = score_fs_slots(timed(out[6]));
    const std::string hosted = avx2::available() ? "avx2" : "reference";
    out[0].backend = hosted;
    out[1].backend = hosted;
    out[2].backend = "scalar";
    out[3].backend = "scalar";
    out[4].backend = hosted;
    out[5].backend = "scalar";
    out[6].backend = "scalar";
    for (const auto& c : kIntentHeldOut) {
        out[0].first_layer_macs += classifier.first_layer_macs(c.text);  // M5.129
        out[5].first_layer_macs += intent_first_layer_macs(c.text);
        out[0].second_layer_macs += fs::kIntentHidden * fs::kIntentKinds;  // M5.131
        out[5].second_layer_macs += fs::kIntentHidden * fs::kIntentKinds;
    }
    for (const auto& c : kSlotHeldOut) {
        out[1].first_layer_macs += SlotTagger::default_model().first_layer_macs(c.text);
        out[6].first_layer_macs += slot_first_layer_macs(c.text);
        out[1].second_layer_macs += slot_second_layer_macs(c.text);
        out[6].second_layer_macs += slot_second_layer_macs(c.text);
    }
    return out;
}

std::vector<IntentEvalCost> measure_completer_eval(std::size_t repeats) {
    if (repeats == 0) {
        throw std::invalid_argument("measure_completer_eval: repeats must be at least 1");
    }
    const auto timed = [repeats](IntentEvalCost& cost) {
        return [&cost, repeats](const auto& once) {
            std::uint64_t best = UINT64_MAX;
            auto result = once();
            for (std::size_t r = 0; r < repeats; ++r) {
                const auto start = std::chrono::steady_clock::now();
                result = once();
                const auto ns =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start);
                best = std::min(best, static_cast<std::uint64_t>(std::max<std::int64_t>(ns.count(), 1)));
            }
            note_input(cost, best);
            return result;
        };
    };
    std::vector<IntentEvalCost> out(3);
    const CommandCompleter completer = CommandCompleter::train_default();
    const auto hosted = timed(out[0]);
    out[0].score = evaluate_completer([&](std::string_view line) -> std::optional<std::string> {
        const auto done = hosted([&] { return completer.complete(line); });
        if (!done) {
            throw std::logic_error(std::format("eval: the completer cannot read '{}'", line));
        }
        return done->text;
    });
    out[0].backend = avx2::available() ? "avx2" : "reference";

    // M5.111: the kernel completer service (fs::completion::answer over the baked Q8_0 blob it serves),
    // one answer per held-out line, scored like the hosted completer: the line is done when the reply
    // adds nothing.
    namespace svc = aios::nn::fs::completion;
    const auto model = fs::completer_q8_model();
    std::vector<float> kv(fs::kv_floats(model));
    std::vector<float> work(fs::complete_floats(model));
    const auto service = timed(out[1]);
    out[1].score = evaluate_completer([&](std::string_view line) -> std::optional<std::string> {
        if (line.size() > svc::kMaxText) {
            throw std::logic_error(std::format("eval: '{}' does not fit a completer service request", line));
        }
        svc::Request req;
        req.length = static_cast<std::uint32_t>(line.size());
        std::ranges::copy(line, static_cast<char*>(req.prefix));
        const svc::Reply r = service([&] {
            return svc::answer(model, static_cast<const char*>(fs::kCompleterAlphabet),
                               sizeof fs::kCompleterAlphabet - 1, req, kv.data(), work.data());
        });
        if (!svc::valid(r)) {
            return std::nullopt;
        }
        return std::string(static_cast<const char*>(r.rest), r.length);
    });
    out[1].score.model = "completer_service";
    out[1].score.weights = "q8_0";
    out[1].backend = "scalar";

    // M5.113: the hosted completer over the GGUF Q8_0 file the kernel blob was baked from, so the
    // hosted and kernel Q8_0 costs compare like for like.
    auto loaded = load_gguf_q8_transformer(save_gguf(completer.model(), GgufWeights::Q8_0));
    if (!loaded) {
        throw std::logic_error("eval: the default completer does not load back as a Q8_0 GGUF file");
    }
    const Q8CommandCompleter q8(std::move(*loaded), fs::kCompleterQ8FileHash);
    const auto hosted_q8 = timed(out[2]);
    out[2].score = evaluate_completer([&](std::string_view line) -> std::optional<std::string> {
        const auto done = hosted_q8([&] { return q8.complete(line); });
        if (!done) {
            throw std::logic_error(std::format("eval: the Q8_0 completer cannot read '{}'", line));
        }
        return done->text;
    });
    out[2].score.model = "completer_q8";
    out[2].score.weights = "q8_0";
    out[2].backend = out[0].backend;
    return out;
}

std::string to_json(const std::vector<IntentEvalCost>& costs, std::string_view key) {
    std::string out = std::format("{{\"{}\":[", key);
    for (std::size_t i = 0; i < costs.size(); ++i) {
        const IntentEvalCost& c = costs[i];
        out += std::format(
            R"({}{{"model":"{}","correct":{},"total":{},"floor":{},"passes":{},"inputs":{},"worst_ns":{},"total_ns":{},"median_ns":{},"backend":"{}"{}{}}})",
            i == 0 ? "" : ",", c.score.model, c.score.correct, c.score.total, c.score.floor,
            c.score.passes() ? "true" : "false", c.inputs, c.worst_ns, c.total_ns, c.median_ns(), c.backend,
            c.first_layer_macs == 0 ? std::string() : std::format(R"(,"first_layer_macs":{})", c.first_layer_macs),
            c.second_layer_macs == 0 ? std::string() : std::format(R"(,"second_layer_macs":{})", c.second_layer_macs));
    }
    return out + "]}";
}

std::string to_json(const std::vector<EvalScore>& scores) {
    std::string out = "{\"eval\":[";
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const EvalScore& s = scores[i];
        out += std::format(R"({}{{"model":"{}","correct":{},"total":{},"floor":{},"passes":{})", i == 0 ? "" : ",",
                           s.model, s.correct, s.total, s.floor, s.passes() ? "true" : "false");
        if (!s.weights.empty()) {
            out += std::format(R"(,"weights":"{}")", s.weights);
        }
        out += '}';
    }
    return out + "]}";
}

}  // namespace aios::nn
