#include "aios/nn/eval.hpp"

#include <array>
#include <format>
#include <stdexcept>
#include <string_view>

#include "aios/nn/command_completer.hpp"
#include "aios/nn/intent_classifier.hpp"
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

}  // namespace

std::vector<EvalScore> evaluate_default_models() {
    const IntentClassifier classifier = IntentClassifier::train_default();
    EvalScore intent{
        .model = "intent_classifier", .correct = 0, .total = kIntentHeldOut.size(), .floor = kIntentEvalFloor};
    for (const auto& c : kIntentHeldOut) {
        intent.correct += argmax_kind(classifier, c.text) == static_cast<std::size_t>(c.kind) ? 1U : 0U;
    }

    const SlotTagger& tagger = SlotTagger::default_model();
    EvalScore slots{.model = "slot_tagger", .correct = 0, .total = 0, .floor = kSlotEvalFloor};
    constexpr std::string_view kLetters = "nodg";
    for (const auto& c : kSlotHeldOut) {
        const auto tags = tagger.tag(c.text);
        if (tags.size() != c.tags.size()) {
            throw std::logic_error(
                std::format("eval: '{}' has {} tokens, labelled {}", c.text, tags.size(), c.tags.size()));
        }
        for (std::size_t i = 0; i < tags.size(); ++i) {
            slots.correct += kLetters.at(static_cast<std::size_t>(tags[i])) == c.tags.at(i) ? 1U : 0U;
        }
        slots.total += tags.size();
    }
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
    return evaluate_completer([&loaded](std::string_view line) -> std::optional<std::string> {
        core::Claim typed{};
        typed.predicate = "command_prefix";
        typed.object = std::string(line);
        typed.status = core::EpistemicStatus::UserAsserted;
        const core::ContextView view({typed}, CommandCompleter::kCost);
        auto r = loaded->judge(view, CommandCompleter::kCost);
        return r ? std::optional<std::string>(std::move(r->value)) : std::nullopt;
    });
}

std::uint64_t completer_eval_set_hash() noexcept {
    Fnv h;
    for (const std::string_view line : kCompleterHeldOut) {
        h.line(line);
    }
    h.byte(kCompleterFloor);
    return h.value();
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

std::string to_json(const std::vector<EvalScore>& scores) {
    std::string out = "{\"eval\":[";
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const EvalScore& s = scores[i];
        out += std::format(R"({}{{"model":"{}","correct":{},"total":{},"floor":{},"passes":{}}})", i == 0 ? "" : ",",
                           s.model, s.correct, s.total, s.floor, s.passes() ? "true" : "false");
    }
    return out + "]}";
}

}  // namespace aios::nn
