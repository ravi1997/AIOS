#include "aios/nn/slot_tagger.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <span>
#include <utility>

#include "aios/nn/math.hpp"
#include "aios/nn/tensor.hpp"

namespace aios::nn {
namespace {

// The v0.1 training set: one sentence per entry, each slot token suffixed "|o", "|d" or "|g".
// Held-out phrasings live in the tests, never here.
constexpr std::array<std::string_view, 105> kDataset{
    "find ~/notes/kernel.md|o",
    "find my notes.txt|o",
    "open ~/docs/budget.xlsx|o",
    "open /etc/hosts|o",
    "show me ~/photos/trip|o",
    "where is report.pdf|o",
    "locate ~/contracts/lease.pdf|o",
    "search ~/mail|o for invoices",
    "look for /tmp/session.log|o",
    "read /var/log/syslog|o",
    "get me draft.docx|o",
    "delete ~/old/junk.zip|o",
    "remove ./tmp/out.bin|o",
    "show ./src/main.cpp|o",
    "find the file ~/a/b/c.txt|o please",
    "where did i put slides.key|o",
    "archive ~/projects/2019|o",
    "archive /home/user/old|o now",
    "rename photo1.jpg|o",
    "compress ~/videos|o",
    "move ~/downloads/a.pdf|o into ~/docs|d",
    "move invoice.pdf|o to ~/finance|d",
    "move ~/desktop/x.png|o to /srv/pics|d",
    "copy ~/notes.md|o to ~/backup/notes|d",
    "copy plan.txt|o into ./archive|d",
    "put scan.pdf|o in ~/scans|d",
    "put ~/tmp/a.log|o in /var/old|d",
    "sort ~/downloads|o into ~/sorted|d",
    "organize ~/photos|o into ~/albums|d",
    "file letter.doc|o under ~/letters|d",
    "send ~/out/report.csv|o to ./share|d",
    "move all ~/music|o to /mnt/media|d",
    "cancel goal 42|g",
    "cancel goal 7|g now",
    "stop goal 3|g",
    "stop goal #15|g",
    "abort goal 1000|g",
    "explain goal 9|g",
    "why did goal 21|g fail",
    "why did you do goal 4|g",
    "status of goal 77|g",
    "how is goal 5|g doing",
    "show goal 64|g",
    "resume goal 11|g",
    "pause goal 250|g",
    "what is the system status",
    "how much disk space is left",
    "is anything running right now",
    "show cpu usage",
    "how is the machine doing",
    "list running goals",
    "what are you working on",
    "cancel that",
    "never mind",
    "explain your plan",
    "tidy up my desktop",
    // Plain-word objects and the shell's object#N references (roadmap M5.33).
    "find the invoice|o",
    "find the tax|o forms|o",
    "open the shopping|o list|o",
    "read the contract|o",
    "show me the slides|o",
    "where is the lease|o",
    "archive the old|o letters|o",
    "archive the draft|o",
    "delete the screenshot|o",
    "delete the spare|o keys|o file|o",
    "mail the report|o",
    "find the project|o plan|o",
    "read the lab|o results|o",
    "archive the team|o photos|o",
    "delete the empty|o folder|o",
    "open the guest|o list|o",
    "find the car|o insurance|o",
    "archive the class|o notes|o",
    "send the minutes|o to the team|d",
    "move the receipts|o into the finance|d folder",
    "read object#3|o",
    "archive object#12|o",
    "delete object#7|o",
    "mail object#1|o",
    "show object#40|o",
    "how much memory is free",
    "show the running goals",
    "what did you change today",
    "explain the last plan",
    "stop everything",
    "is the network up",
    // Plain-word and object#N destinations (roadmap M5.36a).
    "move the budget|o into the photos|d",
    "put the invoice|o in the archive|d",
    "move object#3|o into object#4|d",
    "move object#2|o to object#1|d",
    "file the letter|o under the taxes|d",
    "put the draft|o into the reports|d folder",
    "move the receipts|o to the budget|d",
    "copy the slides|o into the talks|d folder",
    "send object#5|o to object#9|d",
    "move the old|o photos|o into the albums|d",
    "move the minutes|o into the meeting|d notes|d",
    "put the receipt|o in the holiday|d photo|d",
    "find the budget|o",
    "read the photos|o",
    "open the reports|o",
    "delete the albums|o",
    "show the meeting|o notes|o",
    "find the holiday|o photo|o",
};

constexpr std::uint64_t kSeed = 0x5eed'0005'0031ULL;
constexpr int kSteps = 400;
constexpr float kLearningRate = 0.5F;
constexpr std::array<std::size_t, 3> kSizes{kSlotFeatures, 24, kSlotTags};

// Feature layout (M5.33 widened the hash buckets to cut collisions): [0,128) the token's word and trigrams, [128,160)
// the previous token, [160,192) the next token, [192,201) shape flags (M5.36a added "after into/to/in/under/onto").
constexpr std::size_t kSelf = 128;
constexpr std::size_t kNeighbour = 32;
constexpr std::size_t kPrevAt = kSelf;
constexpr std::size_t kNextAt = kSelf + kNeighbour;
constexpr std::size_t kShapeAt = kSelf + (2 * kNeighbour);

std::uint64_t fnv(std::string_view s) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const char c : s) {
        h ^= static_cast<unsigned char>(c);
        h *= 0x100000001b3ULL;
    }
    return h;
}

char lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

std::string lowered(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        c = lower(c);
    }
    return out;
}

bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

bool all_digits(std::string_view s) {
    return !s.empty() && std::ranges::all_of(s, is_digit);
}

/// A preposition a destination follows (M5.36a), compared without case and without allocating (M5.119).
bool is_preposition(std::string_view t) {
    const auto equals = [t](std::string_view word) {
        return t.size() == word.size() && std::ranges::equal(t, word, [](char a, char b) { return lower(a) == b; });
    };
    return equals("into") || equals("to") || equals("in") || equals("under") || equals("onto");
}

/// `after_prep`: a preposition came earlier in the sentence. A destination follows its preposition, often
/// after "the" and more words, so the immediate neighbours do not show it (M5.36a); the caller carries the
/// flag along the sentence in one pass (M5.119).
void token_features(std::span<const std::string_view> tokens, std::size_t i, bool after_prep, std::span<float> f) {
    const std::string w = lowered(tokens[i]);
    f[fnv("w:" + w) % kSelf] = 1.0F;
    const std::string padded = " " + w + " ";
    for (std::size_t k = 0; k + 3 <= padded.size(); ++k) {
        f[fnv(std::string_view(padded).substr(k, 3)) % kSelf] = 1.0F;
    }
    const std::string prev = i == 0 ? std::string("<s>") : lowered(tokens[i - 1]);
    const std::string next = i + 1 == tokens.size() ? std::string("</s>") : lowered(tokens[i + 1]);
    f[kPrevAt + (fnv(prev) % kNeighbour)] = 1.0F;
    f[kNextAt + (fnv(next) % kNeighbour)] = 1.0F;

    const std::string_view t = tokens[i];
    const bool has_slash = t.find('/') != std::string_view::npos;
    const bool has_dot = t.find('.') != std::string_view::npos;
    bool has_digit = false;
    for (const char c : t) {
        has_digit = has_digit || is_digit(c);
    }
    const std::array<bool, 9> shape{has_slash,
                                    has_dot,
                                    t.front() == '~' || t.front() == '/' || t.starts_with("./"),
                                    all_digits(t) || (t.front() == '#' && all_digits(t.substr(1))),
                                    has_digit,
                                    t.size() > 8,
                                    i == 0,
                                    i + 1 == tokens.size(),
                                    after_prep};
    for (std::size_t k = 0; k < shape.size(); ++k) {
        f[kShapeAt + k] = shape.at(k) ? 1.0F : 0.0F;
    }
}

Tensor features_of(std::span<const std::string_view> tokens) {
    Tensor x(Shape{tokens.size(), kSlotFeatures});
    bool after_prep = false;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        token_features(tokens, i, after_prep, x.data().subspan(i * kSlotFeatures, kSlotFeatures));
        after_prep = after_prep || is_preposition(tokens[i]);
    }
    return x;
}

std::size_t argmax(std::span<const float> v) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) {
            best = i;
        }
    }
    return best;
}

/// The highest-scoring tag of each of the first `rows` rows of a logits tensor.
std::vector<SlotTag> tags_of(const Tensor& logits, std::size_t rows) {
    std::vector<SlotTag> tags;
    tags.reserve(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        tags.push_back(static_cast<SlotTag>(argmax(logits.data().subspan(r * kSlotTags, kSlotTags))));
    }
    return tags;
}

/// The softmax probability of each row's highest-scoring tag.
std::vector<float> confidences_of(const Tensor& logits, std::size_t rows) {
    std::vector<float> out;
    out.reserve(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        const auto row = logits.data().subspan(r * kSlotTags, kSlotTags);
        const std::size_t best = argmax(row);
        float s = 0.0F;
        for (const float z : row) {
            s = s + math::exp(z - row[best]);
        }
        out.push_back(1.0F / s);
    }
    return out;
}

/// Splits "word|o" into ("word", Object); unannotated tokens are None.
std::pair<std::string_view, SlotTag> annotated(std::string_view token) {
    if (token.size() > 2 && token[token.size() - 2] == '|') {
        SlotTag tag = SlotTag::Goal;
        if (token.back() == 'o') {
            tag = SlotTag::Object;
        } else if (token.back() == 'd') {
            tag = SlotTag::Destination;
        }
        return {token.substr(0, token.size() - 2), tag};
    }
    return {token, SlotTag::None};
}

}  // namespace

std::vector<std::string_view> slot_tokens(std::string_view text) {
    std::vector<std::string_view> out;
    std::size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n')) {
            ++i;
        }
        const std::size_t start = i;
        while (i < text.size() && text[i] != ' ' && text[i] != '\t' && text[i] != '\n') {
            ++i;
        }
        std::string_view t = text.substr(start, i - start);
        while (!t.empty() && std::string_view(",.?!;:").find(t.back()) != std::string_view::npos) {
            t.remove_suffix(1);
        }
        if (!t.empty()) {
            out.push_back(t);
        }
    }
    return out;
}

SlotTagger SlotTagger::train_default() {
    std::vector<float> rows;
    std::vector<std::size_t> labels;
    for (const std::string_view sentence : kDataset) {
        std::vector<std::string_view> tokens;
        for (const std::string_view raw : slot_tokens(sentence)) {
            const auto [word, tag] = annotated(raw);
            tokens.push_back(word);
            labels.push_back(static_cast<std::size_t>(tag));
        }
        const Tensor x = features_of(tokens);
        rows.insert(rows.end(), x.data().begin(), x.data().end());
    }
    Tensor x(Shape{labels.size(), kSlotFeatures});
    std::ranges::copy(rows, x.data().begin());

    Mlp net(kSizes, Activation::Tanh, kSeed);
    for (int step = 0; step < kSteps; ++step) {
        (void)net.train_step_sparse(x, labels, kLearningRate);
    }
    SlotTagger t(std::move(net));
    const Tensor logits = t.net_.forward(x);
    std::size_t correct = 0;
    for (std::size_t r = 0; r < labels.size(); ++r) {
        correct += argmax(logits.data().subspan(r * kSlotTags, kSlotTags)) == labels[r] ? 1U : 0U;
    }
    t.training_accuracy_ = static_cast<float>(correct) / static_cast<float>(labels.size());
    return t;
}

const SlotTagger& SlotTagger::default_model() {
    static const SlotTagger model = train_default();
    return model;
}

std::vector<SlotTag> SlotTagger::tag(std::string_view text) const {
    const auto tokens = slot_tokens(text);
    if (tokens.empty()) {
        return {};
    }
    return tags_of(run_net(features_of(tokens)), tokens.size());
}

std::vector<float> SlotTagger::confidences(std::string_view text) const {
    const auto tokens = slot_tokens(text);
    if (tokens.empty()) {
        return {};
    }
    return confidences_of(run_net(features_of(tokens)), tokens.size());
}

IntentSlots SlotTagger::extract(std::string_view text) const {
    // One forward pass gives both the tags and their confidences (M5.116).
    const auto tokens = slot_tokens(text);
    if (tokens.empty()) {
        return {};
    }
    const Tensor logits = run_net(features_of(tokens));
    const auto tags = tags_of(logits, tokens.size());
    const auto conf = confidences_of(logits, tokens.size());
    const auto least = [&conf](std::size_t from, std::size_t to) {
        float m = conf[from];
        for (std::size_t k = from + 1; k < to; ++k) {
            m = std::min(m, conf[k]);
        }
        return m;
    };
    IntentSlots out;
    bool seen_object = false;
    bool seen_destination = false;
    bool seen_goal = false;
    std::size_t i = 0;
    while (i < tokens.size()) {
        const SlotTag t = tags[i];
        std::size_t j = i + 1;
        while (j < tokens.size() && tags[j] == t) {
            ++j;
        }
        // The span as written: from the first token's start to the last token's end.
        const auto begin = static_cast<std::size_t>(tokens[i].data() - text.data());
        const auto end = static_cast<std::size_t>(tokens[j - 1].data() - text.data()) + tokens[j - 1].size();
        const std::string_view span = text.substr(begin, end - begin);
        if (t == SlotTag::Object && !seen_object) {
            out.object = std::string(span);
            out.object_confidence = least(i, j);
            seen_object = true;
        } else if (t == SlotTag::Destination && !seen_destination) {
            out.destination = std::string(span);
            out.destination_confidence = least(i, j);
            seen_destination = true;
        } else if (t == SlotTag::Goal && !seen_goal) {
            seen_goal = true;
            std::string_view digits = span;
            if (digits.starts_with('#')) {
                digits.remove_prefix(1);
            }
            std::uint64_t id = 0;
            const auto r = std::from_chars(digits.data(), digits.data() + digits.size(), id);
            if (all_digits(digits) && r.ec == std::errc{} && r.ptr == digits.data() + digits.size()) {
                out.goal = id;
                out.goal_confidence = least(i, j);
            }
        }
        i = j;
    }
    return out;
}

std::uint64_t SlotTagger::first_layer_macs(std::string_view text) const {
    const auto tokens = slot_tokens(text);
    if (tokens.empty()) {
        return 0;
    }
    const Tensor x = features_of(tokens);
    return static_cast<std::uint64_t>(std::ranges::count_if(x.data(), [](float v) { return v != 0.0F; })) *
           net_.layers()[0].w.shape()[1];
}

}  // namespace aios::nn
