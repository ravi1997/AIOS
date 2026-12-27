#include "aios/nn/command_completer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "aios/nn/attention.hpp"
#include "aios/nn/model_file.hpp"
#include "aios/nn/tensor.hpp"
#include "aios/nn/trainer.hpp"

namespace aios::nn {
namespace {

/// Training corpus: one command per line, repeated so the common completions win greedy decoding.
// The AIOS shell's own command lines (roadmap M5.38a), each at most 22 characters so it fits the
// context with its framing '\n's.
constexpr std::string_view kCorpus =
    "help\nls\ndo read 1\napprove\nhistory\nexplain\naudit\noutbox\ndo archive 2\ncancel\n"
    "say find the budget\ndo delete 3\ndo mail 4\nquit\nhistory\nexplain\napprove\nsay organize notes\n"
    "outbox\naudit\ndo read 1\nls\nhelp\nsay cancel goal 1\n"
    // Other ids and goals (M5.40b), so a number ends the line whatever its digits. None of these is
    // in eval.cpp's held-out lines.
    "do read 6\ndo archive 3\ndo mail 5\ndo delete 4\ndo read 8\ndo archive 9\ndo mail 7\ndo delete 11\n"
    "say cancel goal 3\ndo read 1\ndo archive 5\ndo mail 2\ndo delete 9\ndo read 11\nsay cancel goal 8\n";

constexpr TransformerConfig kConfig{
    .vocab = kCommandAlphabet.size(), .d_model = 24, .n_heads = 2, .d_ff = 48, .n_layers = 1, .max_seq = 24};
constexpr std::uint64_t kSeed = 21;
constexpr std::size_t kSteps = 600;

std::optional<std::uint32_t> token_of(char c) {
    const auto at = kCommandAlphabet.find(c);
    if (at == std::string_view::npos) {
        return std::nullopt;
    }
    return static_cast<std::uint32_t>(at);
}

/// Arg-max of a [1, vocab] row, lowest id on ties (the same rule as TinyTransformer::generate).
std::uint32_t argmax(const Tensor& row) {
    std::uint32_t best = 0;
    for (std::size_t j = 1; j < row.shape()[1]; ++j) {
        if (row.at(0, j) > row.at(0, best)) {
            best = static_cast<std::uint32_t>(j);
        }
    }
    return best;
}

}  // namespace

CommandCompleter CommandCompleter::train_default() {
    TinyTransformer model(kConfig, kSeed);
    // One example per line, framed by '\n' on both sides exactly as complete() frames a prompt, so
    // every command is learned at the positions it is decoded at. Lines are visited in corpus order.
    std::vector<std::vector<std::uint32_t>> lines{{0}};
    for (const char c : kCorpus) {
        const auto t = token_of(c);
        if (!t) {
            throw std::logic_error("command completer: corpus character outside the alphabet");
        }
        lines.back().push_back(*t);
        if (c == '\n') {
            lines.push_back({0});
        }
    }
    lines.pop_back();
    Trainer trainer(model, AdamConfig{.lr = 3e-3F});
    for (std::size_t i = 0; i < kSteps; ++i) {
        const std::span<const std::uint32_t> line = lines[i % lines.size()];
        (void)trainer.step(line.first(line.size() - 1), line.subspan(1));
    }
    return CommandCompleter(std::move(model));
}

CommandCompleter::CommandCompleter(TinyTransformer model) : model_(std::move(model)) {
    const TransformerConfig& c = model_.config();
    if (c.vocab != kCommandAlphabet.size() || c.max_seq < 3 || c.max_seq > kMaxContext) {
        throw std::invalid_argument("command completer: model does not fit the command alphabet");
    }
    hash_ = model_file_hash(save_model(model_));
}

std::optional<CommandCompleter::Completion> CommandCompleter::complete(std::string_view prefix) const {
    auto one = complete_k(prefix, 1);
    if (!one) {
        return std::nullopt;
    }
    return std::move(one->front());
}

std::optional<std::vector<CommandCompleter::Completion>> CommandCompleter::complete_k(std::string_view prefix,
                                                                                      std::size_t k) const {
    if (prefix.size() > max_prefix()) {
        return std::nullopt;
    }
    std::vector<std::uint32_t> prompt{0};  // '\n': a command starts a line
    for (const char c : prefix) {
        const auto t = token_of(c);
        if (!t || *t == 0) {
            return std::nullopt;
        }
        prompt.push_back(*t);
    }
    KvCache start = model_.make_cache();
    Tensor first{Shape{}};
    for (const std::uint32_t t : prompt) {
        first = model_.step(start, t);
    }
    // Pick the k best first tokens by repeated arg-max over those not yet picked (lowest id on ties),
    // so the first pick is argmax() itself.
    std::vector<std::uint32_t> picked;
    const std::size_t vocab = first.shape()[1];
    while (picked.size() < k && picked.size() < vocab) {
        std::optional<std::uint32_t> best;
        for (std::uint32_t j = 0; j < vocab; ++j) {
            if (std::ranges::find(picked, j) != picked.end()) {
                continue;
            }
            if (!best || first.at(0, j) > first.at(0, *best)) {
                best = j;
            }
        }
        picked.push_back(*best);  // NOLINT(bugprone-unchecked-optional-access): vocab > picked.size()
    }
    std::vector<Completion> out;
    for (const std::uint32_t lead : picked) {
        KvCache cache = start;
        Tensor logits = first;
        Completion c{.text = {}, .confidence = 1.0F};
        std::uint32_t next = lead;
        while (true) {
            c.confidence *= ref::softmax_rows(logits).at(0, next);
            if (next == 0) {
                break;
            }
            c.text.push_back(kCommandAlphabet[next]);
            if (cache.size() == cache.capacity()) {
                break;
            }
            logits = model_.step(cache, next);
            next = argmax(logits);
        }
        out.push_back(std::move(c));
    }
    return out;
}

std::expected<core::Proposal<std::string>, core::JudgeError> CommandCompleter::judge(const core::ContextView& view,
                                                                                     core::Budget budget) const {
    if (!budget.covers(kCost)) {
        return std::unexpected(
            core::JudgeError{.code = core::JudgeErrorCode::OverBudget, .detail = "command completer"});
    }
    for (const core::Claim& claim : view.claims()) {
        if (claim.predicate != "command_prefix" || claim.status != core::EpistemicStatus::UserAsserted) {
            continue;
        }
        if (claim.object.size() > max_prefix()) {
            return std::unexpected(
                core::JudgeError{.code = core::JudgeErrorCode::OverBudget, .detail = "command prefix too long"});
        }
        auto c = complete(claim.object);
        if (!c) {
            return std::unexpected(core::JudgeError{.code = core::JudgeErrorCode::NoAnswer,
                                                    .detail = "command prefix outside the alphabet"});
        }
        return core::Proposal<std::string>{.value = std::move(c->text),
                                           .confidence = c->confidence,
                                           .justification = {claim.id},
                                           .label = claim.label,
                                           .cost = kCost,
                                           .judge = core::JudgeId{hash_}};
    }
    return std::unexpected(
        core::JudgeError{.code = core::JudgeErrorCode::NoAnswer, .detail = "no command prefix claim"});
}

std::expected<CompleterFile, ModelFileRegistration> load_completer_file(std::span<const std::uint8_t> file) {
    auto model = load_model(file);
    if (!model) {
        return std::unexpected(ModelFileRegistration::Malformed);
    }
    const TransformerConfig& c = model->config();
    if (c.vocab != kCommandAlphabet.size() || c.max_seq < 3 || c.max_seq > CommandCompleter::kMaxContext) {
        return std::unexpected(ModelFileRegistration::NotACompleter);
    }
    // std::function needs a copyable callable; the completer is shared, never copied per call.
    auto completer = std::make_shared<const CommandCompleter>(std::move(*model));
    return CompleterFile{.id = core::JudgeId{model_file_hash(file)},
                         .judge = [completer](const core::ContextView& view, core::Budget budget) {
                             return completer->judge(view, budget);
                         }};
}

std::expected<core::JudgeId, ModelFileRegistration> register_completer_file(ModelRegistry<std::string>& registry,
                                                                            std::string name, std::uint32_t version,
                                                                            std::span<const std::uint8_t> file) {
    auto loaded = load_completer_file(file);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    auto added = registry.add(std::move(name), version, loaded->id, std::move(loaded->judge));
    if (!added) {
        return std::unexpected(added.error() == RegistryError::DuplicateId ? ModelFileRegistration::DuplicateId
                                                                           : ModelFileRegistration::DuplicateVersion);
    }
    return loaded->id;
}

}  // namespace aios::nn
