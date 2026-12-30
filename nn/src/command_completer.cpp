#include "aios/nn/command_completer.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "aios/nn/attention.hpp"
#include "aios/nn/gguf_transformer.hpp"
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
    .vocab = kCommandAlphabet.size(), .d_model = 32, .n_heads = 4, .d_ff = 32, .n_layers = 1, .max_seq = 24};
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

CommandCompleter::CommandCompleter(TinyTransformer model, std::uint64_t id) : CommandCompleter(std::move(model)) {
    hash_ = id;
}

std::optional<CommandCompleter::Completion> CommandCompleter::complete(std::string_view prefix) const {
    auto one = complete_k(prefix, 1);
    if (!one) {
        return std::nullopt;
    }
    return std::move(one->front());
}

namespace {

/// CommandCompleter::complete_k over any model with make_cache() and step() (TinyTransformer, or
/// Q8Transformer for Q8CommandCompleter, M5.73), so both decode the same way.
template <typename Model>
std::optional<std::vector<CommandCompleter::Completion>> complete_k_with(const Model& model, std::size_t max_prefix,
                                                                         std::string_view prefix, std::size_t k) {
    if (prefix.size() > max_prefix) {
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
    KvCache start = model.make_cache();
    Tensor first{Shape{}};
    for (const std::uint32_t t : prompt) {
        first = model.step(start, t);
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
    std::vector<CommandCompleter::Completion> out;
    for (const std::uint32_t lead : picked) {
        KvCache cache = start;
        Tensor logits = first;
        CommandCompleter::Completion c{.text = {}, .confidence = 1.0F};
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
            logits = model.step(cache, next);
            next = argmax(logits);
        }
        out.push_back(std::move(c));
    }
    return out;
}

}  // namespace

std::optional<std::vector<CommandCompleter::Completion>> CommandCompleter::complete_k(std::string_view prefix,
                                                                                      std::size_t k) const {
    return complete_k_with(model_, max_prefix(), prefix, k);
}

namespace {

/// CommandCompleter::judge for any completer with complete(), max_prefix() and model_hash().
template <typename Completer>
std::expected<core::Proposal<std::string>, core::JudgeError> judge_with(const Completer& completer,
                                                                        const core::ContextView& view,
                                                                        core::Budget budget) {
    if (!budget.covers(CommandCompleter::kCost)) {
        return std::unexpected(
            core::JudgeError{.code = core::JudgeErrorCode::OverBudget, .detail = "command completer"});
    }
    for (const core::Claim& claim : view.claims()) {
        if (claim.predicate != "command_prefix" || claim.status != core::EpistemicStatus::UserAsserted) {
            continue;
        }
        if (claim.object.size() > completer.max_prefix()) {
            return std::unexpected(
                core::JudgeError{.code = core::JudgeErrorCode::OverBudget, .detail = "command prefix too long"});
        }
        auto c = completer.complete(claim.object);
        if (!c) {
            return std::unexpected(core::JudgeError{.code = core::JudgeErrorCode::NoAnswer,
                                                    .detail = "command prefix outside the alphabet"});
        }
        return core::Proposal<std::string>{.value = std::move(c->text),
                                           .confidence = c->confidence,
                                           .justification = {claim.id},
                                           .label = claim.label,
                                           .cost = CommandCompleter::kCost,
                                           .judge = core::JudgeId{completer.model_hash()}};
    }
    return std::unexpected(
        core::JudgeError{.code = core::JudgeErrorCode::NoAnswer, .detail = "no command prefix claim"});
}

}  // namespace

std::expected<core::Proposal<std::string>, core::JudgeError> CommandCompleter::judge(const core::ContextView& view,
                                                                                     core::Budget budget) const {
    return judge_with(*this, view, budget);
}

Q8CommandCompleter::Q8CommandCompleter(Q8Transformer model, std::uint64_t file_hash)
    : model_(std::move(model)), hash_(file_hash) {
    const TransformerConfig& c = model_.config();
    if (c.vocab != kCommandAlphabet.size() || c.max_seq < 3 || c.max_seq > CommandCompleter::kMaxContext) {
        throw std::invalid_argument("command completer: model does not fit the command alphabet");
    }
}

std::optional<CommandCompleter::Completion> Q8CommandCompleter::complete(std::string_view prefix) const {
    auto one = complete_k(prefix, 1);
    if (!one) {
        return std::nullopt;
    }
    return std::move(one->front());
}

std::optional<std::vector<CommandCompleter::Completion>> Q8CommandCompleter::complete_k(std::string_view prefix,
                                                                                        std::size_t k) const {
    return complete_k_with(model_, max_prefix(), prefix, k);
}

std::expected<core::Proposal<std::string>, core::JudgeError> Q8CommandCompleter::judge(const core::ContextView& view,
                                                                                       core::Budget budget) const {
    return judge_with(*this, view, budget);
}

Q4CommandCompleter::Q4CommandCompleter(Q4Transformer model, std::uint64_t file_hash)
    : model_(std::move(model)), hash_(file_hash) {
    const TransformerConfig& c = model_.config();
    if (c.vocab != kCommandAlphabet.size() || c.max_seq < 3 || c.max_seq > CommandCompleter::kMaxContext) {
        throw std::invalid_argument("command completer: model does not fit the command alphabet");
    }
}

std::optional<CommandCompleter::Completion> Q4CommandCompleter::complete(std::string_view prefix) const {
    auto one = complete_k(prefix, 1);
    if (!one) {
        return std::nullopt;
    }
    return std::move(one->front());
}

std::optional<std::vector<CommandCompleter::Completion>> Q4CommandCompleter::complete_k(std::string_view prefix,
                                                                                        std::size_t k) const {
    return complete_k_with(model_, max_prefix(), prefix, k);
}

std::expected<core::Proposal<std::string>, core::JudgeError> Q4CommandCompleter::judge(const core::ContextView& view,
                                                                                       core::Budget budget) const {
    return judge_with(*this, view, budget);
}

namespace {

bool fits_alphabet(const TransformerConfig& c) noexcept {
    return c.vocab == kCommandAlphabet.size() && c.max_seq >= 3 && c.max_seq <= CommandCompleter::kMaxContext &&
           completer_working_set_bytes(c) <= CommandCompleter::kCost.memory_bytes &&
           completer_macs(c) <= kMaxCompleterMacs;
}

template <typename Completer>
CompleterFile shared_judge(std::uint64_t id, Completer completer, std::uint64_t working_set_bytes,
                           std::string_view weights = "f32") {
    // std::function needs a copyable callable; the completer is shared, never copied per call.
    auto shared = std::make_shared<const Completer>(std::move(completer));
    return CompleterFile{
        .id = core::JudgeId{id},
        .judge = [shared](const core::ContextView& view, core::Budget budget) { return shared->judge(view, budget); },
        .complete = [shared](std::string_view prefix) { return shared->complete(prefix); },
        .complete_k = [shared](std::string_view prefix, std::size_t k) { return shared->complete_k(prefix, k); },
        .working_set_bytes = working_set_bytes,
        .weights = weights};
}

/// M5.73: a GGUF file (gguf_transformer.hpp) with Q8_0 matrices runs as a Q8CommandCompleter, one
/// with F32 matrices as a CommandCompleter, one with Q4_0 matrices as a Q4CommandCompleter (M5.94);
/// each is identified, and its proposals name it, by fnv1a64 of the whole file (M5.98).
std::expected<CompleterFile, ModelFileRegistration> load_gguf_completer(std::span<const std::uint8_t> file) {
    const std::uint64_t id = fnv1a64(file);
    auto q8 = load_gguf_q8_transformer(file);
    if (q8) {
        if (!fits_alphabet(q8->config())) {
            return std::unexpected(ModelFileRegistration::NotACompleter);
        }
        const std::uint64_t bytes = completer_working_set_bytes(q8->config());
        return shared_judge(id, Q8CommandCompleter(std::move(*q8), id), bytes, "q8_0");
    }
    if (q8.error() != GgufModelError::WrongTensorType) {
        return std::unexpected(ModelFileRegistration::Malformed);
    }
    // M5.94 review: Q4_0 before the dense loader, which would read Q4_0 tensors by dequantising them
    // and answer as a CommandCompleter under its native model hash instead of the file's.
    auto q4 = load_gguf_q4_transformer(file);
    if (q4) {
        if (!fits_alphabet(q4->config())) {
            return std::unexpected(ModelFileRegistration::NotACompleter);
        }
        const std::uint64_t bytes = completer_working_set_bytes(q4->config());
        return shared_judge(id, Q4CommandCompleter(std::move(*q4), id), bytes, "q4_0");
    }
    if (q4.error() != GgufModelError::WrongTensorType) {
        return std::unexpected(ModelFileRegistration::Malformed);
    }
    auto f32 = load_gguf_transformer(file);
    if (!f32) {
        return std::unexpected(ModelFileRegistration::Malformed);
    }
    if (!fits_alphabet(f32->config())) {
        return std::unexpected(ModelFileRegistration::NotACompleter);
    }
    const std::uint64_t bytes = completer_working_set_bytes(f32->config());
    return shared_judge(id, CommandCompleter(std::move(*f32), id), bytes);
}

}  // namespace

namespace {

/// Any completer dimension past this is over both budgets anyway; capping there first keeps every
/// product below 2^52, so the 64-bit arithmetic cannot wrap whatever shape a file declares.
constexpr std::size_t kMaxCompleterDim = 4096;

bool oversized(const TransformerConfig& c) noexcept {
    return c.d_model > kMaxCompleterDim || c.d_ff > kMaxCompleterDim || c.vocab > kMaxCompleterDim ||
           c.n_heads > kMaxCompleterDim || c.n_layers > kMaxCompleterDim || c.max_seq > kMaxCompleterDim;
}

}  // namespace

std::uint64_t completer_working_set_bytes(const TransformerConfig& c) noexcept {
    if (oversized(c)) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    const auto n = [](std::size_t v) { return static_cast<std::uint64_t>(v); };
    const std::uint64_t kv = 2 * n(c.n_layers) * n(c.max_seq) * n(c.d_model) * sizeof(float);
    const std::uint64_t step =
        (4 * n(c.d_model) + n(c.d_ff) + n(c.vocab) + n(c.n_heads) * n(c.max_seq)) * sizeof(float);
    return (2 * kv) + step;
}

std::uint64_t completer_macs(const TransformerConfig& c) noexcept {
    if (oversized(c)) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    const auto n = [](std::size_t v) { return static_cast<std::uint64_t>(v); };
    const std::uint64_t d = n(c.d_model);
    const std::uint64_t per_layer = (4 * d * d) + (2 * d * n(c.d_ff)) + (n(c.max_seq) * d);
    return n(c.max_seq) * ((n(c.n_layers) * per_layer) + (n(c.vocab) * d));
}

std::expected<CompleterFile, ModelFileRegistration> load_completer_file(std::span<const std::uint8_t> file) {
    if (file.size() >= 4 && file[0] == 'G' && file[1] == 'G' && file[2] == 'U' && file[3] == 'F') {
        return load_gguf_completer(file);
    }
    auto model = load_model(file);
    if (!model) {
        return std::unexpected(ModelFileRegistration::Malformed);
    }
    // M5.81: the same shape, memory and CPU bounds as a GGUF completer.
    if (!fits_alphabet(model->config())) {
        return std::unexpected(ModelFileRegistration::NotACompleter);
    }
    const std::uint64_t bytes = completer_working_set_bytes(model->config());
    return shared_judge(model_file_hash(file), CommandCompleter(std::move(*model)), bytes);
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
