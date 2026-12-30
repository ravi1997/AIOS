#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "aios/core/judge.hpp"
#include "aios/nn/model_registry.hpp"
#include "aios/nn/q8_transformer.hpp"
#include "aios/nn/transformer.hpp"

namespace aios::nn {

/// Characters a command completer reads and writes, one token each; '\n' (token 0) ends a line.
inline constexpr std::string_view kCommandAlphabet = "\n #-./0123456789abcdefghijklmnopqrstuvwxyz";

/// A small trained transformer judge (roadmap M5.21): completes the shell command a user has started
/// typing, character by character, with greedy decoding. Trained deterministically on an in-repo
/// corpus, so its model hash (which is also its JudgeId) is the same on every machine. As a Judge it
/// only proposes text; it holds no authority to run anything.
class CommandCompleter {
public:
    using output_type = std::string;

    struct Completion {
        std::string text;  ///< the rest of the line, without the '\n'
        float confidence;  ///< product of the softmax probabilities of the chosen tokens
    };

    /// Trains on the built-in corpus from a fixed seed. Same bits on every machine.
    [[nodiscard]] static CommandCompleter train_default();

    /// Wraps a model (for example one loaded from a model file). Throws std::invalid_argument unless its
    /// vocabulary is kCommandAlphabet and its context holds a prompt and one more token (3 <= max_seq <= kMaxContext).
    explicit CommandCompleter(TinyTransformer model);

    /// The same, but identified by `id` (for example fnv1a64 of the GGUF file it was read from, M5.98)
    /// instead of the model_file_hash of its native file.
    CommandCompleter(TinyTransformer model, std::uint64_t id);

    /// Completes `prefix` until the model ends the line or the context is full. nullopt when the prefix
    /// has a '\n' or a character outside kCommandAlphabet, or is longer than max_prefix().
    [[nodiscard]] std::optional<Completion> complete(std::string_view prefix) const;

    /// The k best first characters, best first (lowest token on ties), each continued greedily like
    /// complete(); the first is complete()'s answer. An empty text ends the line at once. Fewer than k
    /// only when k exceeds the vocabulary. nullopt exactly when complete() refuses (M5.52).
    [[nodiscard]] std::optional<std::vector<Completion>> complete_k(std::string_view prefix, std::size_t k) const;

    /// Reads the first UserAsserted Claim with predicate "command_prefix" and proposes its completion.
    /// OverBudget if the budget does not cover kCost or the prefix is longer than max_prefix(); NoAnswer
    /// without such a claim or for a prefix outside the alphabet.
    [[nodiscard]] std::expected<core::Proposal<std::string>, core::JudgeError> judge(const core::ContextView& view,
                                                                                     core::Budget budget) const;

    /// model_file_hash of the native model file, or the id it was given. Also used as the JudgeId.
    [[nodiscard]] std::uint64_t model_hash() const noexcept { return hash_; }
    [[nodiscard]] const TinyTransformer& model() const noexcept { return model_; }
    /// Longest prefix completed: the prompt is '\n' + prefix and must leave room for one more token.
    [[nodiscard]] std::size_t max_prefix() const noexcept { return model_.config().max_seq - 2; }

    /// Longest context any completer is charged for. Models with a longer max_seq are refused.
    static constexpr std::size_t kMaxContext = 64;
    /// Conservative cost per judgment: at most kMaxContext cached decode steps of a tiny model. cpu_ns is
    /// about 15x the costliest completion measured by `aios-nn-bench --judges` (M5.27: ~32 us on a
    /// desktop x86-64 Release build); CI fails if a measured judgment exceeds it.
    static constexpr core::Budget kCost{.cpu_ns = 500'000, .memory_bytes = 512 * 1024, .tokens = kMaxContext};

private:
    TinyTransformer model_;
    std::uint64_t hash_{0};
};

/// A completer over Q8_0 weights read from a GGUF file (roadmap M5.73): the same decoding, judging,
/// cost and contracts as CommandCompleter, identified by the hash of the file it came from.
class Q8CommandCompleter {
public:
    /// Throws std::invalid_argument unless the model fits kCommandAlphabet and kMaxContext, as
    /// CommandCompleter's constructor does.
    Q8CommandCompleter(Q8Transformer model, std::uint64_t file_hash);

    [[nodiscard]] std::optional<CommandCompleter::Completion> complete(std::string_view prefix) const;
    [[nodiscard]] std::optional<std::vector<CommandCompleter::Completion>> complete_k(std::string_view prefix,
                                                                                      std::size_t k) const;
    [[nodiscard]] std::expected<core::Proposal<std::string>, core::JudgeError> judge(const core::ContextView& view,
                                                                                     core::Budget budget) const;
    [[nodiscard]] std::uint64_t model_hash() const noexcept { return hash_; }
    [[nodiscard]] std::size_t max_prefix() const noexcept { return model_.config().max_seq - 2; }

private:
    Q8Transformer model_;
    std::uint64_t hash_{0};
};

/// A completer over Q4_0 weights read from a GGUF file (roadmap M5.94): Q8CommandCompleter's decoding,
/// judging, cost and contracts over q4_matmul, identified by the hash of the file it came from.
class Q4CommandCompleter {
public:
    /// Throws std::invalid_argument unless the model fits kCommandAlphabet and kMaxContext.
    Q4CommandCompleter(Q4Transformer model, std::uint64_t file_hash);

    [[nodiscard]] std::optional<CommandCompleter::Completion> complete(std::string_view prefix) const;
    [[nodiscard]] std::optional<std::vector<CommandCompleter::Completion>> complete_k(std::string_view prefix,
                                                                                      std::size_t k) const;
    [[nodiscard]] std::expected<core::Proposal<std::string>, core::JudgeError> judge(const core::ContextView& view,
                                                                                     core::Budget budget) const;
    [[nodiscard]] std::uint64_t model_hash() const noexcept { return hash_; }
    [[nodiscard]] std::size_t max_prefix() const noexcept { return model_.config().max_seq - 2; }

private:
    Q4Transformer model_;
    std::uint64_t hash_{0};
};

/// Why register_completer_file refused a file.
enum class ModelFileRegistration : std::uint8_t {
    Malformed,         ///< neither a native model file (load_model) nor a GGUF transformer (M5.73)
    NotACompleter,     ///< a valid model whose vocabulary or context does not fit CommandCompleter
    DuplicateId,       ///< the registry already holds this exact file
    DuplicateVersion,  ///< the name already has this version
};

/// A native completer model file, loaded and ready to register: its file hash and its judge.
struct CompleterFile {
    core::JudgeId id;
    ModelRegistry<std::string>::Fn judge;
    /// The loaded completer's complete and complete_k, so a candidate can be timed before `model use`
    /// (M5.91), and its completer_working_set_bytes.
    std::function<std::optional<CommandCompleter::Completion>(std::string_view)> complete;
    std::function<std::optional<std::vector<CommandCompleter::Completion>>(std::string_view, std::size_t)> complete_k;
    std::uint64_t working_set_bytes{0};
    /// The weight type of the engine that answers (M5.102): "f32", "q8_0" or "q4_0".
    std::string_view weights{"f32"};
};

/// The bytes one complete_k call holds for a completer of this shape (M5.73 review): two KV caches (the
/// prompt's and the copy each candidate decodes in) plus per-step activations. A loaded GGUF completer
/// must fit CommandCompleter::kCost.memory_bytes, the budget its judge charges.
[[nodiscard]] std::uint64_t completer_working_set_bytes(const TransformerConfig& c) noexcept;

/// Multiply-accumulates of one whole-window completion (every position of max_seq), the CPU bound a
/// loaded GGUF completer must meet: kMaxCompleterMacs is 16 times the shipped shape's cost, so a
/// candidate may be wider or deeper but cannot outrun kCost.cpu_ns by orders of magnitude.
[[nodiscard]] std::uint64_t completer_macs(const TransformerConfig& c) noexcept;
inline constexpr std::uint64_t kMaxCompleterMacs = 4'000'000;

/// Loads a native model file as a CommandCompleter without registering it (Malformed or NotACompleter
/// on error). Since M5.73 a GGUF file (magic "GGUF") loads too: Q8_0 matrices as a Q8CommandCompleter,
/// F32 ones as a CommandCompleter, Q4_0 ones as a Q4CommandCompleter (M5.94), identified by fnv1a64 of the whole file;
/// a GGUF shape past completer_working_set_bytes or completer_macs bounds is NotACompleter. Used by
/// register_completer_file and by callers that own another kind of registry.
[[nodiscard]] std::expected<CompleterFile, ModelFileRegistration> load_completer_file(
    std::span<const std::uint8_t> file);

/// Loads a native model file (model_file.hpp) as a CommandCompleter and registers it under `name` and
/// `version`, identified by model_file_hash(file), so every Proposal it makes pins the exact weights
/// (roadmap M5.28a). Returns that id. Nothing is registered on any error.
[[nodiscard]] std::expected<core::JudgeId, ModelFileRegistration> register_completer_file(
    ModelRegistry<std::string>& registry, std::string name, std::uint32_t version, std::span<const std::uint8_t> file);

}  // namespace aios::nn
