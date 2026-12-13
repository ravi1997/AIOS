#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "aios/core/budget.hpp"
#include "aios/core/id.hpp"
#include "aios/core/judge.hpp"
#include "aios/core/proposal.hpp"

/// Model manager (roadmap M5.7): versioned judges in a registry keyed by model hash. Each name has
/// one active version; swapping versions never forgets an old one, so the JudgeId on any earlier
/// Proposal still resolves to the exact model (name and version) that produced it.
/// Models loaded from native model files register by file hash via register_completer_file (M5.28a).
/// GovernedModelRegistry (governed_registry.hpp) makes swaps Governor-authorised Steps with Claims (M5.28b).
namespace aios::nn {

enum class RegistryError : std::uint8_t {
    DuplicateId,       ///< another model already has this JudgeId (model hash)
    DuplicateVersion,  ///< this name already has this version
    EmptyJudge,        ///< no callable to run
    UnknownModel,      ///< no such name, or no such version of it
};

struct ModelInfo {
    std::string name;
    std::uint32_t version{0};
    core::JudgeId id;
};

/// One change of the active version of a name, in the order it happened.
struct ModelSwap {
    std::string name;
    core::JudgeId from;
    core::JudgeId to;
};

template <class T>
class ModelRegistry {
public:
    using Result = std::expected<core::Proposal<T>, core::JudgeError>;
    using Fn = std::function<Result(const core::ContextView&, core::Budget)>;

    /// Registers `version` of `name`, identified by `id` (its model hash). The first version of a
    /// name becomes active; later ones wait for activate().
    std::expected<void, RegistryError> add(std::string name, std::uint32_t version, core::JudgeId id, Fn judge) {
        if (!judge) {
            return std::unexpected(RegistryError::EmptyJudge);
        }
        for (const Entry& e : entries_) {
            if (e.info.id == id) {
                return std::unexpected(RegistryError::DuplicateId);
            }
            if (e.info.name == name && e.info.version == version) {
                return std::unexpected(RegistryError::DuplicateVersion);
            }
        }
        const bool first = !active_index(name).has_value();
        entries_.push_back(Entry{.info = ModelInfo{.name = std::move(name), .version = version, .id = id},
                                 .judge = std::move(judge),
                                 .active = first});
        return {};
    }

    /// Makes `version` the active model for `name`. A real change is appended to swaps().
    std::expected<void, RegistryError> activate(std::string_view name, std::uint32_t version) {
        std::optional<std::size_t> target;
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].info.name == name && entries_[i].info.version == version) {
                target = i;
            }
        }
        if (!target) {
            return std::unexpected(RegistryError::UnknownModel);
        }
        const std::size_t current = *active_index(name);  // a registered name always has one active
        if (current != *target) {
            entries_[current].active = false;
            entries_[*target].active = true;
            swaps_.push_back(ModelSwap{
                .name = std::string(name), .from = entries_[current].info.id, .to = entries_[*target].info.id});
        }
        return {};
    }

    [[nodiscard]] std::optional<ModelInfo> active(std::string_view name) const {
        const auto i = active_index(name);
        return i ? std::optional<ModelInfo>(entries_[*i].info) : std::nullopt;
    }

    /// The model hash registered for `version` of `name`, active or not.
    [[nodiscard]] std::optional<core::JudgeId> id_of(std::string_view name, std::uint32_t version) const {
        for (const Entry& e : entries_) {
            if (e.info.name == name && e.info.version == version) {
                return e.info.id;
            }
        }
        return std::nullopt;
    }

    /// Provenance lookup: which model a JudgeId names, active or not.
    [[nodiscard]] std::optional<ModelInfo> find(core::JudgeId id) const {
        for (const Entry& e : entries_) {
            if (e.info.id == id) {
                return e.info;
            }
        }
        return std::nullopt;
    }

    /// Runs the active model for `name`. The Proposal's JudgeId is set to that model's registered id,
    /// so provenance never depends on what the model reports about itself. NoAnswer for an unknown name.
    [[nodiscard]] Result judge(std::string_view name, const core::ContextView& view, core::Budget budget) const {
        const auto i = active_index(name);
        if (!i) {
            return std::unexpected(core::JudgeError{.code = core::JudgeErrorCode::NoAnswer,
                                                    .detail = "no model registered under that name"});
        }
        Result r = entries_[*i].judge(view, budget);
        if (r) {
            r->judge = entries_[*i].info.id;
        }
        return r;
    }

    /// Runs `version` of `name`, active or not, its Proposal stamped with that version's registered id.
    /// Read-only, like shadow(): used to score a candidate before anyone proposes activating it.
    [[nodiscard]] Result judge_version(std::string_view name, std::uint32_t version, const core::ContextView& view,
                                       core::Budget budget) const {
        for (const Entry& e : entries_) {
            if (e.info.name == name && e.info.version == version) {
                Result r = e.judge(view, budget);
                if (r) {
                    r->judge = e.info.id;
                }
                return r;
            }
        }
        return std::unexpected(
            core::JudgeError{.code = core::JudgeErrorCode::NoAnswer, .detail = "no such version of that model"});
    }

    /// One inactive version's answer, run beside the active one (M5.44 shadow evaluation).
    struct Shadow {
        ModelInfo model;
        Result result;
    };

    /// Runs every inactive version of `name`, in registration order, each Proposal stamped with that
    /// version's registered id. Read-only: nothing is activated and no swap is recorded, so a caller
    /// can compare candidates with the active model without ever acting on them.
    [[nodiscard]] std::vector<Shadow> shadow(std::string_view name, const core::ContextView& view,
                                             core::Budget budget) const {
        std::vector<Shadow> out;
        for (const Entry& e : entries_) {
            if (e.active || e.info.name != name) {
                continue;
            }
            Result r = e.judge(view, budget);
            if (r) {
                r->judge = e.info.id;
            }
            out.push_back(Shadow{.model = e.info, .result = std::move(r)});
        }
        return out;
    }

    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
    /// Every registered model, in registration order.
    [[nodiscard]] std::vector<ModelInfo> list() const {
        std::vector<ModelInfo> out;
        out.reserve(entries_.size());
        for (const Entry& e : entries_) {
            out.push_back(e.info);
        }
        return out;
    }
    [[nodiscard]] const std::vector<ModelSwap>& swaps() const noexcept { return swaps_; }

private:
    struct Entry {
        ModelInfo info;
        Fn judge;
        bool active{false};
    };

    [[nodiscard]] std::optional<std::size_t> active_index(std::string_view name) const {
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].active && entries_[i].info.name == name) {
                return i;
            }
        }
        return std::nullopt;
    }

    std::vector<Entry> entries_;  ///< append-only: a model is never forgotten
    std::vector<ModelSwap> swaps_;
};

}  // namespace aios::nn
