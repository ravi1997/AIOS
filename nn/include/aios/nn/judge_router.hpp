#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "aios/core/budget.hpp"
#include "aios/core/judge.hpp"
#include "aios/core/proposal.hpp"

/// Judge router (roadmap M5.6): asks the cheapest sufficient level, L0 (rule tables) up to L4 (the
/// largest model), and is itself a Judge, so callers cannot tell a routed judgment from a direct one.
/// Like every Judge it only proposes; it holds no authority.
namespace aios::nn {

template <class T>
class JudgeRouter {
public:
    using output_type = T;
    using Result = std::expected<core::Proposal<T>, core::JudgeError>;
    using Fn = std::function<Result(const core::ContextView&, core::Budget)>;

    static constexpr std::uint8_t kMaxLevel = 4;

    /// Adds level `level` (0..kMaxLevel, strictly above the previous one). `cost` is what one call
    /// may spend and is exactly the budget the level is given. Its answer is sufficient when its
    /// confidence is at least `min_confidence`, or when it gives no confidence at all (rule tables
    /// either answer or do not). Throws std::invalid_argument on a malformed level.
    void add_level(std::uint8_t level, core::Budget cost, float min_confidence, Fn judge) {
        if (level > kMaxLevel || (!levels_.empty() && level <= levels_.back().level) ||
            !(min_confidence == min_confidence) || !judge) {  // NOLINT(misc-redundant-expression): NaN check
            throw std::invalid_argument("aios::nn::JudgeRouter::add_level: malformed or out-of-order level");
        }
        levels_.push_back(
            Level{.level = level, .cost = cost, .min_confidence = min_confidence, .judge = std::move(judge)});
    }

    /// Any core::Judge, copied into the router.
    template <core::Judge J>
        requires std::same_as<typename J::output_type, T>
    void add_level(std::uint8_t level, core::Budget cost, float min_confidence, J judge) {
        add_level(level, cost, min_confidence,
                  Fn([j = std::move(judge)](const core::ContextView& v, core::Budget b) { return j.judge(v, b); }));
    }

    /// Tries levels in ascending order, skipping any whose cost no longer fits what is left of
    /// `budget`. NoAnswer, OverBudget and insufficient confidence escalate; Internal stops routing so a
    /// bug is never hidden behind a later level. The returned Proposal keeps the answering level's
    /// JudgeId and is charged the cost of every level that ran. Errors: OverBudget when no level was
    /// affordable, NoAnswer when levels ran but none was sufficient (or there are no levels).
    [[nodiscard]] Result judge(const core::ContextView& view, core::Budget budget) const {
        core::Budget left = budget;
        core::Budget spent{};
        bool ran = false;
        for (const Level& l : levels_) {
            if (!left.covers(l.cost)) {
                continue;
            }
            left = core::Budget{.cpu_ns = left.cpu_ns - l.cost.cpu_ns,
                                .memory_bytes = left.memory_bytes - l.cost.memory_bytes,
                                .tokens = left.tokens - l.cost.tokens};
            spent = spent + l.cost;
            ran = true;
            Result r = l.judge(view, l.cost);
            if (!r) {
                if (r.error().code == core::JudgeErrorCode::Internal) {
                    r.error().detail = "L" + std::to_string(l.level) + ": " + r.error().detail;
                    return r;
                }
                continue;
            }
            // A NaN confidence compares false, so it is never sufficient.
            if (!r->confidence || *r->confidence >= l.min_confidence) {
                r->cost = spent;
                return r;
            }
        }
        if (!ran && !levels_.empty()) {
            return std::unexpected(
                core::JudgeError{.code = core::JudgeErrorCode::OverBudget, .detail = "no judge level fits the budget"});
        }
        return std::unexpected(
            core::JudgeError{.code = core::JudgeErrorCode::NoAnswer, .detail = "no judge level was sufficient"});
    }

    [[nodiscard]] std::size_t levels() const noexcept { return levels_.size(); }

private:
    struct Level {
        std::uint8_t level;
        core::Budget cost;
        float min_confidence;
        Fn judge;
    };
    std::vector<Level> levels_;
};

}  // namespace aios::nn
