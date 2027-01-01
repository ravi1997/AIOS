#include "aios/sim/executor.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <utility>

namespace aios::sim {

std::optional<UndoReceipt> Executor::make_receipt(const core::Authorized<core::StepSpec>& step) const {
    UndoReceipt receipt;
    receipt.transaction_ = next_transaction_;
    receipt.authorization_ = step.audit();
    std::map<core::ObjectId, std::optional<core::ContentRef>> versions;
    for (const auto& effect : step.value().effects) {
        if (effect.op == core::Operation::Read || effect.op == core::Operation::Send ||
            effect.op == core::Operation::Export) {
            continue;
        }
        auto& entry = receipt.entries_[receipt.size_];
        entry.effect = effect;
        auto state = versions.find(effect.target);
        if (state == versions.end()) {
            std::optional<core::ContentRef> current;
            if (const auto version = store_->version(effect.target)) {
                const auto content = store_->blob(*version);
                if (content) {
                    current = core::ContentRef{*version, content->size()};
                }
            }
            state = versions.emplace(effect.target, current).first;
        }
        entry.before = state->second;
        if (effect.op == core::Operation::Create || effect.op == core::Operation::Write) {
            entry.after = effect.payload;
        }
        if (const auto* contract = governor_->contract(effect.contract)) {
            entry.inverse = contract->inverse;
        }
        if (entry.before) {
            if (const auto content = store_->content().get(*entry.before)) {
                receipt.holds_[receipt.size_] = store_->content().hold(*content);
            } else if (const auto stored = store_->blob(entry.before->digest)) {
                receipt.holds_[receipt.size_] = store_->content().hold(*stored);
            } else {
                return std::nullopt;  // broken version/content invariant: fail before consuming authority
            }
        }
        if (effect.op == core::Operation::Delete) {
            state->second = std::nullopt;
        } else {
            state->second = effect.payload;
        }
        ++receipt.size_;
    }
    if (receipt.size_ == 0) {
        return std::nullopt;
    }
    return receipt;
}

std::expected<void, ExecError> Executor::run(const core::Authorized<core::StepSpec>& step) {
    auto ran = run_impl(step, false);
    if (!ran) {
        return std::unexpected(ran.error());
    }
    return {};
}

std::expected<UndoReceipt, ExecError> Executor::run_with_receipt(const core::Authorized<core::StepSpec>& step) {
    auto ran = run_impl(step, true);
    if (!ran) {
        return std::unexpected(ran.error());
    }
    auto& receipt = ran.value();
    if (!receipt.has_value()) {
        return std::unexpected(ExecError::NoLocalEffects);
    }
    return std::move(receipt.value());
}

std::expected<std::optional<UndoReceipt>, ExecError> Executor::run_impl(const core::Authorized<core::StepSpec>& step,
                                                                        bool receipt_requested) {
    // Reject copied/replayed and foreign tokens before content or store state can disguise the
    // authority error. This check does not spend a fresh token; consume() does that at commit.
    if (!governor_->validate_authorization(step)) {
        return std::unexpected(ExecError::InvalidAuthorization);
    }
    if (!governor_->revalidate(step)) {
        return std::unexpected(ExecError::Revoked);
    }
    // Every content reference must resolve before anything commits, outbound effects included.
    // Read and Delete carry no content.
    for (const auto& effect : step.value().effects) {
        const bool carries = effect.op != core::Operation::Read && effect.op != core::Operation::Delete;
        if (carries && !store_->content().contains(effect.payload)) {
            return std::unexpected(ExecError::MissingContent);
        }
    }
    auto txn = store_->begin();
    std::vector<Outbox::Entry> outbound;
    bool changed_local = false;
    for (const auto& effect : step.value().effects) {
        if (effect.op == core::Operation::Send || effect.op == core::Operation::Export) {
            auto hold = store_->content().retain_hold(effect.payload);
            if (!hold) {
                txn.rollback();
                return std::unexpected(ExecError::MissingContent);
            }
            outbound.push_back(Outbox::Entry{effect, std::move(*hold)});
            continue;
        }
        changed_local = changed_local || effect.op != core::Operation::Read;
        if (!txn.apply(effect)) {
            txn.rollback();
            return std::unexpected(ExecError::EffectFailed);
        }
    }

    // Stage every hold and reserve geometrically before committing. No allocation or new hold is
    // needed during publication, even when the Step emits several effects.
    auto& sent = outbox_->sent_;
    const auto limit = sent.max_size();
    if (outbound.size() > limit - sent.size()) {
        throw std::length_error("Outbox capacity exceeded");
    }
    const auto required = sent.size() + outbound.size();
    if (required > sent.capacity()) {
        const auto growth = sent.capacity() + std::min(sent.capacity(), limit - sent.capacity());
        sent.reserve(std::max(required, growth));
    }

    auto receipt = receipt_requested ? make_receipt(step) : std::nullopt;
    if (receipt_requested && !receipt) {
        txn.rollback();
        return std::unexpected(ExecError::NoLocalEffects);
    }

    // Spend the authorisation only after every effect has validated and staged. From here to
    // publication all required storage is already reserved, so the Step commits exactly once.
    if (!governor_->consume(step)) {
        txn.rollback();
        return std::unexpected(ExecError::InvalidAuthorization);
    }
    txn.commit();
    for (auto& entry : outbound) {
        sent.push_back(std::move(entry));
    }
    committed_ += step.value().effects.size();
    next_transaction_ += static_cast<std::uint64_t>(changed_local);
    return receipt;
}

}  // namespace aios::sim
