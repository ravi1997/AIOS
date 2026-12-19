#include "aios/sim/executor.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace aios::sim {

std::expected<void, ExecError> Executor::run(const core::Authorized<core::StepSpec>& step) {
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
        if (!txn.apply(effect)) {
            txn.rollback();
            return std::unexpected(ExecError::EffectFailed);
        }
    }
    // Stage the holds above and reserve geometrically before committing. No allocations or
    // new holds are needed during publication, even when the Step emits several effects.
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
    txn.commit();
    for (auto& entry : outbound) {
        sent.push_back(std::move(entry));
    }
    committed_ += step.value().effects.size();
    return {};
}

}  // namespace aios::sim
