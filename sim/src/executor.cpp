#include "aios/sim/executor.hpp"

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
    std::vector<core::Effect> outbound;
    for (const auto& effect : step.value().effects) {
        if (effect.op == core::Operation::Send || effect.op == core::Operation::Export) {
            outbound.push_back(effect);
            continue;
        }
        if (!txn.apply(effect)) {
            txn.rollback();
            return std::unexpected(ExecError::EffectFailed);
        }
    }
    txn.commit();
    for (const auto& e : outbound) {
        outbox_->sent.push_back(e);
    }
    committed_ += step.value().effects.size();
    return {};
}

}  // namespace aios::sim
