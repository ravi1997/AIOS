#include "aios/sim/executor.hpp"

namespace aios::sim {

std::expected<void, ExecError> Executor::run(const core::Authorized<core::StepSpec>& step) {
    if (!governor_->revalidate(step)) {
        return std::unexpected(ExecError::Revoked);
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
    for (auto& e : outbound) {
        outbox_->sent.push_back(std::move(e));
    }
    committed_ += step.value().effects.size();
    return {};
}

}  // namespace aios::sim
