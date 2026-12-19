#include "aios/sim/executor.hpp"

namespace aios::sim {

std::expected<void, ExecError> Executor::run(const core::Authorized<core::StepSpec>& step) {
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
    // Reserve first, so nothing after the commit can throw and lose a sent effect's hold.
    outbox_->sent.reserve(outbox_->sent.size() + outbound.size());
    // Spend the authorisation only after every effect has validated and staged. From here to
    // publication all required storage is already reserved, so the Step commits exactly once.
    if (!governor_->consume(step)) {
        txn.rollback();
        return std::unexpected(ExecError::InvalidAuthorization);
    }
    txn.commit();
    for (const auto& e : outbound) {
        // The Outbox keeps what it sent readable after the proposer lets its content go
        // (M1.5c2b3b1). The check above found every reference, so retain cannot fail.
        const auto retained = store_->content().retain(e.payload);
        (void)retained;
        outbox_->sent.push_back(e);
    }
    committed_ += step.value().effects.size();
    return {};
}

}  // namespace aios::sim