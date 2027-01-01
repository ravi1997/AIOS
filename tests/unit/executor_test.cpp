// The executor rechecks authority at commit time: revoking a capability after the Governor
// authorised a Step stops the Step from committing.

#include "aios/sim/executor.hpp"

#include <doctest/doctest.h>

using namespace aios;

namespace {

constexpr core::Budget kPlenty{1'000'000, 0, 0};

core::Proposal<core::StepSpec> proposal(core::StepId id, core::EffectSet effects) {
    return core::Proposal<core::StepSpec>{
        core::StepSpec{id, "execute", std::move(effects), core::Budget{}}, {}, {}, core::kTrusted, {}, core::JudgeId{1},
    };
}

core::Effect write(core::ObjectId target, core::ContentRef content) {
    return core::Effect{core::Operation::Write,          target,         content,
                        core::Reversibility::Reversible, core::kTrusted, "object.write"};
}

class FailingSink final : public core::AuditSink {
public:
    [[nodiscard]] bool write(std::span<const core::AuditRecord> /*records*/) noexcept override { return false; }
};

void check_state_changing_replay(core::Operation op, core::Rights right, const char* contract) {
    constexpr core::PrincipalId kUser{1};
    constexpr core::ObjectId kDoc{5};
    sim::ObjectStore store;
    if (op == core::Operation::Delete) {
        store.put(kDoc, "before");
    }
    const auto content = op == core::Operation::Create ? store.content().put("created") : core::ContentRef{};
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, gov};
    core::CapSet held;
    held.add(*table.mint_root(kUser, kDoc, right));
    const core::Effect effect{op, kDoc, content, core::Reversibility::Reversible, core::kTrusted, contract};
    auto authorized = gov.authorize(proposal(core::StepId{1}, {effect}), held, kPlenty);
    REQUIRE(authorized.has_value());
    REQUIRE(executor.run(*authorized).has_value());
    const auto records_after_commit = log.entries().size();

    auto replayed = executor.run(*authorized);

    REQUIRE_FALSE(replayed.has_value());
    CHECK(replayed.error() == sim::ExecError::InvalidAuthorization);
    CHECK(store.get(kDoc).has_value() == (op == core::Operation::Create));
    REQUIRE(log.entries().size() > records_after_commit);
    CHECK(log.entries().back().reason == core::DenialReason::InvalidAuthorization);
}

}  // namespace

TEST_CASE("an authorised Step does not commit once its capability is revoked") {
    constexpr core::PrincipalId kUser{1};
    constexpr core::ObjectId kDoc{5};
    sim::ObjectStore store;
    store.put(kDoc, "before");
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, gov};

    const auto root = *table.mint_root(kUser, kDoc, core::Rights::Write | core::Rights::Delegate);
    const auto child = *table.derive(root, core::Rights::Write);
    core::CapSet held;
    held.add(child);

    const core::Effect write{core::Operation::Write,          kDoc,           core::ContentRef::of("after"),
                             core::Reversibility::Reversible, core::kTrusted, "object.write"};
    const core::Proposal<core::StepSpec> p{
        core::StepSpec{core::StepId{1}, "w", {write}, core::Budget{}}, {}, {}, core::kTrusted, {}, core::JudgeId{1}};
    auto authorized = gov.authorize(p, held, core::Budget{1'000'000, 0, 0});
    REQUIRE(authorized.has_value());
    const auto records_before = log.entries().size();

    table.revoke(root.id);
    auto ran = executor.run(*authorized);
    REQUIRE_FALSE(ran.has_value());
    CHECK(ran.error() == sim::ExecError::Revoked);
    CHECK(store.get(kDoc) == "before");
    CHECK(executor.effects_committed() == 0);

    // The abort is a Governor decision, so it is audited.
    REQUIRE(log.entries().size() > records_before);
    CHECK(log.entries().back().verdict == core::Verdict::Aborted);
    CHECK(log.entries().back().reason == core::DenialReason::MissingCapability);
}

TEST_CASE("M1.8: an abort after the revoked slots are reused is still audited under the original holder") {
    constexpr core::PrincipalId kUser{7};
    constexpr core::ObjectId kDoc{5};
    sim::ObjectStore store;
    store.put(kDoc, "before");
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, gov};

    const auto root = *table.mint_root(kUser, kDoc, core::Rights::Write | core::Rights::Delegate);
    const auto child = *table.derive(root, core::Rights::Write);
    core::CapSet held;  // no declared domain: the actor comes from the table
    held.add(child);
    const core::Effect write{core::Operation::Write,          kDoc,           core::ContentRef::of("after"),
                             core::Reversibility::Reversible, core::kTrusted, "object.write"};
    const core::Proposal<core::StepSpec> p{
        core::StepSpec{core::StepId{1}, "w", {write}, core::Budget{}}, {}, {}, core::kTrusted, {}, core::JudgeId{1}};
    auto authorized = gov.authorize(p, held, core::Budget{1'000'000, 0, 0});
    REQUIRE(authorized.has_value());
    CHECK(authorized->actor() == kUser);

    table.revoke(root.id);
    // Reuse both freed slots, so the saved capabilities no longer name anything in the table.
    REQUIRE(table.mint_root(core::PrincipalId{99}, kDoc, core::Rights::Write).has_value());
    REQUIRE(table.mint_root(core::PrincipalId{99}, kDoc, core::Rights::Write).has_value());
    CHECK_FALSE(table.holder_of(child).has_value());

    REQUIRE_FALSE(executor.run(*authorized).has_value());
    CHECK(store.get(kDoc) == "before");
    CHECK(log.entries().back().verdict == core::Verdict::Aborted);
    CHECK(log.entries().back().actor == kUser);
}

TEST_CASE("an executor refuses an authorisation minted by another Governor") {
    constexpr core::PrincipalId kUser{1};
    constexpr core::ObjectId kDoc{5};
    sim::ObjectStore store;
    store.put(kDoc, "before");
    const auto content = store.content().put("after");
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor issuer{core::Policy{}, contracts, table, log};
    core::Governor executor_governor{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, executor_governor};
    core::CapSet held;
    held.add(*table.mint_root(kUser, kDoc, core::Rights::Write));
    auto authorized = issuer.authorize(proposal(core::StepId{1}, {write(kDoc, content)}), held, kPlenty);
    REQUIRE(authorized.has_value());
    REQUIRE(store.content().release(content).has_value());

    auto ran = executor.run(*authorized);

    REQUIRE_FALSE(ran.has_value());
    CHECK(ran.error() == sim::ExecError::InvalidAuthorization);
    CHECK(store.get(kDoc) == "before");
    CHECK(executor.effects_committed() == 0);
    CHECK(log.entries().back().verdict == core::Verdict::Aborted);
    CHECK(log.entries().back().reason == core::DenialReason::InvalidAuthorization);
}

TEST_CASE("replay is refused before content validation or transactional staging") {
    constexpr core::PrincipalId kUser{1};
    constexpr core::ObjectId kDoc{5};
    sim::ObjectStore store;
    store.put(kDoc, "before");
    const auto content = store.content().put("after");
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, gov};
    core::CapSet held;
    held.add(*table.mint_root(kUser, kDoc, core::Rights::Write));
    auto authorized = gov.authorize(proposal(core::StepId{1}, {write(kDoc, content)}), held, kPlenty);
    REQUIRE(authorized.has_value());
    REQUIRE(executor.run(*authorized).has_value());
    REQUIRE(store.content().release(content).has_value());
    const auto records_after_commit = log.entries().size();

    auto replayed = executor.run(*authorized);

    REQUIRE_FALSE(replayed.has_value());
    CHECK(replayed.error() == sim::ExecError::InvalidAuthorization);
    CHECK(store.get(kDoc) == "after");
    REQUIRE(log.entries().size() > records_after_commit);
    CHECK(log.entries().back().reason == core::DenialReason::InvalidAuthorization);
}

TEST_CASE("create and delete replay are invalid authority rather than failed transactions") {
    check_state_changing_replay(core::Operation::Create, core::Rights::Create, "object.create");
    check_state_changing_replay(core::Operation::Delete, core::Rights::Delete, "object.delete");
}

TEST_CASE("fresh read authorisations stay distinct after audit exhaustion") {
    constexpr core::PrincipalId kUser{1};
    constexpr core::ObjectId kDoc{5};
    sim::ObjectStore store;
    sim::Outbox outbox;
    FailingSink sink;
    core::AuditLog log{sink};
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, gov};
    core::CapSet held;
    held.add(*table.mint_root(kUser, kDoc, core::Rights::Read | core::Rights::Write));
    const core::Effect read{core::Operation::Read, kDoc, {}, core::Reversibility::Pure, core::kTrusted, "object.read"};
    auto first = gov.authorize(proposal(core::StepId{1}, {read}), held, kPlenty);
    auto second = gov.authorize(proposal(core::StepId{2}, {read}), held, kPlenty);
    REQUIRE(first.has_value());
    REQUIRE(second.has_value());
    CHECK(first->audit() == core::AuditId{0});
    CHECK(second->audit() == core::AuditId{0});

    REQUIRE(executor.run(*first).has_value());
    REQUIRE(executor.run(*second).has_value());
    auto replayed = executor.run(*first);
    REQUIRE_FALSE(replayed.has_value());
    CHECK(replayed.error() == sim::ExecError::InvalidAuthorization);

    auto write_denied =
        gov.authorize(proposal(core::StepId{3}, {write(kDoc, core::ContentRef::of("x"))}), held, kPlenty);
    REQUIRE_FALSE(write_denied.has_value());
    CHECK(write_denied.error().reason == core::DenialReason::AuditUnavailable);
}

TEST_CASE("M3.2b1a: a committed local write yields one explicitly owned undo receipt") {
    constexpr core::PrincipalId kUser{1};
    constexpr core::ObjectId kDoc{5};
    sim::ObjectStore store;
    store.put(kDoc, "before");
    const auto old_version = *store.version(kDoc);
    const auto replacement = store.content().put("after");
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, gov};
    core::CapSet held;
    held.add(*table.mint_root(kUser, kDoc, core::Rights::Write));
    auto authorized = gov.authorize(proposal(core::StepId{8}, {write(kDoc, replacement)}), held, kPlenty);
    REQUIRE(authorized.has_value());

    auto ran = executor.run_with_receipt(*authorized);
    REQUIRE(ran.has_value());
    std::optional<sim::UndoReceipt> receipt{std::move(*ran)};

    REQUIRE(receipt.has_value());
    CHECK(receipt->transaction() == 1);
    CHECK(receipt->authorization() == authorized->audit());
    REQUIRE(receipt->entries().size() == 1);
    const auto& entry = receipt->entries().front();
    CHECK(entry.effect == authorized->value().effects.front());
    REQUIRE(entry.before.has_value());
    REQUIRE(entry.after.has_value());
    CHECK(entry.before->digest == old_version);
    CHECK(entry.after->digest == store.version(kDoc));
    CHECK(entry.inverse == core::ContractId{"object.write"});
    const auto retained = core::ContentRef{old_version, 6};
    CHECK(store.content().holds(retained) == 1);
    receipt.reset();
    CHECK(store.content().holds(retained) == 0);
}

TEST_CASE("M3.2b1a: a returned receipt safely outlives its originating ObjectStore") {
    std::optional<sim::UndoReceipt> late;
    {
        constexpr core::PrincipalId kUser{1};
        constexpr core::ObjectId kDoc{5};
        sim::ObjectStore store;
        store.put(kDoc, "before");
        const auto replacement = store.content().put("after");
        sim::Outbox outbox;
        core::AuditLog log;
        const auto contracts = core::ContractRegistry::builtin();
        core::CapTable table;
        core::Governor gov{core::Policy{}, contracts, table, log};
        sim::Executor executor{store, outbox, gov};
        core::CapSet held;
        held.add(*table.mint_root(kUser, kDoc, core::Rights::Write));
        auto authorized = gov.authorize(proposal(core::StepId{8}, {write(kDoc, replacement)}), held, kPlenty);
        REQUIRE(authorized.has_value());
        auto ran = executor.run_with_receipt(*authorized);
        REQUIRE(ran.has_value());
        late.emplace(std::move(*ran));
    }
    REQUIRE(late.has_value());
    REQUIRE(late->entries().size() == 1);
    late.reset();  // ASan regression: retained content has stable shared backing state.
}

TEST_CASE("M3.2b1a: receipt versions follow same-target effects in deterministic order") {
    constexpr core::ObjectId kDoc{5};
    sim::ObjectStore store;
    store.put(kDoc, "zero");
    const auto zero = *store.version(kDoc);
    const auto one = store.content().put("one");
    const auto two = store.content().put("two");
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, gov};
    core::CapSet held;
    held.add(*table.mint_root(core::PrincipalId{1}, kDoc, core::Rights::Write));
    auto authorized = gov.authorize(proposal(core::StepId{1}, {write(kDoc, one), write(kDoc, two)}), held, kPlenty);
    REQUIRE(authorized.has_value());

    auto receipt = executor.run_with_receipt(*authorized);

    REQUIRE(receipt.has_value());
    REQUIRE(receipt->entries().size() == 2);
    REQUIRE(receipt->entries()[0].before.has_value());
    REQUIRE(receipt->entries()[0].after.has_value());
    REQUIRE(receipt->entries()[1].before.has_value());
    REQUIRE(receipt->entries()[1].after.has_value());
    CHECK(receipt->entries()[0].before->digest == zero);
    CHECK(receipt->entries()[0].after == one);
    CHECK(receipt->entries()[1].before == one);
    CHECK(receipt->entries()[1].after == two);
    CHECK(store.get(kDoc) == "two");
}

TEST_CASE("a staging failure does not consume an authorisation") {
    constexpr core::PrincipalId kUser{1};
    constexpr core::ObjectId kMissing{9};
    sim::ObjectStore store;
    const auto content = store.content().put("after");
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, gov};
    core::CapSet held;
    held.add(*table.mint_root(kUser, kMissing, core::Rights::Write));
    auto authorized = gov.authorize(proposal(core::StepId{1}, {write(kMissing, content)}), held, kPlenty);
    REQUIRE(authorized.has_value());

    auto failed = executor.run(*authorized);
    REQUIRE_FALSE(failed.has_value());
    CHECK(failed.error() == sim::ExecError::EffectFailed);
    store.put(kMissing, "before");

    REQUIRE(executor.run(*authorized).has_value());
    CHECK(store.get(kMissing) == "after");
    CHECK(executor.effects_committed() == 1);
}

TEST_CASE("a mixed local and outbound Step publishes only once") {
    constexpr core::PrincipalId kUser{1};
    constexpr core::ObjectId kDoc{5};
    constexpr core::ObjectId kMail{6};
    sim::ObjectStore store;
    store.put(kDoc, "before");
    const auto local = store.content().put("after");
    const auto body = store.content().put("hello");
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Policy policy;
    policy.standing_grants.push_back(core::StandingGrant{"mail.send", {body}});
    core::Governor gov{std::move(policy), contracts, table, log};
    sim::Executor executor{store, outbox, gov};
    core::CapSet held;
    held.add(*table.mint_root(kUser, kDoc, core::Rights::Write));
    held.add(*table.mint_root(kUser, kMail, core::Rights::Send));
    const core::Effect send{core::Operation::Send, kMail,      body, core::Reversibility::Irreversible,
                            core::kTrusted,        "mail.send"};
    auto authorized = gov.authorize(proposal(core::StepId{1}, {write(kDoc, local), send}), held, kPlenty);
    REQUIRE(authorized.has_value());

    auto receipt = executor.run_with_receipt(*authorized);
    REQUIRE(receipt.has_value());
    REQUIRE(receipt->entries().size() == 1);
    CHECK(receipt->entries().front().effect.op == core::Operation::Write);
    auto repeated = executor.run(*authorized);

    REQUIRE_FALSE(repeated.has_value());
    CHECK(repeated.error() == sim::ExecError::InvalidAuthorization);
    CHECK(store.get(kDoc) == "after");
    REQUIRE(outbox.sent().size() == 1);
    CHECK(outbox.sent().front().effect.payload == body);
    CHECK(executor.effects_committed() == 2);
}

TEST_CASE("consumed authorisation membership preserves every token across a large history") {
    constexpr core::PrincipalId kUser{1};
    constexpr core::ObjectId kDoc{5};
    sim::ObjectStore store;
    sim::Outbox outbox;
    core::AuditLog log;
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov{core::Policy{}, contracts, table, log};
    sim::Executor executor{store, outbox, gov};
    core::CapSet held;
    held.add(*table.mint_root(kUser, kDoc, core::Rights::Read));
    const core::Effect read{core::Operation::Read, kDoc, {}, core::Reversibility::Pure, core::kTrusted, "object.read"};
    std::vector<core::Authorized<core::StepSpec>> tokens;
    for (std::uint64_t id = 1; id <= 256; ++id) {
        auto token = gov.authorize(proposal(core::StepId{id}, {read}), held, kPlenty);
        REQUIRE(token.has_value());
        tokens.push_back(*token);
        REQUIRE(executor.run(tokens.back()).has_value());
    }
    for (auto it = tokens.rbegin(); it != tokens.rend(); ++it) {
        auto replayed = executor.run(*it);
        REQUIRE_FALSE(replayed.has_value());
        CHECK(replayed.error() == sim::ExecError::InvalidAuthorization);
    }
    CHECK(executor.effects_committed() == tokens.size());
}
