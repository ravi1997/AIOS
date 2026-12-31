// M1.5c2b2: an Effect carries a fixed-size ContentRef instead of its content. The executor
// fetches the bytes from the ContentStore and refuses a reference nothing was stored under; the
// audit log records the same argument digest as before.

#include <type_traits>
#include <utility>

#include <doctest/doctest.h>

#include "aios/core/content.hpp"
#include "aios/sim/executor.hpp"

using namespace aios;

static_assert(std::is_same_v<decltype(core::Effect::payload), core::ContentRef>);
static_assert(std::is_trivially_copyable_v<core::ContentRef>);
// Fixed-size all the way down: copying an Effect never touches the heap.
static_assert(std::is_trivially_copyable_v<core::Effect>);
// A string literal must never brace-elide into a reference's digest bytes.
static_assert(!std::is_aggregate_v<core::ContentRef>);
static_assert(!std::is_constructible_v<core::ContentRef, const char*>);

namespace {

constexpr core::PrincipalId kUser{1};
constexpr core::ObjectId kDoc{5};
constexpr core::ObjectId kMail{6};

struct World {
    sim::ObjectStore store;
    sim::Outbox outbox;
    core::AuditLog log;
    core::ContractRegistry contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor gov;
    sim::Executor executor{store, outbox, gov};
    core::CapSet held;

    explicit World(core::Policy policy = {}) : gov{std::move(policy), contracts, table, log} {
        store.put(kDoc, "before");
        held.add(*table.mint_root(kUser, kDoc, core::Rights::Write));
    }

    core::Authorized<core::StepSpec> authorize(core::Effect e) {
        const core::Proposal<core::StepSpec> p{
            core::StepSpec{core::StepId{1}, "w", {e}, core::Budget{}}, {}, {}, core::kTrusted, {}, core::JudgeId{1}};
        auto a = gov.authorize(p, held, core::Budget{1'000'000, 0, 0});
        REQUIRE(a.has_value());
        return std::move(*a);
    }
};

core::Effect write(core::ContentRef ref) {
    return core::Effect{core::Operation::Write,          kDoc,           ref,
                        core::Reversibility::Reversible, core::kTrusted, "object.write"};
}

}  // namespace

TEST_CASE("the executor writes the content a reference names") {
    World w;
    const auto ref = w.store.content().put("after");
    REQUIRE(w.executor.run(w.authorize(write(ref))).has_value());
    CHECK(w.store.get(kDoc) == "after");
}

TEST_CASE("the executor refuses a reference to content nobody stored, and changes nothing") {
    World w;
    const auto digest_before = w.store.digest();
    auto authorized = w.authorize(write(core::ContentRef::of("never stored")));
    auto ran = w.executor.run(authorized);
    REQUIRE_FALSE(ran.has_value());
    CHECK(ran.error() == sim::ExecError::MissingContent);
    CHECK(w.store.get(kDoc) == "before");
    CHECK(w.store.digest() == digest_before);
    CHECK(w.executor.effects_committed() == 0);

    // Validation failures do not spend the authorisation: after its referenced content arrives,
    // the exact same authorised Step may be retried and committed once.
    CHECK(w.store.content().put("never stored") == core::ContentRef::of("never stored"));
    REQUIRE(w.executor.run(authorized).has_value());
    CHECK(w.store.get(kDoc) == "never stored");
    CHECK(w.executor.effects_committed() == 1);
}

TEST_CASE("an outbound effect with missing content is refused before anything commits") {
    core::Policy policy;
    policy.standing_grants.push_back(core::StandingGrant{"mail.send", {core::ContentRef::of("hi")}});
    World w{policy};
    w.held.add(*w.table.mint_root(kUser, kMail, core::Rights::Send));
    const auto local = w.store.content().put("after");
    const core::Effect send{core::Operation::Send,           kMail,          core::ContentRef::of("hi"),
                            core::Reversibility::Reversible, core::kTrusted, "mail.send"};
    const core::Proposal<core::StepSpec> p{core::StepSpec{core::StepId{1}, "w", {write(local), send}, core::Budget{}},
                                           {},
                                           {},
                                           core::kTrusted,
                                           {},
                                           core::JudgeId{1}};
    auto a = w.gov.authorize(p, w.held, core::Budget{1'000'000, 0, 0});
    REQUIRE(a.has_value());
    auto ran = w.executor.run(*a);
    REQUIRE_FALSE(ran.has_value());
    CHECK(ran.error() == sim::ExecError::MissingContent);
    CHECK(w.outbox.sent().empty());
    CHECK(w.store.get(kDoc) == "before");
}

TEST_CASE("the audit log records the content's digest, as before references") {
    World w;
    const auto ref = w.store.content().put("after");
    (void)w.authorize(write(ref));
    CHECK(w.log.entries().back().args == core::Sha256::hash("after"));
}
