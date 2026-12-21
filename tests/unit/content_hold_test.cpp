// M1.5c2b3b1: proposers hold the content they propose only while they need it. A ContentHold
// gives up its one hold when it goes away; the executor's object store keeps its own copy of what
// it commits, and the Outbox keeps a hold on what it sent, so dropping the proposer's hold after a
// Step ran (or was refused) never loses committed or sent content, and leaks nothing.

#include <cstddef>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

#include <doctest/doctest.h>

#include "aios/core/content.hpp"
#include "aios/sim/executor.hpp"

using namespace aios;

// One hold per ContentHold: a copy would release it twice.
static_assert(!std::is_copy_constructible_v<core::ContentHold>);
static_assert(!std::is_copy_assignable_v<core::ContentHold>);
static_assert(std::is_nothrow_move_constructible_v<core::ContentHold>);
static_assert(std::is_nothrow_move_assignable_v<core::ContentHold>);

TEST_CASE("retain takes one more hold on stored content and refuses content that is not stored") {
    core::ContentStore store;
    const auto ref = store.put("x");
    REQUIRE(store.retain(ref).has_value());
    CHECK(store.holds(ref) == 2);
    CHECK(store.retain(core::ContentRef::of("absent")).error() == core::ContentError::NotFound);
    CHECK_FALSE(store.contains(core::ContentRef::of("absent")));  // retain never creates content
}

TEST_CASE("a ContentHold releases its one hold when it goes away") {
    core::ContentStore store;
    core::ContentRef ref;
    {
        const auto hold = store.hold("draft");
        ref = hold.ref();
        CHECK(ref == core::ContentRef::of("draft"));
        CHECK(store.holds(ref) == 1);
        CHECK(*store.get(ref) == "draft");
    }
    CHECK_FALSE(store.contains(ref));
    CHECK(store.bytes() == 0);
}

TEST_CASE("a ContentHold may safely release after its ContentStore is destroyed") {
    std::optional<core::ContentHold> late;
    {
        core::ContentStore store;
        late.emplace(store.hold("retained past store scope"));
        CHECK(late->held());
    }
    REQUIRE(late.has_value());
    CHECK(late->held());
    late.reset();  // ASan regression: release uses shared backing state, never a dangling store.
}

TEST_CASE("a moved-from ContentHold releases nothing, and move assignment releases the old hold") {
    core::ContentStore store;
    auto a = store.hold("one");
    const auto one = a.ref();
    auto b = std::move(a);
    CHECK(store.holds(one) == 1);
    b = store.hold("two");
    CHECK_FALSE(store.contains(one));
    CHECK(store.holds(core::ContentRef::of("two")) == 1);
}

TEST_CASE("release gives up the hold early, once") {
    core::ContentStore store;
    const auto keep = store.put("shared");
    auto hold = store.hold("shared");
    hold.release();
    CHECK(store.holds(keep) == 1);
    hold.release();  // already released: does nothing, never a second release
    CHECK(store.holds(keep) == 1);
}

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
        held.add(*table.mint_root(kUser, kMail, core::Rights::Send));
    }

    std::optional<core::Authorized<core::StepSpec>> authorize(core::EffectSet effects) {
        const core::Proposal<core::StepSpec> p{core::StepSpec{core::StepId{1}, "w", effects, core::Budget{}},
                                               {},
                                               {},
                                               core::kTrusted,
                                               {},
                                               core::JudgeId{1}};
        auto a = gov.authorize(p, held, core::Budget{1'000'000, 0, 0});
        if (!a) {
            return std::nullopt;
        }
        return std::move(*a);
    }
};

core::Effect write(core::ContentRef ref) {
    return core::Effect{core::Operation::Write,          kDoc,           ref,
                        core::Reversibility::Reversible, core::kTrusted, "object.write"};
}

core::Effect send(core::ContentRef ref) {
    return core::Effect{core::Operation::Send,           kMail,          ref,
                        core::Reversibility::Reversible, core::kTrusted, "mail.send"};
}

core::Policy mail_allowed(std::string_view body) {
    core::Policy policy;
    policy.standing_grants.push_back(core::StandingGrant{"mail.send", {core::ContentRef::of(body)}});
    return policy;
}

}  // namespace

TEST_CASE("a committed write keeps its content after the proposer's hold goes") {
    World w;
    {
        const auto hold = w.store.content().hold("after");
        auto auth = w.authorize({write(hold.ref())});
        REQUIRE(auth.has_value());
        REQUIRE(w.executor.run(*auth).has_value());
    }
    CHECK(w.store.get(kDoc) == "after");   // the object store keeps its own copy
    CHECK(w.store.content().size() == 0);  // and the proposal's content is not leaked
}

TEST_CASE("sent content stays readable from the Outbox after the proposer's hold goes") {
    World w{mail_allowed("hello")};
    {
        const auto hold = w.store.content().hold("hello");
        auto auth = w.authorize({send(hold.ref())});
        REQUIRE(auth.has_value());
        REQUIRE(w.executor.run(*auth).has_value());
        CHECK(w.store.content().holds(hold.ref()) == 2);  // the proposer's and the Outbox's
    }
    REQUIRE(w.outbox.sent().size() == 1);
    CHECK(*w.store.content().get(w.outbox.sent().front().effect.payload) == "hello");
    CHECK(w.store.content().holds(w.outbox.sent().front().effect.payload) == 1);
}

TEST_CASE("a Step that does not commit takes no hold, so the proposer's release drops its content") {
    World w{mail_allowed("hello")};
    const core::ContentRef missing = core::ContentRef::of("never stored");
    core::ContentRef body;
    {
        const auto hold = w.store.content().hold("hello");
        body = hold.ref();
        // The local write's content is missing, so nothing commits and nothing is sent.
        auto auth = w.authorize({write(missing), send(body)});
        REQUIRE(auth.has_value());
        CHECK(w.executor.run(*auth).error() == sim::ExecError::MissingContent);
        CHECK(w.store.content().holds(body) == 1);
    }
    CHECK(w.outbox.sent().empty());
    CHECK_FALSE(w.store.content().contains(body));
}

TEST_CASE("a refused proposal leaks no content once its hold goes") {
    World w;  // no standing grant for mail: the Governor refuses the send
    {
        const auto hold = w.store.content().hold("secret");
        CHECK_FALSE(w.authorize({send(hold.ref())}).has_value());
    }
    CHECK(w.store.content().size() == 0);
}

TEST_CASE("clearing the Outbox releases all its holds, including duplicate content") {
    World w{mail_allowed("hello")};
    const auto ref = core::ContentRef::of("hello");
    {
        const auto hold = w.store.content().hold("hello");
        auto auth = w.authorize({send(ref), send(ref)});
        REQUIRE(auth.has_value());
        REQUIRE(w.executor.run(*auth).has_value());
        CHECK(w.store.content().holds(ref) == 3);
    }
    CHECK(w.store.content().holds(ref) == 2);
    w.outbox.clear();
    CHECK(w.outbox.sent().empty());
    CHECK_FALSE(w.store.content().contains(ref));
}

TEST_CASE("destroying the Outbox releases its holds while the ObjectStore survives") {
    World w{mail_allowed("hello")};
    const auto ref = core::ContentRef::of("hello");
    const auto hold = w.store.content().hold("hello");
    {
        sim::Outbox outbox;
        sim::Executor executor{w.store, outbox, w.gov};
        auto auth = w.authorize({send(ref)});
        REQUIRE(auth.has_value());
        REQUIRE(executor.run(*auth).has_value());
        CHECK(w.store.content().holds(ref) == 2);
    }
    CHECK(w.store.content().holds(ref) == 1);
}

TEST_CASE("repeated outbound commits grow capacity geometrically") {
    World w{mail_allowed("hello")};
    const auto hold = w.store.content().hold("hello");
    std::size_t growths = 0;
    for (std::size_t i = 0; i < 64; ++i) {
        const auto before = w.outbox.sent().capacity();
        auto auth = w.authorize({send(hold.ref())});
        REQUIRE(auth.has_value());
        REQUIRE(w.executor.run(*auth).has_value());
        if (w.outbox.sent().capacity() != before) {
            ++growths;
        }
    }
    CHECK(w.outbox.sent().size() == 64);
    CHECK(w.store.content().holds(hold.ref()) == 65);
    CHECK(growths <= 8);
}

TEST_CASE("an outbound hold staged before a failed local effect is released") {
    World w{mail_allowed("hello")};
    const auto hold = w.store.content().hold("hello");
    auto missing_write = write(hold.ref());
    missing_write.target = core::ObjectId{99};
    w.held.add(*w.table.mint_root(kUser, missing_write.target, core::Rights::Write));
    auto auth = w.authorize({send(hold.ref()), missing_write});
    REQUIRE(auth.has_value());
    CHECK(w.executor.run(*auth).error() == sim::ExecError::EffectFailed);
    CHECK(w.outbox.sent().empty());
    CHECK(w.store.content().holds(hold.ref()) == 1);
}
