#include "aios/core/plan.hpp"

#include <utility>

#include <doctest/doctest.h>

#include "aios/core/ed25519.hpp"

using namespace aios::core;

namespace {

constexpr PrincipalId kUser{42};

StepSpec sample() {
    return StepSpec{StepId{7},
                    "send",
                    {Effect{Operation::Send, ObjectId{9}, ContentRef::of("abc"), Reversibility::Irreversible,
                            kUntrusted, "mail.send"}},
                    Budget{1, 2, 3}};
}

}  // namespace

TEST_CASE("approval digests use a fixed encoding and preserve the existing Plan digest") {
    const StepSpec s = sample();
    const Plan p{GoalId{5}, {s}, {}};
    CHECK(to_hex(plan_digest(p)) == "6e2344d0aa840dce499f91878785cec3438a1303d02e27de38afa8536b05bf03");
    CHECK(to_hex(approval_digest(kUser, s)) == "91b1372b2573c4d9f087a4133e3ca85e5470443cd7e796e86c558092803b7d0e");
    CHECK(to_hex(approval_digest(kUser, p)) == "a71c6b387a78832a14b99b0aa010096f1776d70da7029f92809bb8f31f8a1934");
    CHECK(approval_digest(kUser, p) != plan_digest(p));
    CHECK(approval_digest(kUser, p) != approval_digest(kUser, s));
    CHECK(approval_digest(kUser, s) != approval_digest(PrincipalId{43}, s));
    CHECK(approval_digest(kUser, p) != approval_digest(PrincipalId{43}, p));
}

TEST_CASE("Step approval digest binds each field and effect order") {
    const StepSpec s = sample();
    const Digest digest = approval_digest(kUser, s);
    auto differs = [&](auto mutate) {
        StepSpec changed = s;
        mutate(changed);
        CHECK(approval_digest(kUser, changed) != digest);
    };
    differs([](StepSpec& x) { ++x.id.v; });
    differs([](StepSpec& x) { x.name = "export"; });
    differs([](StepSpec& x) { ++x.budget.cpu_ns; });
    differs([](StepSpec& x) { ++x.budget.memory_bytes; });
    differs([](StepSpec& x) { ++x.budget.tokens; });
    differs([](StepSpec& x) { x.effects.front().op = Operation::Export; });
    differs([](StepSpec& x) { ++x.effects.front().target.v; });
    differs([](StepSpec& x) { ++x.effects.front().payload.size; });
    differs([](StepSpec& x) { x.effects.front().payload.digest[0] ^= 1U; });
    differs([](StepSpec& x) { x.effects.front().reversibility = Reversibility::Pure; });
    differs([](StepSpec& x) { x.effects.front().argument_label = kTrusted; });
    differs([](StepSpec& x) { x.effects.front().contract = "data.export"; });
    differs([](StepSpec& x) { x.effects.pop_back(); });
    differs([](StepSpec& x) { x.effects.push_back(x.effects.front()); });

    StepSpec two = s;
    Effect other = s.effects.front();
    other.target = ObjectId{10};
    two.effects.push_back(other);
    const Digest ordered = approval_digest(kUser, two);
    std::swap(two.effects[0], two.effects[1]);
    CHECK(approval_digest(kUser, two) != ordered);
}

TEST_CASE("Plan approval binds the goal, whole Steps and dependency edges") {
    const StepSpec s = sample();
    StepSpec second = s;
    second.id = StepId{8};
    const Plan p{GoalId{5}, {s, second}, {{0, 1}}};
    const Digest digest = approval_digest(kUser, p);
    Plan changed = p;
    changed.goal = GoalId{6};
    CHECK(approval_digest(kUser, changed) != digest);
    changed = p;
    changed.steps[0].budget.tokens++;
    CHECK(approval_digest(kUser, changed) != digest);
    changed = p;
    changed.edges[0] = PlanEdge{1, 0};
    CHECK(approval_digest(kUser, changed) != digest);
    changed = p;
    changed.edges.clear();
    CHECK(approval_digest(kUser, changed) != digest);
    changed = p;
    std::swap(changed.steps[0], changed.steps[1]);
    CHECK(approval_digest(kUser, changed) != digest);
}

TEST_CASE("one approval signature cannot be transferred to a different Step, Plan or user") {
    const StepSpec s = sample();
    const Plan p{GoalId{5}, {s}, {}};
    const ed25519::Seed seed{};  // Test-only key.
    const auto key = ed25519::public_key(seed);
    const auto signature = ed25519::sign(seed, approval_digest(kUser, s));
    CHECK(ed25519::verify(key, approval_digest(kUser, s), signature));
    CHECK_FALSE(ed25519::verify(key, approval_digest(PrincipalId{43}, s), signature));
    CHECK_FALSE(ed25519::verify(key, approval_digest(kUser, p), signature));
    StepSpec other = s;
    other.effects.front().target = ObjectId{10};
    CHECK_FALSE(ed25519::verify(key, approval_digest(kUser, other), signature));
}
