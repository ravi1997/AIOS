#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

#include <doctest/doctest.h>

#include "aios/core/effect.hpp"
#include "aios/core/plan.hpp"

using namespace aios::core;

TEST_CASE("a StepSpec names its Step inline, up to a fixed size") {
    static_assert(std::is_same_v<decltype(StepSpec::name), StepName>);
    static_assert(sizeof(StepName) <= StepName::kMaxSize + 8, "stored inline, no heap pointer");
    static_assert(std::is_trivially_copyable_v<StepName>);

    constexpr StepName send{"send"};
    static_assert(send.view() == "send");
    CHECK(send == "send");
    CHECK(send == StepName{"send"});
    CHECK(send != StepName{"sends"});
    CHECK(StepName{}.empty());
    CHECK("Step '" + send + "' ran" == std::string{"Step 'send' ran"});

    const std::string longest(StepName::kMaxSize, 'x');
    const auto fits = StepName::parse(longest);
    REQUIRE(fits.has_value());
    CHECK(fits->size() == StepName::kMaxSize);
}

TEST_CASE("a Step name that does not fit is refused, never truncated") {
    // The name is part of the Plan digest: truncating would let two different Plans hash alike.
    const std::string too_long(StepName::kMaxSize + 1, 'x');
    const auto parsed = StepName::parse(too_long);
    REQUIRE_FALSE(parsed.has_value());
    CHECK(parsed.error() == StepNameError::TooLong);
    CHECK(StepName::parse("").error() == StepNameError::Empty);
    CHECK_THROWS_AS(StepName{std::string_view{too_long}}, std::length_error);
}

TEST_CASE("the Plan digest still covers the Step name") {
    const auto plan = [](const char* name) { return Plan{GoalId{1}, {StepSpec{StepId{1}, name, {}, Budget{}}}, {}}; };
    CHECK(plan_digest(plan("a")) == plan_digest(plan("a")));
    CHECK(plan_digest(plan("a")) != plan_digest(plan("b")));
}

TEST_CASE("the Plan digest distinguishes optional version guards") {
    const Effect write{Operation::Write,          ObjectId{7}, ContentRef::of("after"),
                       Reversibility::Reversible, kTrusted,    "object.write"};
    const auto make = [](const Effect& effect) {
        return Plan{GoalId{1}, {StepSpec{StepId{1}, "write", {effect}, Budget{}}}, {}};
    };
    const auto unguarded = plan_digest(make(write));

    auto missing = write;
    missing.expected_version = VersionPrecondition::missing();
    auto matching = write;
    matching.expected_version = VersionPrecondition::matching(Sha256::hash("before"));
    auto malformed = write;
    malformed.expected_version.version = Sha256::hash("orphan digest");

    CHECK(plan_digest(make(write)) == unguarded);
    CHECK(plan_digest(make(missing)) != unguarded);
    CHECK(plan_digest(make(matching)) != unguarded);
    CHECK(plan_digest(make(matching)) != plan_digest(make(missing)));
    CHECK(plan_digest(make(malformed)) != unguarded);

    auto same_digest_without_requirement = matching;
    same_digest_without_requirement.expected_version.required = false;
    CHECK(plan_digest(make(same_digest_without_requirement)) != plan_digest(make(matching)));
}

TEST_CASE("Plan version guards bind their effect position across Steps") {
    const Effect write{Operation::Write,          ObjectId{7}, ContentRef::of("after"),
                       Reversibility::Reversible, kTrusted,    "object.write"};
    const Plan plan{
        GoalId{1},
        {StepSpec{StepId{1}, "first", {write, write}, Budget{}}, StepSpec{StepId{2}, "second", {write}, Budget{}}},
        {{0, 1}}};
    auto guarded = plan;
    guarded.steps[0].effects[1].expected_version = VersionPrecondition::missing();
    auto earlier = plan;
    earlier.steps[0].effects[0].expected_version = VersionPrecondition::missing();
    auto later = plan;
    later.steps[1].effects[0].expected_version = VersionPrecondition::missing();
    REQUIRE(well_formed(guarded));
    CHECK(plan_digest(guarded) != plan_digest(plan));
    CHECK(plan_digest(guarded) != plan_digest(earlier));
    CHECK(plan_digest(guarded) != plan_digest(later));
    CHECK(plan_digest(guarded) == plan_digest(guarded));
}

TEST_CASE("unguarded Plans keep the existing identity encoding") {
    const StepSpec step{StepId{7},
                        "send",
                        {Effect{Operation::Send, ObjectId{9}, ContentRef::of("abc"), Reversibility::Irreversible,
                                kUntrusted, "mail.send"}},
                        Budget{1, 2, 3}};
    const Plan plan{GoalId{5}, {step}, {}};
    CHECK(to_hex(plan_digest(plan)) == "6e2344d0aa840dce499f91878785cec3438a1303d02e27de38afa8536b05bf03");
}
