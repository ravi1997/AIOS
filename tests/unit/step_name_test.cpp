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
    const Effect write{Operation::Write,
                       ObjectId{7},
                       ContentRef::of("after"),
                       Reversibility::Reversible,
                       kTrusted,
                       "object.write"};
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
}
