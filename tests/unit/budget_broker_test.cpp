// M8.2a: the budget broker hands out a fixed pool by Goal priority, deterministically.

#include "aios/sim/budget_broker.hpp"

#include <doctest/doctest.h>

using namespace aios;
using core::Budget;
using core::GoalId;
using sim::BudgetBroker;
using sim::Priority;

TEST_CASE("M8.2a: higher priority is served first, then submission order") {
    BudgetBroker broker{Budget{100, 0, 10}};
    REQUIRE(broker.submit({GoalId{1}, Priority::Background, Budget{40, 0, 0}}).has_value());
    REQUIRE(broker.submit({GoalId{2}, Priority::Interactive, Budget{50, 0, 5}}).has_value());
    REQUIRE(broker.submit({GoalId{3}, Priority::Normal, Budget{30, 0, 5}}).has_value());
    REQUIRE(broker.submit({GoalId{4}, Priority::Normal, Budget{30, 0, 0}}).has_value());

    const auto grants = broker.allocate();
    REQUIRE(grants.size() == 2);
    CHECK(grants[0].goal == GoalId{2});
    CHECK(grants[1].goal == GoalId{3});
    CHECK(broker.available() == Budget{20, 0, 0});
    CHECK(broker.pending() == 2);  // goal 4 and goal 1 still wait
    CHECK(broker.granted(GoalId{2}) == Budget{50, 0, 5});
    CHECK_FALSE(broker.granted(GoalId{1}).has_value());
}

TEST_CASE("M8.2a: a smaller request behind one that does not fit is still served") {
    BudgetBroker broker{Budget{10, 0, 0}};
    REQUIRE(broker.submit({GoalId{1}, Priority::Normal, Budget{8, 0, 0}}).has_value());
    REQUIRE(broker.allocate().size() == 1);
    REQUIRE(broker.submit({GoalId{2}, Priority::Interactive, Budget{5, 0, 0}}).has_value());
    REQUIRE(broker.submit({GoalId{3}, Priority::Background, Budget{2, 0, 0}}).has_value());
    const auto grants = broker.allocate();
    REQUIRE(grants.size() == 1);
    CHECK(grants[0].goal == GoalId{3});
    CHECK(broker.pending() == 1);
}

TEST_CASE("M8.2a: released budget returns to the pool and serves waiting Goals") {
    BudgetBroker broker{Budget{10, 0, 0}};
    REQUIRE(broker.submit({GoalId{1}, Priority::Normal, Budget{10, 0, 0}}).has_value());
    REQUIRE(broker.submit({GoalId{2}, Priority::Normal, Budget{6, 0, 0}}).has_value());
    CHECK(broker.allocate().size() == 1);
    CHECK(broker.allocate().empty());  // nothing left

    CHECK(broker.release(GoalId{1}, Budget{4, 0, 0}) == Budget{4, 0, 0});
    CHECK(broker.granted(GoalId{1}) == Budget{6, 0, 0});
    CHECK(broker.allocate().empty());  // 4 is not enough for 6
    // Returning more than is held returns only what is held, and ends the grant.
    CHECK(broker.release(GoalId{1}, Budget{100, 0, 0}) == Budget{6, 0, 0});
    CHECK_FALSE(broker.granted(GoalId{1}).has_value());
    const auto grants = broker.allocate();
    REQUIRE(grants.size() == 1);
    CHECK(grants[0].goal == GoalId{2});
    CHECK(broker.available() == Budget{4, 0, 0});
    CHECK(broker.release(GoalId{9}, Budget{1, 0, 0}) == Budget{});  // nothing held, nothing returned
    CHECK(broker.available() == Budget{4, 0, 0});
}

TEST_CASE("M8.2a: malformed and duplicate requests are refused") {
    BudgetBroker broker{Budget{10, 10, 10}};
    CHECK(broker.submit({GoalId{1}, Priority::Normal, Budget{}}).error() == sim::BrokerError::EmptyRequest);
    CHECK(broker.submit({GoalId{}, Priority::Normal, Budget{1, 0, 0}}).error() == sim::BrokerError::NoGoal);
    REQUIRE(broker.submit({GoalId{1}, Priority::Normal, Budget{1, 0, 0}}).has_value());
    CHECK(broker.submit({GoalId{1}, Priority::Interactive, Budget{1, 0, 0}}).error() ==
          sim::BrokerError::Duplicate);  // waiting
    CHECK(broker.allocate().size() == 1);
    CHECK(broker.submit({GoalId{1}, Priority::Normal, Budget{1, 0, 0}}).error() ==
          sim::BrokerError::Duplicate);  // already holds a grant
    CHECK(broker.submit({GoalId{2}, Priority::Normal, Budget{11, 0, 0}}).error() ==
          sim::BrokerError::ExceedsPool);  // could never be served
}

TEST_CASE("M8.2a: the same requests always yield the same grants") {
    auto run = [] {
        BudgetBroker broker{Budget{50, 50, 50}};
        for (std::uint64_t g = 1; g <= 8; ++g) {
            const auto p = static_cast<Priority>(g % 3);
            (void)broker.submit({GoalId{g}, p, Budget{g * 3, g, g}});
        }
        return broker.allocate();
    };
    const auto a = run();
    const auto b = run();
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i].goal == b[i].goal);
        CHECK(a[i].budget == b[i].budget);
    }
}

TEST_CASE("M8.2b1: waiting Goals age ahead of new higher-priority requests") {
    BudgetBroker broker{Budget{10, 0, 0}};
    REQUIRE(broker.submit({GoalId{1}, Priority::Background, Budget{10, 0, 0}}).has_value());
    for (std::uint64_t g = 2; g <= 3; ++g) {
        REQUIRE(broker.submit({GoalId{g}, Priority::Interactive, Budget{10, 0, 0}}).has_value());
        const auto grants = broker.allocate();
        REQUIRE(grants.size() == 1);
        CHECK(grants[0].goal == GoalId{g});
        CHECK(broker.release(GoalId{g}, Budget{10, 0, 0}) == Budget{10, 0, 0});
    }
    REQUIRE(broker.submit({GoalId{4}, Priority::Interactive, Budget{10, 0, 0}}).has_value());
    const auto grants = broker.allocate();
    REQUIRE(grants.size() == 1);
    CHECK(grants[0].goal == GoalId{1});
    CHECK(broker.pending() == 1);
}

TEST_CASE("M8.2b1: an aged request reserves returned capacity until it fits") {
    BudgetBroker broker{Budget{10, 0, 0}};
    REQUIRE(broker.submit({GoalId{1}, Priority::Interactive, Budget{8, 0, 0}}).has_value());
    REQUIRE(broker.allocate().size() == 1);
    REQUIRE(broker.submit({GoalId{2}, Priority::Background, Budget{10, 0, 0}}).has_value());
    for (int i = 0; i < 300; ++i) {
        CHECK(broker.allocate().empty());  // wait age saturates rather than wrapping
    }
    REQUIRE(broker.submit({GoalId{3}, Priority::Interactive, Budget{2, 0, 0}}).has_value());
    CHECK(broker.allocate().empty());  // do not let the new request spend the reserved capacity
    CHECK(broker.available() == Budget{2, 0, 0});
    CHECK(broker.release(GoalId{1}, Budget{8, 0, 0}) == Budget{8, 0, 0});
    const auto grants = broker.allocate();
    REQUIRE(grants.size() == 1);
    CHECK(grants[0].goal == GoalId{2});
    CHECK(broker.available() == Budget{});
    CHECK(broker.pending() == 1);
}
