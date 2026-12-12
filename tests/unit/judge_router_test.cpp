#include "aios/nn/judge_router.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <doctest/doctest.h>

using namespace aios;
using nn::JudgeRouter;

namespace {

using Result = std::expected<core::Proposal<int>, core::JudgeError>;

/// A fake level: answers `value` with `confidence`, or fails with `error`, and logs each call.
struct Fake {
    int value{0};
    std::optional<float> confidence;
    std::optional<core::JudgeErrorCode> error;
    std::uint64_t id{0};
    std::vector<std::uint64_t>* calls{nullptr};
    std::vector<core::Budget>* given{nullptr};

    Result operator()(const core::ContextView& /*view*/, core::Budget budget) const {
        if (calls != nullptr) calls->push_back(id);
        if (given != nullptr) given->push_back(budget);
        if (error) return std::unexpected(core::JudgeError{.code = *error, .detail = "fake"});
        return core::Proposal<int>{.value = value,
                                   .confidence = confidence,
                                   .justification = {},
                                   .label = core::kTrusted,
                                   .cost = budget,
                                   .judge = core::JudgeId{id}};
    }
};

constexpr core::Budget kCheap{.cpu_ns = 10, .memory_bytes = 100, .tokens = 0};
constexpr core::Budget kDear{.cpu_ns = 1000, .memory_bytes = 10'000, .tokens = 0};
constexpr core::Budget kPlenty{.cpu_ns = 1'000'000, .memory_bytes = 1'000'000, .tokens = 0};

const core::ContextView kView({}, {});

}  // namespace

static_assert(core::Judge<JudgeRouter<int>>, "the router is itself a Judge");

TEST_CASE("the cheapest level whose answer is confident enough wins") {
    std::vector<std::uint64_t> calls;
    JudgeRouter<int> router;
    router.add_level(
        0, kCheap, 0.9F,
        Fake{.value = 1, .confidence = 0.95F, .error = std::nullopt, .id = 10, .calls = &calls, .given = nullptr});
    router.add_level(
        2, kDear, 0.5F,
        Fake{.value = 2, .confidence = 0.99F, .error = std::nullopt, .id = 20, .calls = &calls, .given = nullptr});
    const Result p = router.judge(kView, kPlenty);
    REQUIRE(p.has_value());
    CHECK(p->value == 1);
    CHECK(p->judge == core::JudgeId{10});  // provenance names the level that answered
    CHECK(p->cost == kCheap);
    CHECK(calls == std::vector<std::uint64_t>{10});  // L2 never ran
}

TEST_CASE("low confidence and NoAnswer escalate; the cost covers every attempt") {
    std::vector<std::uint64_t> calls;
    std::vector<core::Budget> given;
    JudgeRouter<int> router;
    router.add_level(0, kCheap, 0.9F,
                     Fake{.value = 1,
                          .confidence = std::nullopt,
                          .error = core::JudgeErrorCode::NoAnswer,
                          .id = 10,
                          .calls = &calls,
                          .given = &given});
    router.add_level(
        1, kCheap, 0.9F,
        Fake{.value = 2, .confidence = 0.4F, .error = std::nullopt, .id = 11, .calls = &calls, .given = &given});
    router.add_level(
        3, kDear, 0.9F,
        Fake{.value = 3, .confidence = 0.95F, .error = std::nullopt, .id = 13, .calls = &calls, .given = &given});
    const Result p = router.judge(kView, kPlenty);
    REQUIRE(p.has_value());
    CHECK(p->value == 3);
    CHECK(calls == std::vector<std::uint64_t>{10, 11, 13});
    CHECK(given == std::vector<core::Budget>{kCheap, kCheap, kDear});  // each level gets exactly its cost
    CHECK(p->cost == kCheap + kCheap + kDear);
}

TEST_CASE("a proposal without a confidence is sufficient; a NaN confidence is not") {
    JudgeRouter<int> rules;
    rules.add_level(0, kCheap, 0.9F,
                    Fake{.value = 7,
                         .confidence = std::nullopt,
                         .error = std::nullopt,
                         .id = 1,
                         .calls = nullptr,
                         .given = nullptr});
    CHECK(rules.judge(kView, kPlenty)->value == 7);

    JudgeRouter<int> nan_then_good;
    nan_then_good.add_level(0, kCheap, 0.1F,
                            Fake{.value = 1,
                                 .confidence = std::numeric_limits<float>::quiet_NaN(),
                                 .error = std::nullopt,
                                 .id = 0,
                                 .calls = nullptr,
                                 .given = nullptr});
    nan_then_good.add_level(
        1, kCheap, 0.1F,
        Fake{.value = 2, .confidence = 0.5F, .error = std::nullopt, .id = 0, .calls = nullptr, .given = nullptr});
    CHECK(nan_then_good.judge(kView, kPlenty)->value == 2);
}

TEST_CASE("levels that do not fit the remaining budget are skipped") {
    std::vector<std::uint64_t> calls;
    JudgeRouter<int> router;
    router.add_level(
        0, kCheap, 0.9F,
        Fake{.value = 1, .confidence = 0.1F, .error = std::nullopt, .id = 10, .calls = &calls, .given = nullptr});
    router.add_level(
        4, kDear, 0.9F,
        Fake{.value = 4, .confidence = 0.99F, .error = std::nullopt, .id = 14, .calls = &calls, .given = nullptr});
    const Result p = router.judge(kView, kCheap + kCheap);  // L4 is unaffordable once L0 has run
    REQUIRE_FALSE(p.has_value());
    CHECK(p.error().code == core::JudgeErrorCode::NoAnswer);
    CHECK(calls == std::vector<std::uint64_t>{10});

    calls.clear();
    const Result none = router.judge(kView, core::Budget{});  // nothing affordable at all
    CHECK(none.error().code == core::JudgeErrorCode::OverBudget);
    CHECK(calls.empty());
}

TEST_CASE("an Internal error stops routing instead of being masked by a later level") {
    std::vector<std::uint64_t> calls;
    JudgeRouter<int> router;
    router.add_level(0, kCheap, 0.9F,
                     Fake{.value = 0,
                          .confidence = std::nullopt,
                          .error = core::JudgeErrorCode::Internal,
                          .id = 10,
                          .calls = &calls,
                          .given = nullptr});
    router.add_level(
        1, kCheap, 0.9F,
        Fake{.value = 2, .confidence = 0.99F, .error = std::nullopt, .id = 11, .calls = &calls, .given = nullptr});
    const Result p = router.judge(kView, kPlenty);
    CHECK(p.error().code == core::JudgeErrorCode::Internal);
    CHECK(p.error().detail.find("L0") != std::string::npos);
    CHECK(calls == std::vector<std::uint64_t>{10});
}

TEST_CASE("an empty router has no answer, and levels must be well formed and strictly ascending") {
    const JudgeRouter<int> empty;
    CHECK(empty.judge(kView, kPlenty).error().code == core::JudgeErrorCode::NoAnswer);

    JudgeRouter<int> router;
    router.add_level(1, kCheap, 0.5F,
                     Fake{.value = 0,
                          .confidence = std::nullopt,
                          .error = std::nullopt,
                          .id = 0,
                          .calls = nullptr,
                          .given = nullptr});
    CHECK_THROWS_AS(router.add_level(1, kCheap, 0.5F,
                                     Fake{.value = 0,
                                          .confidence = std::nullopt,
                                          .error = std::nullopt,
                                          .id = 0,
                                          .calls = nullptr,
                                          .given = nullptr}),
                    std::invalid_argument);  // not ascending
    CHECK_THROWS_AS(router.add_level(0, kCheap, 0.5F,
                                     Fake{.value = 0,
                                          .confidence = std::nullopt,
                                          .error = std::nullopt,
                                          .id = 0,
                                          .calls = nullptr,
                                          .given = nullptr}),
                    std::invalid_argument);
    CHECK_THROWS_AS(router.add_level(5, kCheap, 0.5F,
                                     Fake{.value = 0,
                                          .confidence = std::nullopt,
                                          .error = std::nullopt,
                                          .id = 0,
                                          .calls = nullptr,
                                          .given = nullptr}),
                    std::invalid_argument);  // above L4
    CHECK_THROWS_AS(router.add_level(2, kCheap, std::nanf(""),
                                     Fake{.value = 0,
                                          .confidence = std::nullopt,
                                          .error = std::nullopt,
                                          .id = 0,
                                          .calls = nullptr,
                                          .given = nullptr}),
                    std::invalid_argument);
    CHECK_THROWS_AS(router.add_level(2, kCheap, 0.5F, JudgeRouter<int>::Fn{}), std::invalid_argument);
    CHECK(router.levels() == 1);
}
