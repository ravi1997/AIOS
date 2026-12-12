#include "aios/nn/tunable.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <doctest/doctest.h>

using namespace aios;
using nn::ChangeMeta;
using nn::Tunable;
using nn::TunableError;

namespace {

ChangeMeta meta(std::uint64_t id, std::optional<float> confidence = std::nullopt) {
    return ChangeMeta{.id = core::ClaimId{id},
                      .subject = core::ObjectId{7},
                      .step = core::StepId{id + 100},
                      .owner = core::PrincipalId{1},
                      .at = id * 10,
                      .status = confidence ? core::EpistemicStatus::ModelInferred : core::EpistemicStatus::UserAsserted,
                      .confidence = confidence,
                      .label = core::kTrusted};
}

}  // namespace

TEST_CASE("a tunable starts at its default and declares type, bounds and metric") {
    const Tunable<double> t("router.l1_min_confidence", 0.5, 0.99, 0.8, "judge_accuracy");
    CHECK(t.value() == 0.8);
    CHECK(t.default_value() == 0.8);
    CHECK(t.lo() == 0.5);
    CHECK(t.hi() == 0.99);
    CHECK(t.metric() == "judge_accuracy");
    CHECK(t.history().empty());
    CHECK_THROWS_AS(Tunable<double>("x", 1.0, 0.0, 0.5, "m"), std::invalid_argument);  // lo > hi
    CHECK_THROWS_AS(Tunable<double>("x", 0.0, 1.0, 2.0, "m"), std::invalid_argument);  // default outside
    CHECK_THROWS_AS(Tunable<double>("x", std::nan(""), 1.0, 0.5, "m"), std::invalid_argument);
}

TEST_CASE("a change is a Claim that takes effect only when applied") {
    Tunable<std::int64_t> t("cache.max_seq", 16, 512, 64, "latency_ns");
    const auto c = t.change(128, meta(1, 0.7F));
    REQUIRE(c.has_value());
    CHECK(t.value() == 64);  // proposing changes nothing
    CHECK(c->predicate == "tunable:cache.max_seq");
    CHECK(c->object == "128");
    CHECK(c->status == core::EpistemicStatus::ModelInferred);
    CHECK(c->confidence == 0.7F);
    CHECK_FALSE(c->supersedes.has_value());  // first change supersedes the default
    REQUIRE(t.apply(*c).has_value());
    CHECK(t.value() == 128);
    REQUIRE(t.history().size() == 1);
    CHECK(t.history()[0].id == core::ClaimId{1});

    const auto d = t.change(256, meta(2));
    CHECK(d->supersedes == core::ClaimId{1});
}

TEST_CASE("changes outside the bounds or not a number are refused") {
    Tunable<double> t("x", 0.0, 1.0, 0.5, "m");
    CHECK(t.change(1.5, meta(1)).error() == TunableError::OutOfBounds);
    CHECK(t.change(std::nan(""), meta(1)).error() == TunableError::NotANumber);

    // A hand-made Claim cannot smuggle a value past the bounds either.
    core::Claim forged = *t.change(0.75, meta(2));
    forged.object = "7";
    CHECK(t.apply(forged).error() == TunableError::OutOfBounds);
    forged.object = "seven";
    CHECK(t.apply(forged).error() == TunableError::Malformed);
    forged.object = "0.75";
    forged.predicate = "tunable:y";
    CHECK(t.apply(forged).error() == TunableError::WrongTunable);
    CHECK(t.value() == 0.5);
    CHECK(t.history().empty());
}

TEST_CASE("a change made against an old value is stale") {
    Tunable<double> t("x", 0.0, 1.0, 0.5, "m");
    const auto a = t.change(0.6, meta(1));
    const auto b = t.change(0.7, meta(2));  // also supersedes the default
    REQUIRE(t.apply(*a).has_value());
    CHECK(t.apply(*b).error() == TunableError::StaleChange);
    CHECK(t.value() == 0.6);
}

TEST_CASE("every change can be reverted by a new Claim, and values round-trip exactly") {
    Tunable<float> t("x", 0.0F, 1.0F, 0.5F, "m");
    CHECK(t.revert(meta(9)).error() == TunableError::NothingToRevert);
    const float third = 1.0F / 3.0F;
    REQUIRE(t.apply(*t.change(third, meta(1))).has_value());
    CHECK(t.value() == third);  // shortest round-trip text, bit-exact
    REQUIRE(t.apply(*t.change(0.25F, meta(2))).has_value());

    const auto undo = t.revert(meta(3));
    REQUIRE(undo.has_value());
    CHECK(undo->supersedes == core::ClaimId{2});
    REQUIRE(t.apply(*undo).has_value());
    CHECK(t.value() == third);
    CHECK(t.history().size() == 3);  // nothing is erased: the revert is itself recorded

    REQUIRE(t.apply(*t.revert(meta(4))).has_value());  // undoing the undo
    CHECK(t.value() == 0.25F);
}

TEST_CASE("reverting the first change restores the default") {
    Tunable<std::int64_t> t("n", 0, 10, 3, "m");
    REQUIRE(t.apply(*t.change(5, meta(1))).has_value());
    REQUIRE(t.apply(*t.revert(meta(2))).has_value());
    CHECK(t.value() == 3);
}
