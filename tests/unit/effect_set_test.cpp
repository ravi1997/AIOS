// M1.5c2c: a Step's effects live inline in a fixed-capacity EffectSet, so a StepSpec is
// trivially copyable and the Governor's private copy of an authorised Step needs no heap.
// A set that would overflow refuses the extra effect; it never drops one silently.

#include <stdexcept>
#include <type_traits>

#include <doctest/doctest.h>

#include "aios/core/effect.hpp"

using namespace aios::core;

static_assert(std::is_trivially_copyable_v<EffectSet>);
static_assert(std::is_trivially_copyable_v<StepSpec>);
static_assert(EffectSet::kCapacity >= 8);

namespace {

Effect write_to(std::uint64_t object) {
    return Effect{Operation::Write,          ObjectId{object}, ContentRef::of("x"),
                  Reversibility::Reversible, kTrusted,         "object.write"};
}

}  // namespace

TEST_CASE("an EffectSet holds up to its capacity, in order") {
    EffectSet set;
    CHECK(set.empty());
    for (std::uint64_t i = 0; i < EffectSet::kCapacity; ++i) {
        CHECK(set.try_push_back(write_to(i)));
    }
    CHECK(set.size() == EffectSet::kCapacity);
    CHECK(set.full());
    CHECK(set.front().target == ObjectId{0});
    CHECK(set.back().target == ObjectId{EffectSet::kCapacity - 1});
    std::uint64_t expected = 0;
    for (const Effect& e : set) {
        CHECK(e.target == ObjectId{expected++});
    }
}

TEST_CASE("an effect past the capacity is refused and the set is unchanged") {
    EffectSet set;
    for (std::uint64_t i = 0; i < EffectSet::kCapacity; ++i) {
        set.push_back(write_to(i));
    }
    const EffectSet before = set;
    CHECK_FALSE(set.try_push_back(write_to(99)));
    CHECK(set == before);
    CHECK_THROWS_AS(set.push_back(write_to(99)), std::length_error);
    CHECK(set == before);
}

TEST_CASE("a braced list longer than the capacity is refused, not truncated") {
    auto too_many = [] {
        return EffectSet{write_to(0),  write_to(1),  write_to(2),  write_to(3),  write_to(4),  write_to(5),
                         write_to(6),  write_to(7),  write_to(8),  write_to(9),  write_to(10), write_to(11),
                         write_to(12), write_to(13), write_to(14), write_to(15), write_to(16)};
    };
    static_assert(EffectSet::kCapacity < 17);
    CHECK_THROWS_AS(too_many(), std::length_error);
}

TEST_CASE("equal sets compare equal; slots past the size do not count") {
    EffectSet a{write_to(1), write_to(2)};
    EffectSet b{write_to(1), write_to(2), write_to(3)};
    CHECK(a != b);
    b.pop_back();
    CHECK(a == b);
    CHECK(a[1].target == ObjectId{2});
}

TEST_CASE("a StepSpec copy carries its effects") {
    const StepSpec spec{StepId{1}, "step", {write_to(4), write_to(5)}, Budget{1, 0, 0}};
    const StepSpec copy = spec;
    REQUIRE(copy.effects.size() == 2);
    CHECK(copy.effects[0].target == ObjectId{4});
    CHECK(copy.effects[1].target == ObjectId{5});
}
