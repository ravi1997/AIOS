#include "aios/core/label.hpp"

#include <doctest/doctest.h>

#include "aios/core/judge.hpp"

using namespace aios::core;

TEST_CASE("label join is as tainted as the most tainted input") {
    CHECK_FALSE(kTrusted.join(kTrusted).tainted());
    CHECK(kTrusted.join(kUntrusted).tainted());
    CHECK(kUntrusted.join(kTrusted).tainted());
}

TEST_CASE("a context view's label joins all of its claims") {
    Claim a{};
    Claim b{};
    b.label = kUntrusted;
    CHECK_FALSE(ContextView({a}, {}).label().tainted());
    CHECK(ContextView({a, b}, {}).label().tainted());
}
