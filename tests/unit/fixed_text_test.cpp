#include "aios/core/fixed_text.hpp"

#include <string>

#include <doctest/doctest.h>

using namespace aios::core;

TEST_CASE("FixedText appends text and numbers in place") {
    FixedText<32> t{"object#"};
    t.append(std::uint64_t{42}).append(" denied");
    CHECK(t.view() == "object#42 denied");
    CHECK(t == "object#42 denied");
    CHECK_FALSE(t.truncated());
}

TEST_CASE("FixedText truncates instead of overflowing, and says so") {
    FixedText<8> t{"0123456"};
    t.append("789");
    CHECK(t.view() == "01234567");
    CHECK(t.truncated());
    t.append(std::uint64_t{9});
    CHECK(t.view() == "01234567");
}

TEST_CASE("FixedText joins std::string messages for display") {
    const FixedText<16> t{"no capability"};
    const std::string msg = "refused: " + t;
    CHECK(msg == "refused: no capability");
    CHECK(std::string{"("} + t + ")" == "(no capability)");
    CHECK(FixedText<4>{}.view().empty());
    CHECK(FixedText<4>{std::uint64_t{0}}.view() == "0");
}
