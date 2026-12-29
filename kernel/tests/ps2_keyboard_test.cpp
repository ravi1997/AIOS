#include "aios/kernel/input/ps2_keyboard.hpp"

#include <cstdint>
#include <initializer_list>
#include <string>

#include <doctest/doctest.h>

using namespace aios::kernel::input;

namespace {

// Feeds `bytes` and returns the characters of the key presses.
std::string type(ScancodeDecoder& d, std::initializer_list<std::uint8_t> bytes) {
    std::string out;
    for (const auto b : bytes) {
        if (const auto e = d.feed(b); e && e->pressed && e->ascii != 0) {
            out += e->ascii;
        }
    }
    return out;
}

}  // namespace

TEST_CASE("letters, digits and space decode on press, not on release") {
    ScancodeDecoder d;
    // h i <space> 4 2, each pressed and released.
    CHECK(type(d, {0x23, 0xA3, 0x17, 0x97, 0x39, 0xB9, 0x05, 0x85, 0x03, 0x83}) == "hi 42");
}

TEST_CASE("a release is reported as an event without a character") {
    ScancodeDecoder d;
    const auto press = d.feed(0x1E);
    const auto release = d.feed(0x9E);
    REQUIRE(press.has_value());
    REQUIRE(release.has_value());
    CHECK(press->pressed);
    CHECK(press->ascii == 'a');
    CHECK(press->code == 0x1E);
    CHECK_FALSE(release->pressed);
    CHECK(release->code == 0x1E);
    CHECK(release->ascii == 0);
}

TEST_CASE("either shift gives upper case and shifted symbols while held") {
    ScancodeDecoder d;
    CHECK(type(d, {0x2A, 0x23, 0xA3, 0x02, 0x82, 0xAA, 0x23, 0xA3}) == "H!h");
    CHECK(type(d, {0x36, 0x0C, 0x8C, 0x27, 0xA7, 0xB6, 0x0C}) == "_:-");
}

TEST_CASE("caps lock toggles letters on each press, and shift inverts it") {
    ScancodeDecoder d;
    CHECK(type(d, {0x3A, 0xBA, 0x1E, 0x9E, 0x02, 0x82}) == "A1");
    CHECK(type(d, {0x2A, 0x1E, 0x9E, 0xAA}) == "a");
    CHECK(type(d, {0x3A, 0xBA, 0x1E}) == "a");
}

TEST_CASE("control with a letter gives its control character") {
    ScancodeDecoder d;
    CHECK(type(d, {0x1D, 0x2E, 0xAE, 0x9D, 0x2E}) == std::string{"\x03"} + "c");
    CHECK(type(d, {0xE0, 0x1D, 0x20, 0xA0, 0xE0, 0x9D}) == "\x04");
}

TEST_CASE("enter, backspace and tab give their control characters") {
    ScancodeDecoder d;
    CHECK(type(d, {0x1C, 0x9C, 0x0E, 0x8E, 0x0F, 0x8F}) == "\n\b\t");
    // The keypad's Enter is extended.
    CHECK(type(d, {0xE0, 0x1C, 0xE0, 0x9C}) == "\n");
}

TEST_CASE("extended keys are marked extended and give no character") {
    ScancodeDecoder d;
    const auto prefix = d.feed(0xE0);
    CHECK_FALSE(prefix.has_value());
    const auto up = d.feed(0x48);
    REQUIRE(up.has_value());
    CHECK(up->extended);
    CHECK(up->pressed);
    CHECK(up->code == 0x48);
    CHECK(up->ascii == 0);
    // The next plain 0x48 is the keypad's 8, not an arrow.
    const auto eight = d.feed(0x48);
    REQUIRE(eight.has_value());
    CHECK_FALSE(eight->extended);
}

TEST_CASE("the fake shifts around extended keys do not change the shift state") {
    ScancodeDecoder d;
    // Print Screen with num lock: E0 2A E0 37, then E0 B7 E0 AA; then 'a'.
    CHECK(type(d, {0xE0, 0x2A, 0xE0, 0x37, 0xE0, 0xB7, 0xE0, 0xAA, 0x1E}) == "a");
    CHECK(type(d, {0x2A, 0xE0, 0xAA, 0x1E, 0xAA}) == "A");
}

TEST_CASE("the pause key's six bytes are one event and leave the decoder in sync") {
    ScancodeDecoder d;
    int events = 0;
    for (const std::uint8_t b : std::initializer_list<std::uint8_t>{0xE1, 0x1D, 0x45, 0xE1, 0x9D, 0xC5}) {
        if (const auto e = d.feed(b)) {
            ++events;
            CHECK(e->code == ScancodeDecoder::kPause);
        }
    }
    CHECK(events == 1);
    CHECK(type(d, {0x1E}) == "a");
}

TEST_CASE("controller replies and unknown codes are ignored") {
    ScancodeDecoder d;
    for (const std::uint8_t b : std::initializer_list<std::uint8_t>{0xFA, 0xFE, 0xAA, 0x00, 0xFF}) {
        const auto e = d.feed(b);
        CHECK((!e || e->ascii == 0));
    }
    CHECK(type(d, {0x1E}) == "a");
}

TEST_CASE("a broken pause sequence is abandoned and the bytes after it decode normally") {
    ScancodeDecoder d;
    int pauses = 0;
    std::string typed;
    for (const std::uint8_t b : std::initializer_list<std::uint8_t>{0xE1, 0x1E, 0x9E, 0x30, 0xB0, 0xFA}) {
        if (const auto e = d.feed(b)) {
            pauses += e->code == ScancodeDecoder::kPause ? 1 : 0;
            if (e->pressed && e->ascii != 0) {
                typed += e->ascii;
            }
        }
    }
    CHECK(pauses == 0);
    CHECK(typed == "ab");
}

TEST_CASE("a controller reply inside the pause sequence neither ends nor breaks it") {
    ScancodeDecoder d;
    int pauses = 0;
    for (const std::uint8_t b : std::initializer_list<std::uint8_t>{0xE1, 0x1D, 0xFA, 0x45, 0xE1, 0x9D, 0xC5}) {
        if (const auto e = d.feed(b)) {
            CHECK(e->code == ScancodeDecoder::kPause);
            ++pauses;
        }
    }
    CHECK(pauses == 1);
    CHECK(type(d, {0x1E}) == "a");
}
