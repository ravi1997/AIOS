#include "aios/kernel/input/line_editor.hpp"

#include <cstdint>
#include <string>
#include <string_view>

#include <doctest/doctest.h>

#include "aios/kernel/input/ps2_keyboard.hpp"

using aios::kernel::input::LineEditor;

namespace {

// Feeds `keys` and returns everything echoed; stops after a finished line.
template <std::size_t N>
std::string type(LineEditor<N>& editor, std::string_view keys, bool* done = nullptr) {
    std::string echoed;
    for (const char c : keys) {
        const auto step = editor.feed(c);
        echoed += step.echo;
        if (step.done) {
            if (done != nullptr) {
                *done = true;
            }
            break;
        }
    }
    return echoed;
}

}  // namespace

TEST_CASE("printable keys are echoed and Enter finishes the line") {
    LineEditor<16> editor;
    bool done = false;
    CHECK(type(editor, "hi!\n", &done) == "hi!\n");
    CHECK(done);
    CHECK(editor.line() == "hi!");
}

TEST_CASE("Backspace erases the last character on the screen and in the line") {
    LineEditor<16> editor;
    CHECK(type(editor, "hx\bi\n") == "hx\b \bi\n");
    CHECK(editor.line() == "hi");
    LineEditor<16> del;
    CHECK(type(del, "ab\x7f\n") == "ab\b \b\n");
    CHECK(del.line() == "a");
}

TEST_CASE("Backspace on an empty line does nothing") {
    LineEditor<16> editor;
    CHECK(type(editor, "\b\ba\n") == "a\n");
    CHECK(editor.line() == "a");
}

TEST_CASE("Ctrl+U erases the whole line") {
    LineEditor<16> editor;
    CHECK(type(editor, "abc\x15z\n") == "abc\b \b\b \b\b \bz\n");
    CHECK(editor.line() == "z");
}

TEST_CASE("a full line ignores more characters but still edits and finishes") {
    LineEditor<4> editor;
    CHECK(type(editor, "abcdef\bg\n") == "abcd\b \bg\n");
    CHECK(editor.line() == "abcg");
}

TEST_CASE("other control keys and non-ASCII bytes are ignored") {
    LineEditor<16> editor;
    CHECK(type(editor,
               "a\t\x1b\x01\x80\xff"
               "b\n") == "ab\n");
    CHECK(editor.line() == "ab");
}

TEST_CASE("a finished line is kept until the next key starts a new one") {
    LineEditor<16> editor;
    (void)type(editor, "one\n");
    CHECK(editor.line() == "one");
    CHECK(type(editor, "two\n") == "two\n");
    CHECK(editor.line() == "two");
}

TEST_CASE("the Delete key reaches the editor as DEL and erases like Backspace") {
    aios::kernel::input::ScancodeDecoder decoder;
    LineEditor<16> editor;
    // h, x, Delete (E0 53 / E0 D3), i, Enter: make and break codes as the keyboard sends them.
    const std::uint8_t bytes[] = {0x23, 0xA3, 0x2D, 0xAD, 0xE0, 0x53, 0xE0, 0xD3, 0x17, 0x97, 0x1C, 0x9C};
    bool done = false;
    for (const std::uint8_t b : bytes) {
        const auto key = decoder.feed(b);
        if (key && key->ascii != 0) {
            done = editor.feed(key->ascii).done || done;
        }
    }
    CHECK(done);
    CHECK(editor.line() == "hi");
}
