#include "aios/kernel/input/line_editor.hpp"

#include <string>
#include <string_view>

#include <doctest/doctest.h>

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
