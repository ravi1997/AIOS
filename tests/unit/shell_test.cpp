// M9.1a: the text shell over the simulator. State an intent, see the plan, approve, explain.

#include "aios/shell/shell.hpp"

#include <string>

#include <doctest/doctest.h>

using aios::shell::Shell;

namespace {
bool has(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}
}  // namespace

TEST_CASE("help lists the commands") {
    Shell sh;
    const auto out = sh.handle("help");
    for (const char* cmd : {"ls", "do", "approve", "explain", "audit", "outbox", "quit"}) {
        CHECK(has(out, cmd));
    }
}

TEST_CASE("an allowed intent runs to completion and changes the store") {
    Shell sh;
    CHECK(has(sh.handle("ls"), "object#1"));
    const auto out = sh.handle("do archive 1");
    CHECK(has(out, "plan"));
    CHECK(has(out, "completed"));
    CHECK(has(sh.handle("ls"), "[archived]"));
}

TEST_CASE("an external effect waits for approve, and explain shows the decisions") {
    Shell sh;
    const auto asked = sh.handle("do mail 2");
    CHECK(has(asked, "approval"));
    CHECK(has(sh.handle("outbox"), "empty"));

    const auto done = sh.handle("approve");
    CHECK(has(done, "completed"));
    CHECK(has(sh.handle("outbox"), "mail.send"));

    const auto why = sh.handle("explain");
    CHECK(has(why, "NeedsApproval"));  // the first decision was a denial pending approval
    CHECK(has(why, "Approved"));
    CHECK(has(why, "mail.send"));
}

TEST_CASE("approve with nothing pending says so") {
    Shell sh;
    CHECK(has(sh.handle("approve"), "nothing"));
}

TEST_CASE("an unknown verb turns into a question, not an action") {
    Shell sh;
    const auto out = sh.handle("do fly 1");
    CHECK(has(out, "?"));
    CHECK(has(out, "fly"));
}

TEST_CASE("the audit chain verifies and cannot be cleared from the shell") {
    Shell sh;
    (void)sh.handle("do archive 1");
    const auto out = sh.handle("audit");
    CHECK(has(out, "verified"));
    CHECK(has(sh.handle("audit clear"), "cannot"));  // audit integrity outranks user control
}

TEST_CASE("bad input gets a usage message") {
    Shell sh;
    CHECK(has(sh.handle("do archive"), "usage"));
    CHECK(has(sh.handle("do archive x"), "usage"));
    CHECK(has(sh.handle("frobnicate"), "unknown command"));
    CHECK(sh.handle("").empty());
    CHECK_FALSE(sh.done());
    (void)sh.handle("quit");
    CHECK(sh.done());
}
