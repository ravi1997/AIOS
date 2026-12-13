// M5.32b2: `say <request>` in the shell. The intent parser proposes, the resolver asks, and only the
// user's `yes` records the intent (or runs the goal command).

#include <string>

#include <doctest/doctest.h>

#include "aios/shell/shell.hpp"

using aios::shell::Shell;

namespace {
bool has(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}
}  // namespace

TEST_CASE("say asks before anything is recorded, and yes runs the confirmed intent") {
    Shell sh;
    const auto asked = sh.handle("say find the budget");
    CHECK(has(asked, "read 'budget' (object#3)?"));
    CHECK(has(asked, "yes/no"));
    CHECK(has(sh.handle("history"), "no intents yet"));  // a proposal is not the user's intent

    const auto done = sh.handle("yes");
    CHECK(has(done, "completed"));
    CHECK(has(sh.handle("history"), "read object#3"));
    CHECK(has(sh.handle("yes"), "nothing to confirm"));  // one yes confirms one question
}

TEST_CASE("say maps an organize request to archive") {
    Shell sh;
    CHECK(has(sh.handle("say organize the report draft"), "archive 'report draft' (object#1)?"));
    CHECK(has(sh.handle("yes"), "completed"));
    CHECK(has(sh.handle("ls"), "[archived]"));
}

TEST_CASE("no drops the reading and records nothing") {
    Shell sh;
    CHECK(has(sh.handle("say find the budget"), "yes/no"));
    CHECK(has(sh.handle("no"), "dropped"));
    CHECK(has(sh.handle("yes"), "nothing to confirm"));
    CHECK(has(sh.handle("history"), "no intents yet"));
}

TEST_CASE("yes answers only the question just asked") {
    Shell sh;
    CHECK(has(sh.handle("say find the budget"), "yes/no"));
    CHECK(has(sh.handle("do delete 3"), "completed"));
    CHECK(has(sh.handle("yes"), "nothing to confirm"));
}

TEST_CASE("say move X into Y asks, and yes moves the object into the destination (M5.36b)") {
    Shell sh;
    const auto asked = sh.handle("say move the budget into the holiday photo");
    CHECK(has(asked, "move 'budget' (object#3) into 'holiday photo' (object#4)?"));
    CHECK(has(sh.handle("history"), "no intents yet"));
    const auto done = sh.handle("yes");
    CHECK(has(done, "object.read object#3"));
    CHECK(has(done, "object.write object#4"));
    CHECK(has(done, "object.delete object#3"));
    CHECK(has(done, "completed"));
    const auto listing = sh.handle("ls");
    CHECK(has(listing, "object#3  (deleted)"));
    CHECK(has(listing, "[moved here]"));
    // The destination is part of the intent, not an intent of its own.
    const auto hist = sh.handle("history");
    CHECK(has(hist, "move object#3 into object#4"));
    CHECK(hist.find("#2") == std::string::npos);
}

TEST_CASE("a destination that names nothing becomes a question, and nothing moves") {
    Shell sh;
    const auto out = sh.handle("say move the receipts into the finance folder");
    CHECK(has(out, "nothing named"));
    CHECK(has(sh.handle("yes"), "nothing to confirm"));
    CHECK(has(sh.handle("history"), "no intents yet"));
}

TEST_CASE("an unknown object becomes a question, never a guess") {
    Shell sh;
    const auto out = sh.handle("say find object#9");
    CHECK(has(out, "nothing named 'object#9'"));
    CHECK_FALSE(has(out, "yes/no"));
    CHECK(has(sh.handle("yes"), "nothing to confirm"));
}

TEST_CASE("say cancel goal N cancels the goal waiting for approval, after yes") {
    Shell sh;
    CHECK(has(sh.handle("do mail 1"), "approve"));
    CHECK(has(sh.handle("say cancel goal 1"), "cancel goal #1?"));
    CHECK(has(sh.handle("yes"), "goal #1 cancelled"));
    CHECK(has(sh.handle("approve"), "nothing is waiting"));
    CHECK(has(sh.handle("outbox"), "empty"));
}

TEST_CASE("cancelling a goal that is not waiting changes nothing") {
    Shell sh;
    CHECK(has(sh.handle("do mail 1"), "approve"));
    CHECK(has(sh.handle("say stop goal 5"), "cancel goal #5?"));
    CHECK(has(sh.handle("yes"), "no goal #5 of yours is waiting"));
    CHECK(has(sh.handle("approve"), "completed"));  // goal #1 is still there
}

TEST_CASE("status and explain requests point at the commands that answer them") {
    Shell sh;
    CHECK(has(sh.handle("say how much disk space is left"), "ls"));
    CHECK(has(sh.handle("say why did you do that"), "explain"));
    CHECK(has(sh.handle("say"), "usage: say"));
}

TEST_CASE("explain after a confirmed say shows what the model proposed and that the user confirmed it") {
    Shell sh;
    CHECK(has(sh.handle("say find the budget"), "yes/no"));
    CHECK(has(sh.handle("yes"), "completed"));
    const auto why = sh.handle("explain");
    CHECK(has(why, "proposed by model "));
    CHECK(has(why, "read 'budget' (object#3)"));
    CHECK(has(why, "you confirmed"));
    CHECK(has(why, "object.read"));  // the Governor's decisions are still listed

    // A typed `do` has no model behind it, so its explanation names none.
    CHECK(has(sh.handle("do read 2"), "completed"));
    CHECK_FALSE(has(sh.handle("explain"), "proposed by model"));
}

TEST_CASE("a confirmed say that a waiting goal blocks does not change what explain attributes") {
    Shell sh;
    CHECK(has(sh.handle("do mail 1"), "approve"));
    CHECK(has(sh.handle("say find the budget"), "yes/no"));
    CHECK(has(sh.handle("yes"), "waiting for approval"));
    CHECK_FALSE(has(sh.handle("explain"), "proposed by model"));  // explain still shows the mail goal
}
