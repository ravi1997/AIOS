// M9.1a: the text shell over the simulator. State an intent, see the plan, approve, explain.

#include "aios/shell/shell.hpp"

#include <algorithm>
#include <string>
#include <vector>

#include <doctest/doctest.h>

using aios::shell::Shell;

namespace aios::shell {
/// Acts as another principal, which no shell command does: opens their space and recalls from it
/// at the shell's current time, so the user's grants to them get used (M2.141).
struct ShellTestAccess {
    static void set_retention(Shell& sh, std::string kind, core::Instant ttl) {
        sh.memory_.set_retention(std::move(kind), ttl);
    }
    static void recall_as(Shell& sh, core::PrincipalId who, core::ObjectId space) {
        (void)sh.memory_.open_space(space, who);
        core::CapSet caps;
        caps.add(*sh.table_.mint_root(who, space, core::Rights::Read));
        REQUIRE(sh.memory_.recall(caps, space, services::Pattern{}, sh.now_).has_value());
    }
    /// Another principal records `text` in their own space and shares it with the user (M2.161).
    static void share_into_user(Shell& sh, core::PrincipalId who, core::ObjectId space, core::ClaimId id,
                                const std::string& text, std::optional<core::Instant> until) {
        (void)sh.memory_.open_space(space, who);
        core::CapSet caps;
        caps.add(*sh.table_.mint_root(
            who, space, core::Rights::Read | core::Rights::Write | core::Rights::Create | core::Rights::Delegate));
        const auto authorize = [&](core::StepId step, core::Operation op, const std::string& payload,
                                   const char* contract) {
            const core::StepSpec spec{step,
                                      contract,
                                      {core::Effect{op, space, core::ContentRef::of(payload),
                                                    core::Reversibility::Reversible, core::kTrusted, contract}},
                                      core::Budget{1, 0, 0}};
            auto auth = sh.governor_.authorize(
                core::Proposal<core::StepSpec>{spec, {}, {}, core::kTrusted, {}, core::JudgeId{}}, caps,
                core::Budget{1000, 0, 0}, core::UserApproval{step, who});
            REQUIRE(auth.has_value());
            return std::move(*auth);
        };
        core::Claim c{};
        c.id = id;
        c.subject = space;
        c.predicate = "note";
        c.object = text;
        c.valid_from = sh.now_;
        c.recorded_at = sh.now_;
        c.status = core::EpistemicStatus::UserAsserted;
        c.owner = who;
        c.label = core::kTrusted;
        c.provenance.step = core::StepId{id.v};
        REQUIRE(sh.memory_
                    .record(authorize(core::StepId{id.v}, core::Operation::Create,
                                      services::MemoryService::payload_for(id), "memory.record"),
                            c, "note")
                    .has_value());
        REQUIRE(sh.memory_
                    .share(authorize(core::StepId{id.v + 1}, core::Operation::Write,
                                     services::MemoryService::share_payload(id, Shell::kUser, until), "memory.share"),
                           id, Shell::kUser, until)
                    .has_value());
    }
};
}  // namespace aios::shell

namespace {
bool has(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}
}  // namespace

TEST_CASE("help lists the commands") {
    Shell sh;
    const auto out = sh.handle("help");
    for (const char* cmd :
         {"ls", "do", "say", "yes", "approve", "cancel", "history", "explain", "audit", "outbox", "quit"}) {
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

TEST_CASE("approve takes no arguments and leaves the pending goal untouched when given some") {
    Shell sh;
    (void)sh.handle("do mail 2");
    CHECK(has(sh.handle("approve no"), "usage"));
    CHECK(has(sh.handle("approve 7"), "usage"));
    CHECK(has(sh.handle("outbox"), "empty"));  // nothing was sent
    CHECK(has(sh.handle("approve"), "completed"));
}

TEST_CASE("a new intent does not silently drop a goal waiting for approval") {
    Shell sh;
    (void)sh.handle("do mail 2");
    CHECK(has(sh.handle("do fly 1"), "waiting for approval"));
    CHECK(has(sh.handle("approve"), "completed"));
    CHECK(has(sh.handle("outbox"), "mail.send"));
}

TEST_CASE("cancel drops the pending goal without running it") {
    Shell sh;
    (void)sh.handle("do mail 2");
    CHECK(has(sh.handle("cancel"), "cancelled"));
    CHECK(has(sh.handle("approve"), "nothing"));
    CHECK(has(sh.handle("outbox"), "empty"));
    CHECK(has(sh.handle("cancel"), "nothing"));
    CHECK(has(sh.handle("do archive 1"), "completed"));
}

TEST_CASE("tabs and CRLF line endings separate words like spaces") {
    Shell sh;
    CHECK(has(sh.handle("help\r"), "commands"));
    CHECK(has(sh.handle("do\tarchive\t1\r\n"), "completed"));
}

TEST_CASE("every intent typed at the shell is kept, in order, including ones that only asked") {
    Shell sh;
    CHECK(has(sh.handle("history"), "no intents"));
    (void)sh.handle("do archive 1");
    (void)sh.handle("do fly 2");
    const auto out = sh.handle("history");
    CHECK(has(out, "archive object#1"));
    CHECK(has(out, "fly object#2"));
    CHECK(out.find("archive") < out.find("fly"));
    CHECK(has(sh.handle("history x"), "no x commands in history"));
}

TEST_CASE("an intent refused while approval is pending is still kept in history") {
    Shell sh;
    (void)sh.handle("do mail 2");
    CHECK(has(sh.handle("do fly 1"), "waiting for approval"));
    CHECK(has(sh.handle("history"), "fly object#1"));
    CHECK(has(sh.handle("approve"), "completed"));  // the pending goal is untouched
}

TEST_CASE("explain shows only the last goal's decisions, not an intent typed while it waited") {
    Shell sh;
    (void)sh.handle("do mail 2");
    CHECK(has(sh.handle("do fly 1"), "waiting for approval"));
    const auto why = sh.handle("explain");
    CHECK(has(why, "mail.send"));
    // Only the mail intent's own recording (step 1); fly never ran, so it was never recorded.
    CHECK(has(why, "memory.record step 1"));
    CHECK_FALSE(has(why, "memory.record step 2"));
}

TEST_CASE("explain shows which Claims the goal was judged on and why") {
    Shell sh;
    CHECK(has(sh.handle("do archive 1"), "completed"));
    const auto why = sh.handle("explain");
    CHECK(has(why, "context:"));
    CHECK(has(why, "claim #1 rank 0 kept"));

    CHECK(has(sh.handle("do archive 2"), "completed"));
    const auto next = sh.handle("explain");
    CHECK(has(next, "claim #2 rank 0 kept"));
    CHECK_FALSE(has(next, "claim #1"));  // only the last goal's view
}

TEST_CASE("reviews lists intents not used for a while, and keep dismisses one (M2.100)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "reviews"));
    CHECK(has(sh.handle("reviews"), "nothing to review"));
    for (int i = 0; i < 7; ++i) {
        REQUIRE(has(sh.handle("do read 1"), "completed"));
    }
    const auto listed = sh.handle("reviews");
    CHECK(has(listed, "1. memory claim#"));
    CHECK(has(listed, "not recalled since 1"));
    CHECK(has(listed, "suggestions only"));
    CHECK(has(sh.handle("keep 1"), "kept item 1"));
    CHECK(has(sh.handle("keep 1"), "run reviews again"));
    CHECK_FALSE(has(sh.handle("reviews"), "since 1\n"));
    CHECK(has(sh.handle("keep 99"), "no item 99"));
    CHECK(has(sh.handle("keep x"), "usage"));
    CHECK(has(sh.handle("reviews now"), "usage"));
}

TEST_CASE("keep refuses a reviews listing made before the clock moved (M2.104)") {
    Shell sh;
    for (int i = 0; i < 7; ++i) {
        REQUIRE(has(sh.handle("do read 1"), "completed"));
    }
    REQUIRE(has(sh.handle("reviews"), "1. memory claim#"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // the system moved on since the listing
    CHECK(has(sh.handle("keep 1"), "out of date"));
    CHECK(has(sh.handle("keep 1"), "out of date"));  // still: only a new listing helps
    REQUIRE(has(sh.handle("reviews"), "1. memory claim#"));
    CHECK(has(sh.handle("keep 1"), "kept item 1"));
}

TEST_CASE("drop <n> forgets a suggested memory record, and only once approved (M2.106a)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "drop <n>"));
    for (int i = 0; i < 7; ++i) {
        REQUIRE(has(sh.handle("do read 1"), "completed"));
    }
    const auto listed = sh.handle("reviews");
    REQUIRE(has(listed, "1. memory claim#"));
    const auto from = listed.find("claim#") + 6;
    const std::string claim = "claim#" + listed.substr(from, listed.find(' ', from) - from);

    const auto shown = sh.handle("drop 1");
    CHECK(has(shown, "forget memory " + claim));
    CHECK(has(shown, "approve"));
    CHECK(has(sh.handle("drop 1"), "waiting for approval"));
    CHECK(has(sh.handle("cancel"), "nothing ran"));
    CHECK(has(sh.handle("reviews"), "1. memory " + claim + " "));  // still there

    REQUIRE(has(sh.handle("drop 1"), "approve"));
    CHECK(has(sh.handle("approve"), "forgot memory " + claim));
    // explain shows the drop's own decisions, not the last read's (review of #676).
    const auto why = sh.handle("explain");
    CHECK(has(why, "drop: forget memory " + claim));
    CHECK(has(why, "memory.forget"));
    CHECK_FALSE(has(why, "object.read"));
    CHECK_FALSE(has(why, "context:"));
    CHECK_FALSE(has(sh.handle("reviews"), claim + " "));
    CHECK(has(sh.handle("audit"), "verified"));

    CHECK(has(sh.handle("drop 99"), "no item 99"));
    CHECK(has(sh.handle("drop x"), "usage"));
}

TEST_CASE("drop, like keep, refuses a reviews listing made before the clock moved (M2.106a)") {
    Shell sh;
    for (int i = 0; i < 7; ++i) {
        REQUIRE(has(sh.handle("do read 1"), "completed"));
    }
    REQUIRE(has(sh.handle("reviews"), "1. memory claim#"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    CHECK(has(sh.handle("drop 1"), "out of date"));  // as keep: decide on what stands now
}

TEST_CASE("snooze <n> <ticks> hides a suggestion until then, and reviews lists it meanwhile (M2.112)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "snooze <n> <ticks>"));
    for (int i = 0; i < 7; ++i) {
        REQUIRE(has(sh.handle("do read 1"), "completed"));
    }
    const auto listed = sh.handle("reviews");
    REQUIRE(has(listed, "1. memory claim#"));
    const auto from = listed.find("claim#");
    const std::string claim = listed.substr(from, listed.find(' ', from) - from);

    const auto snoozed = sh.handle("snooze 1 2");
    CHECK(has(snoozed, "snoozed item 1 until tick"));
    const auto during = sh.handle("reviews");
    CHECK_FALSE(has(during, "1. memory " + claim + " "));
    CHECK(has(during, "snoozed: memory " + claim + " "));

    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    const auto after = sh.handle("reviews");
    CHECK(has(after, "memory " + claim + " not recalled"));  // suggested again
    CHECK_FALSE(has(after, "snoozed:"));

    CHECK(has(sh.handle("snooze 1"), "usage"));
    CHECK(has(sh.handle("snooze 1 0"), "usage"));
}

TEST_CASE("share and scope make grants and scopes that reviews suggests once unused (M2.111)") {
    Shell sh;
    const auto help = sh.handle("help");
    CHECK(has(help, "share <claim> <principal>"));
    CHECK(has(help, "scope <name>"));
    CHECK(has(sh.handle("share 1 7"), "refused"));  // nothing recorded yet
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    CHECK(has(sh.handle("share 1 1"), "yourself"));
    CHECK(has(sh.handle("share 1 7"), "shared memory claim#1 with principal#7"));
    CHECK(has(sh.handle("scope project notes"), "created knowledge scope#"));
    CHECK(has(sh.handle("reviews"), "nothing to review"));  // both are new
    for (int i = 0; i < 6; ++i) {
        REQUIRE(has(sh.handle("do read 2"), "completed"));
    }
    const auto listed = sh.handle("reviews");
    CHECK(has(listed, "grant of space#1000 to principal#7 not used since 1"));
    CHECK(has(listed, "knowledge scope#2001 not used since 1"));
    CHECK(has(sh.handle("audit"), "verified"));

    CHECK(has(sh.handle("share 1"), "usage"));
    CHECK(has(sh.handle("share x 7"), "usage"));
    CHECK(has(sh.handle("share 99 7"), "refused"));
    CHECK(has(sh.handle("scope"), "usage"));
}

TEST_CASE("drop <n> also stops an unused grant and closes an unused scope, once approved (M2.106b)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("scope project notes"), "created knowledge scope#2001"));
    for (int i = 0; i < 6; ++i) {
        REQUIRE(has(sh.handle("do read 2"), "completed"));
    }
    auto listed = sh.handle("reviews");
    REQUIRE(has(listed, "1. grant of space#1000 to principal#7"));
    REQUIRE(has(listed, "2. knowledge scope#2001"));

    const auto unshare = sh.handle("drop 1");
    CHECK(has(unshare, "stop sharing space#1000 with principal#7: claim#1"));
    CHECK(has(unshare, "approve"));
    CHECK(has(sh.handle("cancel"), "nothing ran"));
    CHECK(has(sh.handle("reviews"), "1. grant of space#1000 to principal#7"));
    REQUIRE(has(sh.handle("drop 1"), "approve"));
    CHECK(has(sh.handle("approve"), "stopped sharing space#1000 with principal#7"));
    CHECK(has(sh.handle("explain"), "drop: stop sharing space#1000 with principal#7"));

    listed = sh.handle("reviews");
    CHECK_FALSE(has(listed, "grant of"));
    REQUIRE(has(listed, "1. knowledge scope#2001"));
    const auto close = sh.handle("drop 1");
    CHECK(has(close, "close knowledge scope#2001"));
    CHECK(has(close, "cannot be undone"));
    CHECK(has(sh.handle("approve"), "closed knowledge scope#2001"));
    CHECK_FALSE(has(sh.handle("reviews"), "scope#2001"));
    CHECK(has(sh.handle("audit"), "verified"));
}

TEST_CASE("snooze refuses a duration past the clock's range and leaves the item suggested (review of #679)") {
    Shell sh;
    for (int i = 0; i < 7; ++i) {
        REQUIRE(has(sh.handle("do read 1"), "completed"));
    }
    REQUIRE(has(sh.handle("reviews"), "1. memory claim#"));
    // The largest Instant would wrap to a deadline already past; one more does not even parse.
    CHECK(has(sh.handle("snooze 1 18446744073709551615"), "nothing changed"));
    CHECK(has(sh.handle("snooze 1 18446744073709551616"), "usage"));
    CHECK(has(sh.handle("snooze 1 -1"), "usage"));
    const auto still = sh.handle("reviews");
    CHECK(has(still, "1. memory claim#"));
    CHECK_FALSE(has(still, "snoozed:"));
    // The longest representable snooze is taken.
    CHECK(has(sh.handle("snooze 1 18446744073709551608"), "until tick 18446744073709551615"));
    CHECK(has(sh.handle("reviews"), "back at tick 18446744073709551615"));
}

TEST_CASE("reviews starts with what the sweep did across all reviews (M2.115)") {
    Shell sh;
    CHECK(has(sh.handle("reviews"), "sweep at tick 0: 0 new, 0 lapsed, 0 back from snooze; 0 suggested, 0 kept"));
    for (int i = 0; i < 7; ++i) {
        REQUIRE(has(sh.handle("do read 1"), "completed"));
    }
    CHECK(has(sh.handle("reviews"), "sweep at tick 7: 2 new, 0 lapsed, 0 back from snooze; 2 suggested, 0 kept"));
    REQUIRE(has(sh.handle("keep 1"), "kept item 1"));
    REQUIRE(has(sh.handle("snooze 2 1"), "snoozed item 2"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // claim#2 back from snooze, claim#3 newly idle
    CHECK(has(sh.handle("reviews"),
              "sweep at tick 8: 2 new, 0 lapsed, 1 back from snooze; 2 suggested, 1 kept, 0 snoozed"));
}

TEST_CASE("kept lists what the user kept or snoozed, and reconsider takes one back (M2.116)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "reconsider <n>"));
    CHECK(has(sh.handle("kept"), "nothing kept"));
    for (int i = 0; i < 7; ++i) {
        REQUIRE(has(sh.handle("do read 1"), "completed"));
    }
    REQUIRE(has(sh.handle("reviews"), "2. memory claim#2"));
    REQUIRE(has(sh.handle("keep 1"), "kept item 1"));
    REQUIRE(has(sh.handle("snooze 2 5"), "snoozed item 2"));
    const auto kept = sh.handle("kept");
    CHECK(has(kept, "1. memory claim#1 not recalled since 1\n"));
    CHECK(has(kept, "2. memory claim#2 not recalled since 2, snoozed until tick 12\n"));

    CHECK(has(sh.handle("reconsider 1"), "reconsidered item 1"));
    CHECK(has(sh.handle("reconsider 1"), "run kept again"));                     // the listing still names it
    CHECK(has(sh.handle("reviews"), "1. memory claim#1 not recalled since 1"));  // suggested again
    REQUIRE(has(sh.handle("kept"), "1. memory claim#2"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    CHECK(has(sh.handle("reconsider 1"), "out of date"));
    CHECK(has(sh.handle("reconsider 9"), "no item 9"));
    CHECK(has(sh.handle("reconsider x"), "usage"));
}

TEST_CASE("note writes into a scope and ask reads it, and both keep the scope in use (M2.117)") {
    Shell sh;
    const auto help = sh.handle("help");
    CHECK(has(help, "note <scope> <text>"));
    CHECK(has(help, "ask <scope>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("scope project notes"), "created knowledge scope#2001"));
    for (int i = 0; i < 4; ++i) {
        REQUIRE(has(sh.handle("do read 2"), "completed"));
    }
    CHECK(has(sh.handle("note 2001 ship the draft friday"), "noted in knowledge scope#2001"));
    for (int i = 0; i < 3; ++i) {
        REQUIRE(has(sh.handle("do read 2"), "completed"));
    }
    CHECK_FALSE(has(sh.handle("reviews"), "scope#2001"));  // written at tick 5: in use
    const auto asked = sh.handle("ask 2001");
    CHECK(has(asked, "scope.name: project notes"));
    CHECK(has(asked, "note: ship the draft friday"));
    for (int i = 0; i < 4; ++i) {
        REQUIRE(has(sh.handle("do read 2"), "completed"));
    }
    CHECK_FALSE(has(sh.handle("reviews"), "scope#2001"));  // read at tick 8: still in use
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    CHECK(has(sh.handle("reviews"), "knowledge scope#2001 not used since 8"));

    CHECK(has(sh.handle("note 2001"), "usage"));
    CHECK(has(sh.handle("note 9999 hello"), "refused"));
    CHECK(has(sh.handle("ask 9999"), "refused"));
    CHECK(has(sh.handle("ask"), "usage"));
}

TEST_CASE("unshare drops one grant and shares lists the user's grants (M2.120)") {
    Shell sh;
    const auto help = sh.handle("help");
    CHECK(has(help, "unshare <claim> <principal>"));
    CHECK(has(help, "shares"));
    CHECK(has(sh.handle("shares"), "nothing shared"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    auto listed = sh.handle("shares");
    CHECK(has(listed, "claim#1 with principal#7, granted at tick 2, never recalled\n"));
    CHECK(has(listed, "claim#2 with principal#7, granted at tick 2, never recalled\n"));
    CHECK(has(listed, "claim#2 with principal#8, granted at tick 2, never recalled\n"));

    CHECK(has(sh.handle("unshare 2 7"), "stopped sharing memory claim#2 with principal#7"));
    listed = sh.handle("shares");
    CHECK_FALSE(has(listed, "claim#2 with principal#7"));
    CHECK(has(listed, "claim#1 with principal#7"));
    CHECK(has(listed, "claim#2 with principal#8"));
    CHECK(has(sh.handle("unshare 2 7"), "nothing changed"));  // nothing left to drop
    CHECK(has(sh.handle("unshare 2 x"), "usage"));
    CHECK(has(sh.handle("audit"), "verified"));
}

TEST_CASE("keep and snooze refuse a suggestion changed at the same tick, e.g. a grant made again (review of #680)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    for (int i = 0; i < 6; ++i) {
        REQUIRE(has(sh.handle("do read 2"), "completed"));
    }
    REQUIRE(has(sh.handle("reviews"), "1. grant of space#1000 to principal#7 not used since 1"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));  // granted again at tick 7: no longer idle
    CHECK(has(sh.handle("keep 1"), "changed since the reviews listing"));
    CHECK(has(sh.handle("snooze 1 5"), "changed since the reviews listing"));
    CHECK(has(sh.handle("drop 1"), "changed since the reviews listing"));
    CHECK_FALSE(has(sh.handle("reviews"), "principal#7"));
}

TEST_CASE("reconsider refuses a keep that lapsed at the same tick (review of #684)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    for (int i = 0; i < 6; ++i) {
        REQUIRE(has(sh.handle("do read 2"), "completed"));
    }
    REQUIRE(has(sh.handle("reviews"), "1. grant of space#1000 to principal#7"));
    REQUIRE(has(sh.handle("keep 1"), "kept item 1"));
    REQUIRE(has(sh.handle("kept"), "1. grant of space#1000 to principal#7"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));  // granted again: the keep lapses
    CHECK(has(sh.handle("reconsider 1"), "changed since the kept listing"));
    CHECK(has(sh.handle("kept"), "nothing kept"));
}

TEST_CASE("explain shows the Steps of share, unshare, scope and note, not the last goal's (M2.121)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    auto why = sh.handle("explain");
    CHECK(has(why, "share: memory claim#1 with principal#7"));
    CHECK(has(why, "memory.share"));
    CHECK_FALSE(has(why, "object.read"));
    CHECK_FALSE(has(why, "context:"));

    REQUIRE(has(sh.handle("unshare 1 7"), "stopped sharing"));
    why = sh.handle("explain");
    CHECK(has(why, "unshare: memory claim#1 from principal#7"));
    CHECK(has(why, "memory.unshare"));
    CHECK_FALSE(has(why, "memory.share "));

    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    why = sh.handle("explain");
    CHECK(has(why, "scope: create knowledge scope \"plans\""));
    CHECK(has(why, "knowledge.create_scope"));
    CHECK(has(why, "knowledge.assert"));

    REQUIRE(has(sh.handle("note 2001 call the bank"), "noted"));
    why = sh.handle("explain");
    CHECK(has(why, "note: in knowledge scope#2001"));
    CHECK(has(why, "knowledge.assert"));
    CHECK_FALSE(has(why, "knowledge.create_scope"));
}

TEST_CASE("forget <claim> forgets one of the user's records, shown first and only once approved (M2.122)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "forget <claim>"));
    CHECK(has(sh.handle("forget 1"), "no memory claim#1"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    const auto shown = sh.handle("forget 1");
    CHECK(has(shown, "forget memory claim#1"));
    CHECK(has(shown, "cannot be undone"));
    CHECK(has(sh.handle("forget 2"), "waiting for approval"));
    CHECK(has(sh.handle("do read 1"), "waiting for approval"));
    CHECK(has(sh.handle("cancel"), "nothing ran"));
    REQUIRE(has(sh.handle("forget 1"), "approve"));
    CHECK(has(sh.handle("approve"), "forgot memory claim#1"));
    const auto why = sh.handle("explain");
    CHECK(has(why, "forget: memory claim#1"));
    CHECK(has(why, "memory.forget"));
    CHECK(has(why, "approved by principal 1"));
    CHECK(has(sh.handle("forget 1"), "no memory claim#1"));
    CHECK(has(sh.handle("forget x"), "usage"));
    CHECK(has(sh.handle("audit"), "verified"));
}

TEST_CASE("close <scope> closes a scope tree, shown first and only once approved (M2.123)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "close <scope>"));
    CHECK(has(sh.handle("close 2001"), "refused"));
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("note 2001 call the bank"), "noted"));
    const auto shown = sh.handle("close 2001");
    CHECK(has(shown, "close knowledge scope#2001, retracting 2 claim(s)"));
    CHECK(has(shown, "cannot be undone"));
    CHECK(has(sh.handle("forget 1"), "waiting for approval"));
    CHECK(has(sh.handle("cancel"), "nothing ran"));
    CHECK(has(sh.handle("ask 2001"), "call the bank"));  // still open

    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("note 2001 one more"), "noted"));  // the scope changed since it was shown
    CHECK(has(sh.handle("approve"), "changed"));
    REQUIRE(has(sh.handle("close 2001"), "retracting 3 claim(s)"));
    CHECK(has(sh.handle("approve"), "closed knowledge scope#2001"));
    const auto why = sh.handle("explain");
    CHECK(has(why, "close: knowledge scope#2001"));
    CHECK(has(why, "knowledge.close_scope"));
    CHECK(has(sh.handle("ask 2001"), "refused"));
    CHECK(has(sh.handle("close"), "usage"));
    CHECK(has(sh.handle("audit"), "verified"));
}

TEST_CASE("a goal approved after typed commands ran while it waited explains its own decisions only (M2.121)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do mail 2"), "approval"));
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("note 2001 call the bank"), "noted"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("unshare 1 7"), "stopped sharing"));
    REQUIRE(has(sh.handle("approve"), "completed"));
    const auto why = sh.handle("explain");
    CHECK(has(why, "NeedsApproval"));
    CHECK(has(why, "Approved"));
    CHECK(has(why, "mail.send"));
    CHECK_FALSE(has(why, "scope:"));
    CHECK_FALSE(has(why, "unshare:"));
    CHECK_FALSE(has(why, "knowledge."));
    CHECK_FALSE(has(why, "memory.share"));
    CHECK_FALSE(has(why, "memory.unshare"));
}

TEST_CASE("scopes lists each scope's name, believed Claims and last use, and listing is not use (M2.124)") {
    Shell sh;
    CHECK(has(sh.handle("scopes"), "no knowledge scopes"));
    CHECK(has(sh.handle("scopes x y"), "usage: scopes"));
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("scope trips"), "created knowledge scope#2002"));
    REQUIRE(has(sh.handle("note 2001 call the bank"), "noted"));
    const auto listed = sh.handle("scopes");
    CHECK(has(listed, "scope#2001 \"plans\": 2 claims, last used at tick"));
    CHECK(has(listed, "scope#2002 \"trips\": 1 claim, last used at tick"));
    CHECK(has(sh.handle("help"), "scopes"));

    // A later listing does not count as a read: last use stays where the note left it.
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // moves the clock
    CHECK(sh.handle("scopes") == listed);
    REQUIRE(has(sh.handle("ask 2002"), "scope.name"));  // a real read is use
    CHECK(sh.handle("scopes") != listed);
}

TEST_CASE("scopes <scope> lists that scope and its subtree only (M2.139)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("scope trips under plans"), "created knowledge scope#2002"));
    REQUIRE(has(sh.handle("scope summer under trips"), "created knowledge scope#2003"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2004"));
    CHECK(has(sh.handle("help"), "scopes [<scope>]"));
    auto listed = sh.handle("scopes trips");
    CHECK(listed.starts_with("  scope#2002 \"trips\": 1 claim"));  // the scope itself, at the top
    CHECK(has(listed, "\n    scope#2003 \"summer\": 1 claim"));    // one level below it
    CHECK_FALSE(has(listed, "scope#2001"));
    CHECK_FALSE(has(listed, "scope#2004"));
    listed = sh.handle("scopes 2001");
    CHECK(has(listed, "scope#2002"));
    CHECK(has(listed, "scope#2003"));
    CHECK_FALSE(has(listed, "scope#2004"));
    CHECK(has(sh.handle("scopes nothing"), "no knowledge scope is named"));
    CHECK(has(sh.handle("scopes 9999"), "no knowledge scope#9999"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed knowledge scope#2004"));
    CHECK(has(sh.handle("scopes chores"), "knowledge scope#2004 \"chores\" is closed"));
}

TEST_CASE("ask <scope> <predicate> lists only the believed Claims with that predicate (M2.140)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("note plans call the bank"), "noted"));
    REQUIRE(has(sh.handle("note plans pay rent"), "noted"));
    CHECK(has(sh.handle("help"), "ask <scope> [<predicate>] [since <tick>]"));
    const auto notes = sh.handle("ask plans note");
    CHECK(has(notes, "note: call the bank"));
    CHECK(has(notes, "note: pay rent"));
    CHECK_FALSE(has(notes, "scope.name"));
    const auto named = sh.handle("ask plans scope.name");
    CHECK(has(named, "scope.name: plans"));
    CHECK_FALSE(has(named, "note:"));
    CHECK(has(sh.handle("ask plans colour"), "holds nothing believed now with predicate \"colour\""));
    CHECK(has(sh.handle("ask plans note extra"), "usage: ask <scope> [<predicate>] [since <tick>]"));
}

TEST_CASE("shares shows when each grant was last recalled by the principal it was shared with (M2.141)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    REQUIRE(has(sh.handle("do read 3"), "completed"));  // moves the clock to tick 3
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77});
    const auto listed = sh.handle("shares");
    CHECK(has(listed, "claim#1 with principal#7, granted at tick 2, last recalled at tick 3\n"));
    CHECK(has(listed, "claim#2 with principal#8, granted at tick 2, never recalled\n"));
}

TEST_CASE("history keeps a bounded record of typed commands and says how many it let go (M2.142)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));
    constexpr std::size_t kNotes = 300;
    for (std::size_t i = 0; i < kNotes; ++i) {
        REQUIRE(has(sh.handle("note plans item " + std::to_string(i)), "noted"));
    }
    const auto listed = sh.handle("history");
    const auto typed = listed.substr(listed.find("typed commands:"));
    std::size_t shown = 0;
    for (auto at = typed.find("note: in"); at != std::string::npos; at = typed.find("note: in", at + 1)) {
        ++shown;
    }
    // Only named commands take a slot (M2.467): the last kMaxTyped notes are kept.
    CHECK(shown == Shell::kMaxTyped);
    const std::string dropped = std::to_string(kNotes + 1 - shown);  // the scope's creation too
    CHECK(has(typed, "(" + dropped + " earlier typed commands not kept; audit has them)"));
    CHECK_FALSE(has(typed, "scope: create"));    // the oldest went first
    CHECK(has(sh.handle("audit"), "verified"));  // the audit log keeps every record
}

TEST_CASE("shares <principal> lists only the grants to that principal (M2.143)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares [<principal>]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    const auto seven = sh.handle("shares 7");
    CHECK(has(seven, "claim#1 with principal#7, granted at tick 2, never recalled\n"));
    CHECK_FALSE(has(seven, "principal#8"));
    CHECK(has(sh.handle("shares 9"), "nothing shared with principal#9"));
    CHECK(has(sh.handle("shares x"), "usage: shares [<principal> | by use | since <tick> | expiring before <tick>]"));
    CHECK(has(sh.handle("shares 7 8"), "usage"));
}

TEST_CASE("why <memory claim> explains one of the user's Memory records (M2.144)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // memory claim#1
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    const auto promoted = sh.handle("promote 1 plans");
    const auto from = promoted.find("as claim#") + 9;
    const std::string copy = promoted.substr(from, promoted.find('\n') - from);
    const auto told = sh.handle("why 1");
    CHECK(has(told, "memory claim#1 intent: read"));
    CHECK(has(told, "recorded at tick"));
    CHECK(has(told, "cites nothing"));
    CHECK(has(told, "no record cites it"));
    CHECK(has(told, "shared with principal#7\n"));
    CHECK(has(told, "promoted into knowledge as claim#" + copy));
    CHECK(has(sh.handle("why 99"), "no knowledge claim#99 you can read, and no memory claim#99 in your space"));
    CHECK(sh.handle("why 1") == told);  // read-only: asking again changes nothing
}

TEST_CASE("retractions <scope> lists what was retracted there, newest first, and why (M2.145)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions <scope> [tree] [all]"));
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    CHECK(has(sh.handle("retractions plans"), "nothing was retracted in knowledge scope#2001"));
    std::vector<std::string> notes;
    for (int i = 0; i < 12; ++i) {
        const auto out = sh.handle("note plans item" + std::to_string(i));
        const auto from = out.find("claim#") + 6;
        notes.push_back(out.substr(from, out.find_first_not_of("0123456789", from) - from));
    }
    for (const auto& n : notes) {
        REQUIRE(has(sh.handle("retract " + n), "retracted"));
    }
    const auto listed = sh.handle("retractions plans");
    CHECK(has(listed, "claim#" + notes[11] + " note: item11, retracted by you"));
    CHECK(listed.find("item11") < listed.find("item10"));  // newest first
    CHECK_FALSE(has(listed, "item1,"));                    // the two oldest are not shown
    CHECK(has(listed, "(2 earlier; retractions 2001 all lists every one)"));
    const auto every = sh.handle("retractions 2001 all");
    CHECK(has(every, "item0, retracted by you"));
    CHECK_FALSE(has(every, "earlier"));
    CHECK(has(sh.handle("retractions plans some"), "usage: retractions <scope> [tree] [all]"));
    CHECK(has(sh.handle("retractions nothing"), "no knowledge scope is named"));
}

TEST_CASE("history <n> shows only the last n typed commands (M2.146)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history [<n>]"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("note plans one"), "noted"));
    REQUIRE(has(sh.handle("rename plans trips"), "renamed"));
    const auto last = sh.handle("history 2");
    CHECK(has(last, "note: in knowledge scope#2001"));
    CHECK(has(last, "rename: knowledge scope#2001"));
    CHECK_FALSE(has(last, "scope: create"));
    CHECK(has(last, "(1 earlier typed command not shown; history lists them)"));
    const auto all = sh.handle("history 5");
    CHECK(has(all, "scope: create"));
    CHECK_FALSE(has(all, "not shown"));
    CHECK(sh.handle("history 3") == sh.handle("history"));  // exactly all of them
    CHECK(has(sh.handle("history 0"), "usage: history [<n> | <command>]"));
    CHECK(has(sh.handle("history x"), "no x commands in history"));
}

TEST_CASE("unshare all <principal> ends every grant to them in one approval (M2.147)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "unshare all <principal>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    CHECK(has(sh.handle("unshare all 9"), "nothing shared with principal#9"));
    const auto shown = sh.handle("unshare all 7");
    CHECK(has(shown, "stop sharing with principal#7"));
    CHECK(has(shown, "memory claim#1"));
    CHECK(has(shown, "memory claim#2"));
    CHECK(has(shown, "approve"));
    CHECK(has(sh.handle("forget 1"), "waiting for approval"));  // one thing waits at a time
    CHECK(has(sh.handle("cancel"), "unshare cancelled; nothing ran"));
    CHECK(has(sh.handle("shares 7"), "claim#1 with principal#7"));

    // A grant made while it waits is not what the user approved: nothing runs.
    REQUIRE(has(sh.handle("do read 3"), "completed"));
    REQUIRE(has(sh.handle("unshare all 7"), "approve"));
    REQUIRE(has(sh.handle("share 3 7"), "shared"));
    CHECK(has(sh.handle("approve"), "changed since you saw it; nothing ran"));
    CHECK(has(sh.handle("shares 7"), "claim#3 with principal#7"));

    REQUIRE(has(sh.handle("unshare all 7"), "approve"));
    CHECK(has(sh.handle("approve"), "approved; stopped sharing with principal#7"));
    CHECK(has(sh.handle("shares 7"), "nothing shared with principal#7"));
    CHECK(has(sh.handle("shares 8"), "claim#2 with principal#8"));  // other principals keep theirs
    CHECK(has(sh.handle("explain"), "memory.unshare"));
    CHECK(has(sh.handle("history"), "unshare all: with principal#7:"));
    CHECK(has(sh.handle("unshare all x"), "usage: unshare all <principal id>"));
    CHECK(has(sh.handle("audit"), "verified"));
}

TEST_CASE("records lists the user's Memory records without recalling them (M2.148)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records"));
    CHECK(has(sh.handle("records"), "no memory records"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 1 8"), "shared"));
    const auto listed = sh.handle("records");
    CHECK(has(listed, "claim#1 "));
    CHECK(has(listed, ", shared with 2 principals, last recalled at tick 1\n"));
    CHECK(has(listed, "claim#2 "));
    CHECK(has(listed, ", not shared, last recalled at tick 2\n"));
    CHECK(has(listed, "recorded at tick"));
    CHECK(has(sh.handle("records x y"), "usage"));
}

TEST_CASE("recall <claim> reads a record as a use, so it leaves the Retention review (M2.149)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "recall <claim>"));
    for (int i = 0; i < 7; ++i) {
        REQUIRE(has(sh.handle("do read 1"), "completed"));
    }
    const auto listed = sh.handle("reviews");
    REQUIRE(has(listed, "1. memory claim#"));
    const auto from = listed.find("claim#") + 6;
    const std::string claim = listed.substr(from, listed.find(' ', from) - from);
    CHECK(has(sh.handle("records"), "claim#" + claim));  // listing is not use
    CHECK(has(sh.handle("reviews"), "memory claim#" + claim + " not recalled"));
    CHECK(has(sh.handle("recall " + claim), "claim#" + claim + " intent: read (recalled at tick"));
    CHECK_FALSE(has(sh.handle("reviews"), "memory claim#" + claim + " not recalled"));
    CHECK(has(sh.handle("recall 99"), "no memory claim#99 you can recall"));
    CHECK(has(sh.handle("recall"), "usage: recall <memory claim id>"));
}

TEST_CASE("share <claim> <principal> until <tick> grants until that tick (M2.150)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "share <claim> <principal> [until <tick>]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // now tick 1
    CHECK(has(sh.handle("share 1 7 until 1"), "tick 1 is not after now (tick 1)"));
    CHECK(has(sh.handle("share 1 7 until 9"), "shared memory claim#1 with principal#7 until tick 9"));
    CHECK(has(sh.handle("shares 7"), "claim#1 with principal#7, granted at tick 1, until tick 9, never recalled\n"));
    CHECK(has(sh.handle("explain"), "memory.share"));
    CHECK(has(sh.handle("share 1 7 until x"), "usage: share <memory claim id> <principal id> [until <tick>]"));
    CHECK(has(sh.handle("share 1 8"), "shared memory claim#1 with principal#8\n"));  // open-ended as before
    CHECK_FALSE(has(sh.handle("shares 8"), "until"));
    for (int i = 0; i < 9; ++i) {
        REQUIRE(has(sh.handle("do read 2"), "completed"));  // past tick 9
    }
    CHECK(has(sh.handle("shares 7"), "nothing shared with principal#7"));  // the grant lapsed
}

TEST_CASE("usage shows memory against its quota and each scope against its limit (M2.151)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "usage "));
    CHECK(has(sh.handle("usage"), "memory: 0 records, 0 bytes, no quota"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("scope plans limit 3"), "created"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("note plans call the bank"), "noted"));
    const auto used = sh.handle("usage");
    CHECK(has(used, "memory: 1 record, "));
    CHECK_FALSE(has(used, "memory: 1 record, 0 bytes"));
    CHECK(has(used, "scope#2001 \"plans\": 2 of 3 claims allowed"));
    CHECK(has(used, "scope#2002 \"trips\": 1 claim, no limit"));
    CHECK(has(sh.handle("usage now"), "usage: usage (no arguments)"));
}

TEST_CASE("remember <text> keeps a note in the user's memory (M2.152)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "remember <text>"));
    CHECK(has(sh.handle("remember"), "usage: remember <text>"));
    const auto kept = sh.handle("remember call the dentist");
    REQUIRE(has(kept, "remembered as memory claim#"));
    const auto from = kept.find("claim#") + 6;
    const std::string id = kept.substr(from, kept.find('\n') - from);
    CHECK(has(sh.handle("records"), "claim#" + id + " note, recorded at tick"));
    CHECK(has(sh.handle("recall " + id), "note: call the dentist"));
    CHECK(has(sh.handle("explain"), "memory.record"));
    CHECK(has(sh.handle("history"), "remember: a note in your memory:"));
    REQUIRE(has(sh.handle("forget " + id), "approve"));
    CHECK(has(sh.handle("approve"), "forgot memory claim#" + id));
    CHECK(has(sh.handle("records"), "no memory records"));
    CHECK(has(sh.handle("audit"), "verified"));
}

TEST_CASE("records <kind> lists only the user's records of that kind (M2.153)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records [<kind>]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("remember call the dentist"), "remembered"));
    const auto notes = sh.handle("records note");
    CHECK(has(notes, " note, recorded at tick"));
    CHECK_FALSE(has(notes, " intent, "));
    const auto intents = sh.handle("records intent");
    CHECK(has(intents, "claim#1 intent, "));
    CHECK_FALSE(has(intents, " note, "));
    CHECK(has(sh.handle("records photo"), "no memory records of kind \"photo\""));
}

TEST_CASE("remember refuses an exact duplicate of a kept note (M2.154)") {
    Shell sh;
    const auto kept = sh.handle("remember call the dentist");
    REQUIRE(has(kept, "remembered as memory claim#"));
    const auto from = kept.find("claim#") + 6;
    const std::string id = kept.substr(from, kept.find('\n') - from);
    CHECK(has(sh.handle("remember call the dentist"), "already remembered as memory claim#" + id));
    CHECK(has(sh.handle("remember call the bank"), "remembered as memory claim#"));  // different text
    const auto listed = sh.handle("records note");
    CHECK(std::count(listed.begin(), listed.end(), '\n') == 2);
    REQUIRE(has(sh.handle("forget " + id), "approve"));
    REQUIRE(has(sh.handle("approve"), "forgot"));
    CHECK_FALSE(has(sh.handle("remember call the dentist"), "already"));  // forgotten: kept anew
}

TEST_CASE("find <word> lists the user's records mentioning it, as a recall (M2.155)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "find <word>"));
    REQUIRE(has(sh.handle("remember call the Dentist on Monday"), "remembered"));
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));
    const auto found = sh.handle("find dentist");  // case does not matter
    CHECK(has(found, "note: call the Dentist on Monday"));
    CHECK_FALSE(has(found, "pay rent"));
    CHECK(has(found, "these count as used"));
    CHECK(has(sh.handle("find holiday"), "no memory record or knowledge note mentions \"holiday\""));
    CHECK(has(sh.handle("find"), "usage: find <word>"));
}

TEST_CASE("find <word> counts only the records it returns as used (M2.155)") {
    Shell sh;
    for (int i = 0; i < 7; ++i) {
        REQUIRE(has(sh.handle("do read " + std::to_string(1 + (i % 2))), "completed"));
    }
    const auto listed = sh.handle("reviews");
    REQUIRE(has(listed, "memory claim#1 not recalled"));
    REQUIRE(has(listed, "memory claim#2 not recalled"));
    REQUIRE(has(sh.handle("remember read the report"), "remembered"));
    CHECK(has(sh.handle("find report"), "note: read the report"));  // not the intents, whose object is "read"
    const auto after = sh.handle("reviews");
    CHECK(has(after, "memory claim#1 not recalled"));  // not returned, so not used
}

TEST_CASE("export prints every record of the user's, as an audited Step (M2.156)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "export "));
    CHECK(has(sh.handle("export"), "exported 0 records"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));
    REQUIRE(has(sh.handle("share 1 7 until 50"), "shared"));
    const auto out = sh.handle("export");
    CHECK(has(out, "exported 2 records"));
    CHECK(has(out, "claim#1 intent intent: \"read\", shared with principal#7 until tick 50\n"));
    CHECK(has(out, " note note: \"pay rent\"\n"));
    CHECK(has(sh.handle("explain"), "memory.export"));
    CHECK(has(sh.handle("history"), "export: your memory:"));
    CHECK(has(sh.handle("export now please"), "usage"));
    CHECK(has(sh.handle("audit"), "verified"));
}

TEST_CASE("kinds lists the kinds of record the user holds, with their rules (M2.157)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds "));
    CHECK(has(sh.handle("kinds"), "no memory records, so no kinds in use"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));
    const auto listed = sh.handle("kinds");
    CHECK(has(listed, "  intent: 2 records, 160 bytes, last recalled at tick 2, no declared rules\n"));
    CHECK(has(listed, "  note: 1 record, 80 bytes, never recalled, no declared rules\n"));
    CHECK(has(sh.handle("kinds x"), "usage"));
}

TEST_CASE("kinds empty lists the declared memory kinds that hold no live record (M2.245)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds empty"));
    CHECK(has(sh.handle("kinds empty"), "every declared memory kind holds a record"));
    REQUIRE(has(sh.handle("declare task max 90"), "declared memory kind \"task\""));
    REQUIRE(has(sh.handle("declare note max 80"), "declared memory kind \"note\""));
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));
    const auto out = sh.handle("kinds empty");
    CHECK(has(out, "  task\n"));
    CHECK_FALSE(has(out, "note"));  // holds a record
    CHECK(has(out, "  intent\n"));  // declared with the first declare, so `do` still works; no intent yet
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    CHECK_FALSE(has(sh.handle("kinds empty"), "intent"));
}

TEST_CASE("kinds empty by age since <tick> counts only records from a tick on (M2.311)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds empty by age since <tick>"));
    REQUIRE(has(sh.handle("declare zebra max 90"), "declared memory kind \"zebra\""));  // tick 0, with intent
    REQUIRE(has(sh.handle("declare note max 80"), "declared memory kind \"note\""));
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));  // a note at tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));           // an intent at tick 1
    CHECK(sh.handle("kinds empty by age since 1") == "  note, declared at tick 0\n  zebra, declared at tick 0\n");
    CHECK(sh.handle("kinds empty by age since 0") == "  zebra, declared at tick 0\n");
    CHECK(has(sh.handle("kinds empty by age since x"), "usage: kinds"));
}

TEST_CASE("kinds empty count since <tick> counts declared kinds with no record from a tick on (M2.320)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds empty count [since <tick>]"));
    REQUIRE(has(sh.handle("declare task max 90"), "declared memory kind \"task\""));  // with intent
    REQUIRE(has(sh.handle("declare note max 80"), "declared memory kind \"note\""));
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));  // a note at tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));           // an intent at tick 1
    CHECK(sh.handle("kinds empty count") == "1 declared memory kind holds no live record\n");
    CHECK(sh.handle("kinds empty count since 1") == "2 declared memory kinds hold no live record\n");
    CHECK(has(sh.handle("kinds empty count since x"), "usage: kinds"));
}

TEST_CASE("kinds count by use <kind> since <tick> counts only that kind's records from a tick on (M2.389)") {
    Shell sh;
    const auto a = sh.handle("remember a");             // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    const auto b = sh.handle("remember b");
    REQUIRE(has(sh.handle("remember c"), "remembered"));
    for (const auto& r : {a, b}) {
        REQUIRE(
            has(sh.handle("recall " + r.substr(r.find("claim#") + 6, r.find('\n') - r.find("claim#") - 6)), "claim#"));
    }
    CHECK(sh.handle("kinds count by use note since 1") ==
          "kind note recorded since tick 1: 1 of 2 live records recalled\n");
    CHECK(has(sh.handle("kinds count by use note since x"), "usage: kinds count"));
}

TEST_CASE("kinds count by use by records is the same command in the other order (M2.409)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds count by use by records [since <tick>] [unused]"));
    REQUIRE(has(sh.handle("remember a"), "remembered"));
    REQUIRE(has(sh.handle("declare plans"), "declared"));
    CHECK(sh.handle("kinds count by use by records") == "3 kinds: intent 0 of 0, note 0 of 1, plans 0 of 0\n");
    CHECK(sh.handle("kinds count by use by records since 0") == sh.handle("kinds count by records by use since 0"));
}

TEST_CASE("kinds count by records by use since <tick> counts only records from a tick on (M2.406)") {
    Shell sh;
    const auto a = sh.handle("remember a");             // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1; the goal recalls its intent
    const auto b = sh.handle("remember b");
    REQUIRE(has(sh.handle("recall " + a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6)), "claim#"));
    CHECK(sh.handle("kinds count by records by use since 1") == "2 kinds: intent 1 of 1, note 0 of 1\n");
    CHECK(has(sh.handle("kinds count by records by use since x"), "usage: kinds count"));
}

TEST_CASE("kinds count by records by use prints each kind's recalled-of-live counts in one line (M2.401)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds count by records by use [since <tick>] [unused]"));
    const auto a = sh.handle("remember a");
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    REQUIRE(has(sh.handle("declare plans"), "declared"));
    REQUIRE(has(sh.handle("recall " + a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6)), "claim#"));
    CHECK(sh.handle("kinds count by records by use") == "3 kinds: intent 0 of 0, note 1 of 2, plans 0 of 0\n");
}

TEST_CASE("kinds count by use <kind> prints one kind's recalled and live record counts (M2.388)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds count by use <kind> [since <tick>] [unused]"));
    const auto a = sh.handle("remember a");
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    REQUIRE(has(sh.handle("recall " + a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6)), "claim#"));
    CHECK(sh.handle("kinds count by use note") == "kind note: 1 of 2 live records recalled\n");
    CHECK(sh.handle("kinds count by use plans") == "kind plans: 0 of 0 live records recalled\n");
}

TEST_CASE("kinds count by use since <tick> counts only recalled records from a tick on (M2.380)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds count by use since <tick>"));
    const auto a = sh.handle("remember a");             // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    const auto b = sh.handle("remember b");
    for (const auto& r : {a, b}) {
        REQUIRE(
            has(sh.handle("recall " + r.substr(r.find("claim#") + 6, r.find('\n') - r.find("claim#") - 6)), "claim#"));
    }
    CHECK(sh.handle("kinds count by use since 1") == "2 kinds by recalled records: intent 1, note 1\n");
    CHECK(has(sh.handle("kinds count by use since x"), "usage: kinds count"));
}

TEST_CASE("kinds count by use prints each kind's count of recalled records in one line (M2.375)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds count by use"));
    const auto a = sh.handle("remember a");
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    REQUIRE(has(sh.handle("declare plans"), "declared"));
    const auto id = a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6);
    REQUIRE(has(sh.handle("recall " + id), "claim#" + id));
    CHECK(sh.handle("kinds count by use") == "3 kinds by recalled records: intent 0, note 1, plans 0\n");
}

TEST_CASE("kinds count by records since <tick> counts only the records from a tick on (M2.363)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds count by records since <tick>"));
    REQUIRE(has(sh.handle("remember a"), "remembered"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));    // an intent at tick 1
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    CHECK(sh.handle("kinds count by records since 1") == "2 kinds: intent 1, note 1\n");
    CHECK(sh.handle("kinds count by records since 5") == "2 kinds: intent 0, note 0\n");
    CHECK(has(sh.handle("kinds count by records since x"), "usage: kinds count"));
}

TEST_CASE("kinds count by records prints each kind's live record count in one line (M2.349)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds count by records"));
    REQUIRE(has(sh.handle("remember a"), "remembered"));
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    REQUIRE(has(sh.handle("declare plans"), "declared"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    CHECK(sh.handle("kinds count by records") == "3 kinds: intent 1, note 2, plans 0\n");
    CHECK(has(sh.handle("kinds count by kind"),
              "usage: kinds count [since <tick> | by records [since <tick>] | by use [<kind>] [since <tick>]]"));
}

TEST_CASE("kinds count since <tick> counts only the kinds of records recorded from a tick on (M2.334)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds count since <tick>"));
    REQUIRE(has(sh.handle("remember a"), "remembered"));  // a note at tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));    // an intent at tick 1
    CHECK(sh.handle("kinds count since 1") == "1 kind in use since tick 1, 0 declared\n");
    CHECK(sh.handle("kinds count since 0") == "2 kinds in use, 0 declared\n");
    CHECK(has(sh.handle("kinds count since x"),
              "usage: kinds count [since <tick> | by records [since <tick>] | by use [<kind>] [since <tick>]]"));
}

TEST_CASE("kinds count prints only how many kinds your records use, and how many are declared (M2.333)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds count"));
    CHECK(sh.handle("kinds count") == "0 kinds in use, 0 declared\n");
    REQUIRE(has(sh.handle("remember a"), "remembered"));
    CHECK(sh.handle("kinds count") == "1 kind in use, 0 declared\n");
    REQUIRE(has(sh.handle("declare task max 90"), "declared memory kind \"task\""));  // with intent
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    CHECK(sh.handle("kinds count") == "2 kinds in use, 2 declared\n");
}

TEST_CASE("kinds empty count prints only how many declared kinds hold no live record (M2.317)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds empty count"));
    CHECK(sh.handle("kinds empty count") == "0 declared memory kinds hold no live record\n");
    REQUIRE(has(sh.handle("declare task max 90"), "declared memory kind \"task\""));  // with intent
    CHECK(sh.handle("kinds empty count") == "2 declared memory kinds hold no live record\n");
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    CHECK(sh.handle("kinds empty count") == "1 declared memory kind holds no live record\n");
}

TEST_CASE("kinds empty by age lists the empty declared kinds, the earliest declared first (M2.304)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds empty by age"));
    REQUIRE(has(sh.handle("declare zebra max 90"), "declared memory kind \"zebra\""));  // tick 0, with intent
    REQUIRE(has(sh.handle("do read 1"), "completed"));                                  // tick 1
    REQUIRE(has(sh.handle("declare apple max 80"), "declared memory kind \"apple\""));
    CHECK(sh.handle("kinds empty by age") == "  zebra, declared at tick 0\n  apple, declared at tick 1\n");
    CHECK(sh.handle("kinds empty") == "  apple\n  zebra\n");  // by name without `by age`
    CHECK(has(sh.handle("kinds empty by size"), "usage: kinds"));
}

TEST_CASE("kinds empty since <tick> lists declared kinds with no record recorded from a tick on (M2.252)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds empty since <tick>"));
    REQUIRE(has(sh.handle("declare task max 90"), "declared memory kind \"task\""));
    REQUIRE(has(sh.handle("declare note max 80"), "declared memory kind \"note\""));
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));  // a note at tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));           // an intent at tick 1
    const auto out = sh.handle("kinds empty since 1");
    CHECK(has(out, "  note\n"));  // its only record is older than tick 1
    CHECK(has(out, "  task\n"));
    CHECK_FALSE(has(out, "intent"));
    CHECK(has(sh.handle("kinds empty since 0"), "  task\n"));
    CHECK_FALSE(has(sh.handle("kinds empty since 0"), "note"));
    CHECK(has(
        sh.handle("kinds empty since x"),
        "usage: kinds [by size | by use | by age | empty [count | by age] [since <tick>] | since <tick> [by size]]"));
}

TEST_CASE("kinds by age lists the kinds in use by their oldest live record, oldest first (M2.259)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds by age"));
    CHECK(has(sh.handle("kinds by age"), "no memory records, so no kinds in use"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));           // an intent at tick 1
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));  // a note at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));           // tick 2
    REQUIRE(has(sh.handle("declare task max 90"), "declared"));
    REQUIRE(has(sh.handle("remember buy milk as task"), "remembered"));  // a task at tick 2
    const auto out = sh.handle("kinds by age");
    CHECK(has(out, "  intent: oldest record from tick 1\n"));  // ties by name
    CHECK(has(out, "  note: oldest record from tick 1\n"));
    CHECK(has(out, "  task: oldest record from tick 2\n"));
    CHECK(out.find("intent:") < out.find("note:"));
    CHECK(out.find("note:") < out.find("task:"));
}

TEST_CASE("kinds by age since <tick> ages only the records recorded from a tick on (M2.263)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds by age since <tick>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));           // an intent at tick 1
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));  // a note at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));           // an intent at tick 2
    const auto out = sh.handle("kinds by age since 2");
    CHECK(has(out, "  intent: oldest record from tick 2\n"));
    CHECK_FALSE(has(out, "note"));
    CHECK(has(sh.handle("kinds by age since 9"), "no memory records recorded since tick 9"));
    CHECK(has(sh.handle("kinds by age since x"), "usage: kinds"));
}

TEST_CASE("records by age since <tick> lists only records recorded from a tick on (M2.270)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records by age [as <kind>] [since <tick>]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // claim#1 at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // claim#2 at tick 2
    REQUIRE(has(sh.handle("do read 3"), "completed"));  // claim#3 at tick 3
    const auto out = sh.handle("records by age since 2");
    CHECK_FALSE(has(out, "claim#1 "));
    CHECK(has(out, "  claim#2 intent, recorded at tick 2, 1 tick old\n"));
    CHECK(out.find("claim#2 ") < out.find("claim#3 "));
    CHECK(has(sh.handle("records by age as intent since 3"), "claim#3 "));
    CHECK_FALSE(has(sh.handle("records by age as intent since 3"), "claim#2 "));
    CHECK(sh.handle("records by age since 9") == "no memory records\n");
    CHECK(has(sh.handle("records by age since x"), "usage: records by age [as <kind>] [since <tick>]"));
}

TEST_CASE("records by age as <kind> ages one kind's records only (M2.268)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records by age [as <kind>] [since <tick>]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));           // claim#1 intent at tick 1
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));  // a note at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));           // tick 2
    const auto notes = sh.handle("records by age as note");
    CHECK(has(notes, " note, recorded at tick 1, 1 tick old\n"));
    CHECK_FALSE(has(notes, "intent"));
    CHECK(sh.handle("records by age as nothing") == "no memory records of kind \"nothing\"\n");
    CHECK(has(sh.handle("records by age as"), "usage: records by age [as <kind>] [since <tick>]"));
}

TEST_CASE("kinds by size as <kind> since <tick> counts one kind's records and bytes from a tick on (M2.300)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds by size as <kind> [since <tick>]"));
    REQUIRE(has(sh.handle("remember a"), "remembered"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));    // tick 1
    REQUIRE(has(sh.handle("remember b"), "remembered"));  // tick 1
    CHECK(sh.handle("kinds by size as note since 1") == "  note: 1 record, 73 bytes\n");
    CHECK(sh.handle("kinds by size as note since 9") == "no memory records of kind \"note\" recorded since tick 9\n");
    CHECK(has(sh.handle("kinds by size as note since x"), "usage: kinds by size as <kind> [since <tick>]"));
}

TEST_CASE("kinds by size as <kind> gives one kind's record count and bytes (M2.299)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds by size as <kind> ["));
    REQUIRE(has(sh.handle("remember a"), "remembered"));
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    CHECK(sh.handle("kinds by size as note") == "  note: 2 records, 146 bytes\n");
    CHECK(sh.handle("kinds by size as nothing") == "no memory records of kind \"nothing\"\n");
}

TEST_CASE("kinds by age as <kind> gives one kind's oldest and newest record ticks (M2.294)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds by age as <kind>"));
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));      // a note at tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));               // an intent at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));               // tick 2
    REQUIRE(has(sh.handle("remember water plants"), "remembered"));  // a note at tick 2
    CHECK(sh.handle("kinds by age as note") == "  note: 2 records, oldest from tick 0, newest from tick 2\n");
    CHECK(sh.handle("kinds by age as nothing") == "no memory records of kind \"nothing\"\n");
}

TEST_CASE("kinds by use since <tick> ranks kinds by last recall, counting only records from a tick on (M2.284)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds by use since <tick>"));
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));  // a note at tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));           // an intent at tick 1
    const auto out = sh.handle("kinds by use since 1");
    CHECK(has(out, "  intent: 1 record"));
    CHECK_FALSE(has(out, "note"));
    CHECK(sh.handle("kinds by use since 9") == "no memory records recorded since tick 9\n");
    CHECK(has(sh.handle("kinds by use since x"), "usage: kinds by use [since <tick>]"));
}

TEST_CASE("records by use as <kind> since <tick> lists one kind's records from a tick on (M2.283)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));               // claim#1 intent at tick 1
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));      // a note at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));               // tick 2
    REQUIRE(has(sh.handle("remember water plants"), "remembered"));  // a note at tick 2
    const auto out = sh.handle("records by use as note since 2");
    CHECK(has(out, " note, recorded at tick 2"));
    CHECK_FALSE(has(out, "recorded at tick 1"));
    CHECK_FALSE(has(out, "intent"));
    CHECK(has(sh.handle("records by use as note since x"), "usage: records by use [as <kind>] since <tick>"));
}

TEST_CASE("records by use since <tick> lists records from a tick on, least recently recalled first (M2.278)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records by use [as <kind>] since <tick>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // claim#1 at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // claim#2 at tick 2
    REQUIRE(has(sh.handle("do read 3"), "completed"));  // claim#3 at tick 3
    REQUIRE(has(sh.handle("recall 2"), "claim#2"));     // claim#2 now used at tick 3
    const auto out = sh.handle("records by use since 2");
    CHECK_FALSE(has(out, "claim#1 "));
    REQUIRE(has(out, "claim#2 "));
    REQUIRE(has(out, "claim#3 "));
    CHECK(has(sh.handle("records by use since x"), "usage: records by use [as <kind>] since <tick>"));
}

TEST_CASE("records count by use as <kind> since <tick> splits one kind's records from a tick on (M2.384)") {
    Shell sh;
    const auto a = sh.handle("remember a");             // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // an intent at tick 1, recalled by its goal
    const auto b = sh.handle("remember b");
    REQUIRE(has(sh.handle("remember c"), "remembered"));
    for (const auto& r : {a, b}) {
        REQUIRE(
            has(sh.handle("recall " + r.substr(r.find("claim#") + 6, r.find('\n') - r.find("claim#") - 6)), "claim#"));
    }
    CHECK(sh.handle("records count by use as note since 1") ==
          "2 live records of kind note recorded since tick 1: 1 recalled, 1 never\n");
    CHECK(has(sh.handle("records count by use as note since x"), "usage: records count by use"));
}

TEST_CASE("records count by use since <tick> splits only the records from a tick on (M2.374)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records count by use since <tick>"));
    const auto a = sh.handle("remember a");             // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // an intent at tick 1
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    const auto id = a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6);
    REQUIRE(has(sh.handle("recall " + id), "claim#" + id));
    CHECK(sh.handle("records count by use since 1") == "2 live records recorded since tick 1: 1 recalled, 1 never\n");
    CHECK(sh.handle("records count by use since 0") ==
          "3 live records: 2 recalled, 1 never\n");  // the goal recalled its intent
    CHECK(has(sh.handle("records count by use since x"), "usage: records count by use"));
}

TEST_CASE("records count by use as <kind> splits one kind's live records by use (M2.369)") {
    Shell sh;
    const auto a = sh.handle("remember a");
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // an intent record
    const auto id = a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6);
    REQUIRE(has(sh.handle("recall " + id), "claim#" + id));
    CHECK(sh.handle("records count by use as note") == "2 live records of kind note: 1 recalled, 1 never\n");
    CHECK(sh.handle("records count by use as plans") == "0 live records of kind plans: 0 recalled, 0 never\n");
}

TEST_CASE("records count by use prints how many live records were recalled and how many never (M2.368)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records count by use [as <kind>] [unused]"));
    CHECK(sh.handle("records count by use") == "0 live records: 0 recalled, 0 never\n");
    const auto a = sh.handle("remember a");
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    CHECK(sh.handle("records count by use") == "2 live records: 0 recalled, 2 never\n");
    const auto id = a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6);
    REQUIRE(has(sh.handle("recall " + id), "claim#" + id));
    CHECK(sh.handle("records count by use") == "2 live records: 1 recalled, 1 never\n");
}

TEST_CASE("records count by kind since <tick> counts only the records from a tick on (M2.353)") {
    Shell sh;
    REQUIRE(has(sh.handle("remember a"), "remembered"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));    // an intent at tick 1
    REQUIRE(has(sh.handle("remember b"), "remembered"));  // tick 1
    CHECK(sh.handle("records count by kind since 1") == "2 live records recorded since tick 1: 1 intent, 1 note\n");
    CHECK(sh.handle("records count by kind since 0") == "3 live records: 1 intent, 2 note\n");
    CHECK(has(sh.handle("records count by kind since x"), "usage: records count by kind [since <tick>]"));
}

TEST_CASE("records count by use by kind is the same command in the other order (M2.408)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records count by use by kind [since <tick>] [unused]"));
    const auto a = sh.handle("remember a");
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    REQUIRE(has(sh.handle("recall " + a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6)), "claim#"));
    CHECK(sh.handle("records count by use by kind") == "2 live records, 1 recalled: 1 of 2 note\n");
    CHECK(sh.handle("records count by use by kind since 0") == sh.handle("records count by kind by use since 0"));
}

TEST_CASE("records count by kind by use since <tick> counts only records from a tick on (M2.395)") {
    Shell sh;
    const auto a = sh.handle("remember a");             // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1; the goal recalls its intent
    const auto b = sh.handle("remember b");
    for (const auto& r : {a, b}) {
        REQUIRE(
            has(sh.handle("recall " + r.substr(r.find("claim#") + 6, r.find('\n') - r.find("claim#") - 6)), "claim#"));
    }
    CHECK(sh.handle("records count by kind by use since 1") ==
          "2 live records recorded since tick 1, 2 recalled: 1 of 1 intent, 1 of 1 note\n");
    CHECK(has(sh.handle("records count by kind by use since x"), "usage: records count by kind"));
}

TEST_CASE("records count by kind by use prints how many of each kind's records were recalled (M2.391)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records count by kind by use [since <tick>] [unused]"));
    CHECK(sh.handle("records count by kind by use") == "0 live records, 0 recalled\n");
    const auto a = sh.handle("remember a");
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // the goal recalls its intent
    REQUIRE(has(sh.handle("recall " + a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6)), "claim#"));
    CHECK(sh.handle("records count by kind by use") == "3 live records, 2 recalled: 1 of 1 intent, 1 of 2 note\n");
}

TEST_CASE("records count by kind prints the total and each kind's count in one line (M2.345)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records count by kind [since <tick>]"));
    CHECK(sh.handle("records count by kind") == "0 live records\n");
    REQUIRE(has(sh.handle("remember a"), "remembered"));
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // an intent record
    CHECK(sh.handle("records count by kind") == "3 live records: 1 intent, 2 note\n");
}

TEST_CASE("records count as <kind> since <tick> counts one kind's records from a tick on (M2.339)") {
    Shell sh;
    REQUIRE(has(sh.handle("remember a"), "remembered"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));    // an intent at tick 1
    REQUIRE(has(sh.handle("remember b"), "remembered"));  // tick 1
    CHECK(sh.handle("records count as note since 1") == "1 live record of kind note recorded since tick 1\n");
    CHECK(sh.handle("records count as note since 0") == "2 live records of kind note\n");
    CHECK(has(sh.handle("records count as note since x"), "usage: records count [as <kind>] [since <tick>]"));
}

TEST_CASE("records count since <tick> counts only the live records recorded from a tick on (M2.324)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records count [as <kind>] since <tick>"));
    REQUIRE(has(sh.handle("remember a"), "remembered"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));    // an intent at tick 1
    REQUIRE(has(sh.handle("remember b"), "remembered"));  // tick 1
    CHECK(sh.handle("records count since 1") == "2 live records recorded since tick 1\n");
    CHECK(sh.handle("records count since 0") == "3 live records\n");
    CHECK(sh.handle("records count since 9") == "0 live records recorded since tick 9\n");
    CHECK(has(sh.handle("records count since x"), "usage: records count [as <kind>] [since <tick>]"));
}

TEST_CASE("records count [as <kind>] prints only how many live records you hold (M2.323)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records count [as <kind>]"));
    CHECK(sh.handle("records count") == "0 live records\n");
    REQUIRE(has(sh.handle("remember a"), "remembered"));
    CHECK(sh.handle("records count") == "1 live record\n");
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // an intent record
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    CHECK(sh.handle("records count") == "3 live records\n");
    CHECK(sh.handle("records count as note") == "2 live records of kind note\n");
    CHECK(sh.handle("records count as task") == "0 live records of kind task\n");
}

TEST_CASE("records by size as <kind> since <tick> lists one kind's records from a tick on (M2.302)") {
    Shell sh;
    REQUIRE(has(sh.handle("remember a"), "remembered"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));    // tick 1
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    REQUIRE(has(sh.handle("remember a much longer note to keep"), "remembered"));
    const auto out = sh.handle("records by size as note since 1");
    CHECK_FALSE(has(out, "intent"));
    CHECK_FALSE(has(out, "recorded at tick 0"));
    const auto big = out.find("98 bytes");
    const auto small = out.find("73 bytes");
    REQUIRE(big != std::string::npos);
    REQUIRE(small != std::string::npos);
    CHECK(big < small);
    CHECK(has(sh.handle("records by size as note since x"), "usage: records by size [as <kind>] since <tick>"));
}

TEST_CASE("records by size since <tick> lists records from a tick on, largest first (M2.298)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records by size [as <kind>] since <tick>"));
    REQUIRE(has(sh.handle("remember a"), "remembered"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));    // tick 1
    REQUIRE(has(sh.handle("remember a much longer note to keep"), "remembered"));
    REQUIRE(has(sh.handle("remember b"), "remembered"));
    const auto out = sh.handle("records by size since 1");
    CHECK_FALSE(has(out, "recorded at tick 0"));
    const auto big = out.find("note, recorded at tick 1, 98 bytes");
    const auto intent = out.find("intent, recorded at tick 1, 80 bytes");
    const auto small = out.find("note, recorded at tick 1, 73 bytes");
    REQUIRE(big != std::string::npos);
    REQUIRE(intent != std::string::npos);
    REQUIRE(small != std::string::npos);
    CHECK(big < intent);
    CHECK(intent < small);
    CHECK(has(sh.handle("records by size since x"), "usage: records by size [as <kind>] since <tick>"));
}

TEST_CASE("records by age lists memory records oldest first with their age in ticks (M2.267)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records by age"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));           // claim#1 at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));           // claim#2 at tick 2
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));  // a note at tick 2
    REQUIRE(has(sh.handle("do read 3"), "completed"));           // tick 3
    const auto out = sh.handle("records by age");
    CHECK(has(out, "  claim#1 intent, recorded at tick 1, 2 ticks old\n"));
    CHECK(has(out, "  claim#2 intent, recorded at tick 2, 1 tick old\n"));
    CHECK(out.find("claim#1 ") < out.find("claim#2 "));
    CHECK(out.find("claim#2 ") < out.find("note,"));
}

TEST_CASE("retractions lists same-tick retractions in the order they were made, newest first (review of #710)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));
    const auto id_of = [&](const std::string& text) {
        const auto out = sh.handle("note plans " + text);
        const auto from = out.find("claim#") + 6;
        return out.substr(from, out.find_first_not_of("0123456789", from) - from);
    };
    const std::string a = id_of("first");
    const std::string b = id_of("second");
    REQUIRE(has(sh.handle("retract " + b), "retracted"));  // the higher id first...
    REQUIRE(has(sh.handle("retract " + a), "retracted"));  // ...then the lower, at the same tick
    const auto listed = sh.handle("retractions plans");
    CHECK(listed.find("note: first") < listed.find("note: second"));  // a was retracted last
}

TEST_CASE("unshare all refuses once the same grant was made again while it waited (review of #712)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("unshare all 7"), "approve"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));  // the same pair, a new grant, the same tick
    CHECK(has(sh.handle("approve"), "changed since you saw it; nothing ran"));
    CHECK(has(sh.handle("shares 7"), "claim#1 with principal#7"));

    REQUIRE(has(sh.handle("unshare all 7"), "approve"));
    REQUIRE(has(sh.handle("unshare 1 7"), "stopped sharing"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));  // unshare then share back: same plan, new grant
    CHECK(has(sh.handle("approve"), "changed since you saw it; nothing ran"));

    REQUIRE(has(sh.handle("unshare all 7"), "approve"));
    REQUIRE(has(sh.handle("share 1 8"), "shared"));  // another principal's grant changes nothing here
    CHECK(has(sh.handle("approve"), "approved; stopped sharing with principal#7"));
}

TEST_CASE("shares, records and why leave out a grant that has ended (review of #715)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 1 7 until 4"), "shared"));
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("do read 3"), "completed"));  // tick 3: still live
    CHECK(has(sh.handle("shares 7"), "claim#1 with principal#7"));
    REQUIRE(has(sh.handle("do read 3"), "completed"));  // tick 4: ended exactly now
    const auto listed = sh.handle("shares 7");
    CHECK_FALSE(has(listed, "claim#1 with principal#7"));
    CHECK(has(listed, "claim#2 with principal#7"));  // the open grant stays
    CHECK(has(sh.handle("records"), "claim#1 intent, recorded at tick 1, 80 bytes, not shared"));
    CHECK_FALSE(has(sh.handle("why 1"), "shared with principal#7"));
}

TEST_CASE("declare <kind> declares a memory kind, and notes must then fit it (M2.158)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "declare <kind>"));
    CHECK(has(sh.handle("declare"), "usage: declare"));
    CHECK(has(sh.handle("declare note max"), "usage"));
    CHECK(has(sh.handle("declare note predicates"), "usage"));
    REQUIRE(has(sh.handle("remember before kinds"), "remembered"));
    const auto declared = sh.handle("declare note max 80 predicates note");
    CHECK(has(declared, "declared memory kind \"intent\" with no rules"));
    CHECK(has(declared, "declared memory kind \"note\""));
    const auto listed = sh.handle("kinds");
    CHECK(has(listed, "note: 1 record, 84 bytes, never recalled, at most 80 bytes each, predicates: note"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // intents are still kept
    CHECK(has(sh.handle("kinds"), "intent: 1 record, 80 bytes, last recalled at tick 1\n"));
    CHECK(has(sh.handle("remember short"), "remembered"));
    CHECK(has(sh.handle("remember " + std::string(80, 'x')), "breaks the rules of kind \"note\""));
    CHECK(has(sh.handle("history"),
              "declare: memory kind \"note\": Allowed memory.declare_kind, Allowed memory.declare_kind"));
    CHECK(has(sh.handle("audit"), "verified"));
}

TEST_CASE("remember <text> as <kind> records a note of that kind, refused when it does not fit (M2.159)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "remember <text> [as <kind>]"));
    REQUIRE(has(sh.handle("declare task max 90"), "declared memory kind \"task\""));
    CHECK(has(sh.handle("remember pay rent as task"), "remembered as memory claim#"));
    CHECK(has(sh.handle("records task"), " task, recorded at tick"));
    CHECK(has(sh.handle("remember pay rent as task"), "already remembered"));  // duplicates per kind
    CHECK(has(sh.handle("remember buy milk as chore"), "kind \"chore\" is not declared (declare chore)"));
    CHECK(has(sh.handle("remember buy milk"), "kind \"note\" is not declared"));  // plain notes too, now
    CHECK(has(sh.handle("remember " + std::string(40, 'y') + " as task"), "breaks the rules of kind \"task\""));
    CHECK(has(sh.handle("remember"), "usage: remember <text> [as <kind>]"));
}

TEST_CASE("shared lists what other principals share with the user, without content (M2.161)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shared "));
    CHECK(has(sh.handle("shared"), "nothing is shared with you"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    aios::shell::ShellTestAccess::share_into_user(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77},
                                                  aios::core::ClaimId{900}, "secret plan", std::nullopt);
    aios::shell::ShellTestAccess::share_into_user(sh, aios::core::PrincipalId{8}, aios::core::ObjectId{88},
                                                  aios::core::ClaimId{910}, "lunch at noon", aios::core::Instant{5});
    const auto listed = sh.handle("shared");
    CHECK(has(listed, "claim#900 from principal#7, note, recorded at tick 1\n"));
    CHECK(has(listed, "claim#910 from principal#8, note, recorded at tick 1, until tick 5\n"));
    CHECK_FALSE(has(listed, "secret plan"));  // never the content
    CHECK(has(sh.handle("shared x"), "usage"));
}

TEST_CASE("audit <prefix>. lists every matching contract's decisions (M2.162)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    const auto memory = sh.handle("audit memory.");
    CHECK(has(memory, "memory.record"));
    CHECK(has(memory, "memory.share"));
    CHECK_FALSE(has(memory, "knowledge."));
    const auto knowledge = sh.handle("audit knowledge.");
    CHECK(has(knowledge, "knowledge.create_scope"));
    CHECK_FALSE(has(knowledge, "memory."));
    CHECK(has(sh.handle("audit nothing."), "no decisions recorded for contracts under nothing."));
    CHECK(has(sh.handle("audit memory.share"), "memory.share"));  // an exact contract still works
    CHECK(has(sh.handle("audit"), "verified"));
}

TEST_CASE("export quotes content, so text that looks like a grant is never read as one (review of #721)") {
    Shell sh;
    REQUIRE(has(sh.handle("remember pay rent, shared with principal#7 \"now\""), "remembered"));
    const auto out = sh.handle("export");
    CHECK(has(out, "note: \"pay rent, shared with principal#7 \\\"now\\\"\"\n"));  // no grant after the quote
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));
    const auto kept = sh.handle("records");
    const auto from = kept.rfind("claim#") + 6;
    const std::string id = kept.substr(from, kept.find(' ', from) - from);
    REQUIRE(has(sh.handle("share " + id + " 7"), "shared"));
    CHECK(has(sh.handle("export"), "note: \"pay rent\", shared with principal#7\n"));  // a real grant
}

TEST_CASE("retractions <scope> tree takes in the scopes under it (M2.163)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("scope trips under plans"), "created knowledge scope#2002"));
    const auto id_of = [&](const std::string& scope, const std::string& text) {
        const auto out = sh.handle("note " + scope + " " + text);
        const auto from = out.find("claim#") + 6;
        return out.substr(from, out.find_first_not_of("0123456789", from) - from);
    };
    const std::string top = id_of("plans", "top");
    const std::string below = id_of("trips", "below");
    REQUIRE(has(sh.handle("retract " + top), "retracted"));
    REQUIRE(has(sh.handle("retract " + below), "retracted"));
    CHECK_FALSE(has(sh.handle("retractions plans"), "note: below"));  // the scope alone
    const auto tree = sh.handle("retractions plans tree");
    CHECK(has(tree, "note: below, retracted by you (in scope#2002)"));
    CHECK(has(tree, "note: top, retracted by you (in scope#2001)"));
    CHECK(has(sh.handle("retractions plans all tree"), "note: below"));  // in either order
    CHECK(has(sh.handle("retractions plans tree tree"), "usage"));
}

TEST_CASE("scopes marks a scope at its claim limit as full (M2.168)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans limit 2"), "created knowledge scope#2001"));
    CHECK_FALSE(has(sh.handle("scopes"), "full"));
    REQUIRE(has(sh.handle("note plans one"), "noted"));
    CHECK(has(sh.handle("scopes"), "scope#2001 \"plans\": 2 of 2 claims (full: a note there is refused)"));
    CHECK(has(sh.handle("note plans two"), "is full"));
}

TEST_CASE("ask <scope> since <tick> lists only Claims recorded at or after it (M2.166)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));  // tick 0
    REQUIRE(has(sh.handle("note plans early"), "noted"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("note plans later"), "noted"));
    const auto recent = sh.handle("ask plans since 1");
    CHECK(has(recent, "note: later"));
    CHECK_FALSE(has(recent, "note: early"));
    CHECK_FALSE(has(recent, "scope.name"));
    CHECK(has(sh.handle("ask plans note since 1"), "note: later"));
    CHECK(has(sh.handle("ask plans since 0"), "note: early"));
    CHECK(has(sh.handle("ask plans since 9"), "holds nothing believed now recorded since tick 9"));
    CHECK(has(sh.handle("ask plans since x"), "usage"));
}

TEST_CASE("history says why a typed command's Step was denied (M2.167)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));  // its root is revoked
    const auto listed = sh.handle("history");
    const auto at = listed.find("note: in knowledge scope#2001:");
    REQUIRE(at != std::string::npos);
    const auto line = listed.substr(at, listed.find('\n', at) - at);
    CHECK(has(line, "Denied ("));
    CHECK(has(line, ") knowledge.assert"));
}

TEST_CASE("kinds shows a declared kind's rules before any record has it (review of #723)") {
    Shell sh;
    REQUIRE(has(sh.handle("declare note max 1"), "declared memory kind \"note\""));
    CHECK(has(sh.handle("remember x"), "breaks the rules of kind \"note\" (see kinds)"));
    const auto listed = sh.handle("kinds");
    CHECK(has(listed, "note: 0 records, at most 1 bytes each"));
    CHECK(has(listed, "intent: 0 records"));
}

TEST_CASE("remember as intent is not a duplicate of a real intent with the same text (review of #724)") {
    Shell sh;
    REQUIRE(has(sh.handle("declare intent"), "declared memory kind \"intent\""));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // memory claim#1: kind intent, object "read"
    const auto kept = sh.handle("remember read as intent");
    REQUIRE(has(kept, "remembered as memory claim#"));
    CHECK_FALSE(has(kept, "claim#1\n"));
    const auto from = kept.find("claim#") + 6;
    const std::string id = kept.substr(from, kept.find('\n') - from);
    CHECK(has(sh.handle("remember read as intent"), "already remembered as memory claim#" + id));  // a true duplicate
}

TEST_CASE("why explains a record shared with the user, without its content (M2.165)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    aios::shell::ShellTestAccess::share_into_user(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77},
                                                  aios::core::ClaimId{900}, "secret plan", aios::core::Instant{9});
    const auto told = sh.handle("why 900");
    CHECK(has(told, "memory claim#900 shared with you by principal#7 (note, recorded at tick 1, until tick 9)"));
    CHECK(has(told, "its content: recall 900"));
    CHECK_FALSE(has(told, "secret plan"));
    CHECK(has(sh.handle("recall 900"), "note: secret plan"));  // the content, through a recall
}

TEST_CASE("forget all <kind> forgets every record of that kind in one approval (M2.164)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "forget all <kind>"));
    CHECK(has(sh.handle("forget all task"), "no memory records of kind \"task\""));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // an intent: kept
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));
    REQUIRE(has(sh.handle("remember call the bank"), "remembered"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    const auto notes = sh.handle("records note");
    const auto first = notes.find("claim#") + 6;
    const std::string a = notes.substr(first, notes.find(' ', first) - first);
    const auto promoted = sh.handle("promote " + a + " plans");
    const auto from = promoted.find("as claim#") + 9;
    const std::string copy = promoted.substr(from, promoted.find('\n') - from);

    const auto shown = sh.handle("forget all note");
    CHECK(has(shown, "retract knowledge claim#" + copy));
    CHECK(std::count(shown.begin(), shown.end(), '\n') == 5);  // header, retract, 2 forgets, prompt
    CHECK(has(sh.handle("forget 1"), "waiting for approval"));
    CHECK(has(sh.handle("cancel"), "forget cancelled; nothing ran"));
    CHECK(has(sh.handle("records note"), "claim#" + a));

    REQUIRE(has(sh.handle("forget all note"), "approve"));
    REQUIRE(has(sh.handle("remember buy milk"), "remembered"));  // a new note while it waits
    CHECK(has(sh.handle("approve"), "changed since you saw them; nothing ran"));

    REQUIRE(has(sh.handle("forget all note"), "approve"));
    const auto done = sh.handle("approve");
    CHECK(has(done, "retracted claim#" + copy));
    CHECK(has(done, "forgot memory claim#" + a));
    CHECK(has(sh.handle("records note"), "no memory records of kind \"note\""));
    CHECK(has(sh.handle("records"), "claim#1 intent"));  // other kinds stay
    CHECK(has(sh.handle("history"), "forget all: memory kind \"note\":"));
    CHECK(has(sh.handle("audit"), "verified"));
}

TEST_CASE("one thing waits for approval at a time, whichever kind it is (M2.125)") {
    // Each kind of waiting state refuses every command that would start another, and approve or
    // cancel always acts on the one that waits.
    const std::vector<std::string> starts{"do mail 2", "forget 1", "close 2001"};
    for (const auto& waiting : starts) {
        CAPTURE(waiting);
        Shell sh;
        REQUIRE(has(sh.handle("do read 1"), "completed"));
        REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
        REQUIRE(has(sh.handle(waiting), "approve"));
        for (const auto& other : starts) {
            CHECK(has(sh.handle(other), "waiting for approval"));
        }
        CHECK(has(sh.handle("drop 1"), "waiting for approval"));
        CHECK(has(sh.handle("cancel"), "nothing ran"));
        CHECK(has(sh.handle("cancel"), "nothing is waiting"));
        CHECK(has(sh.handle("approve"), "nothing is waiting"));
        REQUIRE(has(sh.handle(waiting), "approve"));  // nothing ran, so it can be asked again
        CHECK_FALSE(has(sh.handle("approve"), "nothing is waiting"));
        CHECK(has(sh.handle("approve"), "nothing is waiting"));  // approve runs it once
    }
}

TEST_CASE("rename <scope> <name> retracts the old name and asserts the new one, as the user's Steps (M2.126)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "rename <scope> <name>"));
    CHECK(has(sh.handle("rename 2001 trips"), "no knowledge scope#2001 named here"));
    CHECK(has(sh.handle("rename x"), "usage"));
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    CHECK(has(sh.handle("rename 2001 plans"), "already named \"plans\""));
    CHECK(has(sh.handle("rename 2001 summer trips"), "renamed knowledge scope#2001 to \"summer trips\""));
    CHECK(has(sh.handle("scopes"), "scope#2001 \"summer trips\": 1 claim"));
    const auto held = sh.handle("ask 2001");
    CHECK(has(held, "scope.name: summer trips"));
    CHECK_FALSE(has(held, "scope.name: plans"));
    const auto why = sh.handle("explain");
    CHECK(has(why, "rename: knowledge scope#2001 to \"summer trips\""));
    CHECK(has(why, "knowledge.retract"));
    CHECK(has(why, "knowledge.assert"));
    CHECK(has(why, "approved by principal 1"));
    CHECK(has(sh.handle("rename 2001 plans"), "renamed knowledge scope#2001 to \"plans\""));  // and back
    CHECK(has(sh.handle("audit"), "verified"));
}

TEST_CASE("scopes shows the scope tree, and a closed scope as closed (M2.127)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    CHECK(has(sh.handle("scope trips under 2001"), "created knowledge scope#2002 \"trips\" under scope#2001"));
    CHECK(has(sh.handle("scope x under 9999"), "no knowledge scope#9999 named here"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2003"));
    auto listed = sh.handle("scopes");
    CHECK(has(listed, "  scope#2001 \"plans\": 1 claim"));
    CHECK(has(listed, "    scope#2002 \"trips\": 1 claim"));  // one level deeper
    CHECK(has(listed, "  scope#2003 \"chores\": 1 claim"));
    CHECK(listed.find("scope#2002") < listed.find("scope#2003"));  // pre-order: children before siblings

    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed knowledge scope#2001"));
    listed = sh.handle("scopes");
    CHECK(has(listed, "scope#2001 \"plans\": closed"));
    CHECK(has(listed, "scope#2002 \"trips\": closed"));
    CHECK(has(listed, "  scope#2003 \"chores\": 1 claim"));
    CHECK(has(sh.handle("scope more under 2001"), "refused"));
}

TEST_CASE("audit <contract> lists that contract's decisions, read-only (M2.128)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit [contract|prefix.]"));
    CHECK(has(sh.handle("audit mail.send"), "no mail.send decisions recorded"));
    CHECK(has(sh.handle("audit no.such"), "no contract named no.such"));
    CHECK(has(sh.handle("audit clear"), "cannot"));  // still not a way to change the log
    REQUIRE(has(sh.handle("do mail 2"), "approval"));
    REQUIRE(has(sh.handle("approve"), "completed"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    const auto before = sh.handle("audit");
    const auto mail = sh.handle("audit mail.send");
    CHECK(has(mail, "NeedsApproval"));
    CHECK(has(mail, "Approved"));
    CHECK(has(mail, "approved by principal 1"));
    CHECK_FALSE(has(mail, "knowledge."));
    CHECK(has(sh.handle("audit knowledge.create_scope"), "knowledge.create_scope step"));
    CHECK(sh.handle("audit") == before);  // listing adds no record
}

TEST_CASE("why <claim> shows a Knowledge Claim's chain and why it was retracted (M2.129)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "why <claim>"));
    CHECK(has(sh.handle("why x"), "usage"));
    CHECK(has(sh.handle("why 2001"), "no knowledge claim#2001 you can read"));
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    auto chain = sh.handle("why 2001");
    CHECK(has(chain, "claim#2001 about object#2001: scope.name = plans"));
    CHECK(has(chain, "believed"));
    CHECK_FALSE(has(chain, "retracted"));

    REQUIRE(has(sh.handle("rename 2001 trips"), "renamed"));
    chain = sh.handle("why 2001");
    CHECK(has(chain, "retracted by claim#"));
    CHECK(has(chain, "by you"));

    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("why 2001"), "no knowledge claim#2001 you can read"));  // the closed scope's root is gone
    const auto before = sh.handle("audit");
    (void)sh.handle("why 2001");
    CHECK(sh.handle("audit") == before);  // read-only
}

TEST_CASE("retractions by reason since <tick> counts only the retractions made from a tick on (M2.288)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions by reason [since <tick>]"));
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    const auto a = sh.handle("note plans call the bank");
    const auto b = sh.handle("note plans pay rent");
    const auto id = [](const std::string& noted) {
        return noted.substr(noted.find("claim#") + 6, noted.find('\n') - noted.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(a)), "retracted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));         // tick 1
    REQUIRE(has(sh.handle("retract " + id(b)), "retracted"));  // tick 1
    CHECK(sh.handle("retractions by reason since 1") == "  1 retracted by you\n");
    CHECK(sh.handle("retractions by reason since 9") ==
          "nothing was retracted in the knowledge scopes you can read since tick 9\n");
    CHECK(has(sh.handle("retractions by reason since x"),
              "usage: retractions by reason [<scope> [tree]] [since <tick>]"));
}

TEST_CASE("retractions by scope since <tick> counts per scope only the retractions from a tick on (M2.292)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions by scope [since <tick>]"));
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2002"));
    const auto id = [](const std::string& noted) {
        return noted.substr(noted.find("claim#") + 6, noted.find('\n') - noted.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note chores sweep"))), "retracted"));  // tick 0
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note chores dust"))), "retracted"));   // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));                                      // tick 1
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note plans call the bank"))), "retracted"));
    CHECK(sh.handle("retractions by scope since 1") == "  scope#2001 \"plans\": 1 retracted\n");
    CHECK(sh.handle("retractions by scope since 9") ==
          "nothing was retracted in the knowledge scopes you can read since tick 9\n");
    CHECK(has(sh.handle("retractions by scope since x"), "usage: retractions by scope [since <tick> | under <scope>]"));
}

TEST_CASE("retractions by scope under <scope> counts per scope in one subtree only (M2.315)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions by scope under <scope>"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    REQUIRE(has(sh.handle("scope work"), "created"));
    const auto id = [](const std::string& noted) {
        return noted.substr(noted.find("claim#") + 6, noted.find('\n') - noted.find("claim#") - 6);
    };
    CHECK(sh.handle("retractions by scope under home") == "nothing was retracted in scope#2001 \"home\" or under it\n");
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note home lights"))), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note kitchen sink"))), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note kitchen tap"))), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note work standup"))), "retracted"));
    CHECK(sh.handle("retractions by scope under home") ==
          "  scope#2002 \"kitchen\": 2 retracted\n  scope#2001 \"home\": 1 retracted\n");
    CHECK(sh.handle("retractions by scope under kitchen") == "  scope#2002 \"kitchen\": 2 retracted\n");
    CHECK(has(sh.handle("retractions by scope under nowhere"), "no knowledge scope is named"));
}

TEST_CASE("retractions by scope counts the retractions per readable scope, most first (M2.289)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions by scope ["));
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2002"));
    const auto id = [](const std::string& noted) {
        return noted.substr(noted.find("claim#") + 6, noted.find('\n') - noted.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note plans call the bank"))), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note chores sweep"))), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note chores dust"))), "retracted"));
    CHECK(sh.handle("retractions by scope") ==
          "  scope#2002 \"chores\": 2 retracted\n  scope#2001 \"plans\": 1 retracted\n");
}

TEST_CASE("retractions by reason <scope> since <tick> counts one scope's retractions from a tick on (M2.310)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions by reason <scope> [since <tick>]"));
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2002"));
    const auto id = [](const std::string& noted) {
        return noted.substr(noted.find("claim#") + 6, noted.find('\n') - noted.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note chores sweep"))), "retracted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));                                      // tick 1
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note chores dust"))), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note plans call the bank"))), "retracted"));
    CHECK(sh.handle("retractions by reason chores since 1") == "  1 retracted by you\n");
    CHECK(sh.handle("retractions by reason chores since 0") == "  2 retracted by you\n");
    CHECK(sh.handle("retractions by reason chores since 9") ==
          "nothing was retracted in scope#2002 \"chores\" since tick 9\n");
    CHECK(has(sh.handle("retractions by reason chores since x"),
              "usage: retractions by reason [<scope> [tree]] [since <tick>]"));
}

TEST_CASE("retractions by reason <scope> tree since <tick> counts a subtree's retractions from a tick on (M2.314)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions by reason <scope> tree [since <tick>]"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    const auto id = [](const std::string& noted) {
        return noted.substr(noted.find("claim#") + 6, noted.find('\n') - noted.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note home lights"))), "retracted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));                                     // tick 1
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note kitchen sink"))), "retracted"));
    CHECK(sh.handle("retractions by reason home tree since 1") == "  1 retracted by you\n");
    CHECK(sh.handle("retractions by reason home tree since 0") == "  2 retracted by you\n");
    CHECK(sh.handle("retractions by reason home tree since 9") ==
          "nothing was retracted in scope#2001 \"home\" or under it since tick 9\n");
    CHECK(has(sh.handle("retractions by reason home tree since x"), "usage: retractions by reason"));
}

TEST_CASE("retractions by reason <scope> tree counts a subtree's retractions per reason (M2.313)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions by reason <scope> tree"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    REQUIRE(has(sh.handle("scope work"), "created"));
    const auto id = [](const std::string& noted) {
        return noted.substr(noted.find("claim#") + 6, noted.find('\n') - noted.find("claim#") - 6);
    };
    CHECK(sh.handle("retractions by reason home tree") == "nothing was retracted in scope#2001 \"home\" or under it\n");
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note home lights"))), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note kitchen sink"))), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note work standup"))), "retracted"));
    CHECK(sh.handle("retractions by reason home tree") == "  2 retracted by you\n");
    CHECK(sh.handle("retractions by reason home") == "  1 retracted by you\n");
    CHECK(has(sh.handle("retractions by reason nowhere tree"), "no knowledge scope is named"));
}

TEST_CASE("retractions by reason <scope> counts one scope's retractions per reason (M2.307)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions by reason <scope>"));
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2002"));
    const auto id = [](const std::string& noted) {
        return noted.substr(noted.find("claim#") + 6, noted.find('\n') - noted.find("claim#") - 6);
    };
    CHECK(sh.handle("retractions by reason plans") == "nothing was retracted in scope#2001 \"plans\"\n");
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note plans call the bank"))), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note chores sweep"))), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note chores dust"))), "retracted"));
    CHECK(sh.handle("retractions by reason chores") == "  2 retracted by you\n");
    CHECK(sh.handle("retractions by reason plans") == "  1 retracted by you\n");
    CHECK(has(sh.handle("retractions by reason nowhere"), "no knowledge scope is named"));
}

TEST_CASE("retractions count by reason by scope is the same command in the other order (M2.431)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions count by reason by scope [since <tick> | under <scope> [since <tick>]]"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    const auto a = sh.handle("note trips alpha");
    REQUIRE(
        has(sh.handle("retract " + a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6)), "retracted"));
    CHECK(sh.handle("retractions count by reason by scope") == sh.handle("retractions count by scope by reason"));
    CHECK(has(sh.handle("retractions count by reason by scope since 0"), "\"trips\" 1 by you"));
}

TEST_CASE("retractions count by scope by reason since <tick> counts only retractions from a tick on (M2.430)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));  // tick 0
    const auto a = sh.handle("note trips alpha");
    const auto b = sh.handle("note trips beta");
    const auto id = [](const std::string& r) {
        return r.substr(r.find("claim#") + 6, r.find('\n') - r.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(a)), "retracted"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("retract " + id(b)), "retracted"));
    CHECK(sh.handle("retractions count by scope by reason since 1") ==
          "1 claim is retracted in the knowledge scopes you can read since tick 1: scope#2001 \"trips\" 1 by you, 0 "
          "by forgetting, 0 by closing\n");
    CHECK(has(sh.handle("retractions count by scope by reason since x"), "usage: retractions count by scope"));
}

TEST_CASE("retractions count by scope by reason prints each scope's retractions per reason (M2.427)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions count by scope by reason [since <tick> | under <scope> [since <tick>]]"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    const auto a = sh.handle("note trips alpha");
    REQUIRE(
        has(sh.handle("retract " + a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6)), "retracted"));
    CHECK(sh.handle("retractions count by scope by reason") ==
          "1 claim is retracted in the knowledge scopes you can read: scope#2001 \"plans\" 0 by you, 0 by "
          "forgetting, 0 by closing; scope#2002 \"trips\" 1 by you, 0 by forgetting, 0 by closing\n");
}

TEST_CASE("retractions count by scope under <scope> prints one subtree's retraction counts (M2.390)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions count by scope under <scope> [since <tick>] [retracted]"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips under plans"), "created"));
    REQUIRE(has(sh.handle("scope chores"), "created"));
    const auto a = sh.handle("note trips alpha");
    const auto c = sh.handle("note chores dust");
    const auto id = [](const std::string& r) {
        return r.substr(r.find("claim#") + 6, r.find('\n') - r.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(a)), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(c)), "retracted"));
    CHECK(
        sh.handle("retractions count by scope under plans") ==
        "1 claim is retracted in the knowledge scopes you can read: scope#2001 \"plans\" 0, scope#2002 \"trips\" 1\n");
    CHECK(has(sh.handle("retractions count by scope under nowhere"), "no knowledge scope is named"));
}

TEST_CASE("retractions count by scope since <tick> counts only the retractions from a tick on (M2.370)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    const auto a = sh.handle("note plans alpha");
    const auto b = sh.handle("note trips beta");
    const auto id = [](const std::string& out) {
        return out.substr(out.find("claim#") + 6, out.find('\n') - out.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(a)), "retracted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));         // tick 1
    REQUIRE(has(sh.handle("retract " + id(b)), "retracted"));
    CHECK(sh.handle("retractions count by scope since 1") ==
          "1 claim is retracted in the knowledge scopes you can read since tick 1: scope#2001 \"plans\" 0, "
          "scope#2002 \"trips\" 1\n");
    CHECK(has(sh.handle("retractions count by scope since x"),
              "usage: retractions count by scope [since <tick> | under <scope> [since <tick>]] [retracted]"));
}

TEST_CASE("retractions count by scope prints each scope's retraction count in one line (M2.367)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions count by scope [since <tick>] [retracted]"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    const auto a = sh.handle("note trips alpha");
    REQUIRE(
        has(sh.handle("retract " + a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6)), "retracted"));
    CHECK(
        sh.handle("retractions count by scope") ==
        "1 claim is retracted in the knowledge scopes you can read: scope#2001 \"plans\" 0, scope#2002 \"trips\" 1\n");
}

TEST_CASE(
    "retractions count by reason under <scope> since <tick> counts a subtree's retractions from a tick on (M2.400)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));  // tick 0
    REQUIRE(has(sh.handle("scope trips under plans"), "created"));
    const auto a = sh.handle("note trips alpha");
    const auto b = sh.handle("note trips beta");
    const auto id = [](const std::string& r) {
        return r.substr(r.find("claim#") + 6, r.find('\n') - r.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(a)), "retracted"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("retract " + id(b)), "retracted"));
    CHECK(sh.handle("retractions count by reason under plans since 1") ==
          "1 claim is retracted at or under scope#2001 \"plans\" since tick 1: 1 by you\n");
    CHECK(has(sh.handle("retractions count by reason under plans since x"), "usage: retractions count by reason"));
}

TEST_CASE("retractions count by reason under <scope> counts one subtree's retractions per reason (M2.398)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions count by reason under <scope> [since <tick>]"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips under plans"), "created"));
    REQUIRE(has(sh.handle("scope chores"), "created"));
    CHECK(sh.handle("retractions count by reason under plans") ==
          "0 claims are retracted at or under scope#2001 \"plans\"\n");
    const auto a = sh.handle("note trips alpha");
    const auto c = sh.handle("note chores dust");
    const auto id = [](const std::string& r) {
        return r.substr(r.find("claim#") + 6, r.find('\n') - r.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(a)), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(c)), "retracted"));
    CHECK(sh.handle("retractions count by reason under plans") ==
          "1 claim is retracted at or under scope#2001 \"plans\": 1 by you\n");
    CHECK(has(sh.handle("retractions count by reason under nowhere"), "no knowledge scope is named"));
}

TEST_CASE("retractions count by reason since <tick> counts only the retractions from a tick on (M2.357)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));
    const auto a = sh.handle("note plans alpha");
    const auto b = sh.handle("note plans beta");
    const auto id = [](const std::string& out) {
        return out.substr(out.find("claim#") + 6, out.find('\n') - out.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(a)), "retracted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));         // tick 1
    REQUIRE(has(sh.handle("retract " + id(b)), "retracted"));
    CHECK(sh.handle("retractions count by reason since 1") ==
          "1 claim is retracted in the knowledge scopes you can read since tick 1: 1 by you\n");
    CHECK(sh.handle("retractions count by reason since 0") ==
          "2 claims are retracted in the knowledge scopes you can read: 2 by you\n");
    CHECK(sh.handle("retractions count by reason since 9") ==
          "0 claims are retracted in the knowledge scopes you can read since tick 9\n");
    CHECK(has(sh.handle("retractions count by reason since x"),
              "usage: retractions count by reason [since <tick> | under <scope> [since <tick>]]"));
}

TEST_CASE("retractions count by reason prints the total and each reason's count in one line (M2.352)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions count by reason [since <tick>]"));
    CHECK(sh.handle("retractions count by reason") == "0 claims are retracted in the knowledge scopes you can read\n");
    REQUIRE(has(sh.handle("scope plans"), "created"));
    const auto a = sh.handle("note plans alpha");
    REQUIRE(has(sh.handle("note plans beta"), "noted"));
    REQUIRE(
        has(sh.handle("retract " + a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6)), "retracted"));
    CHECK(sh.handle("retractions count by reason") ==
          "1 claim is retracted in the knowledge scopes you can read: 1 by you\n");
}

TEST_CASE("retractions count <scope> tree since <tick> counts a subtree's retractions from a tick on (M2.348)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips under plans"), "created"));
    const auto a = sh.handle("note plans alpha");
    const auto b = sh.handle("note trips beta");
    const auto id = [](const std::string& out) {
        return out.substr(out.find("claim#") + 6, out.find('\n') - out.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(a)), "retracted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));         // tick 1
    REQUIRE(has(sh.handle("retract " + id(b)), "retracted"));
    CHECK(sh.handle("retractions count plans tree since 1") ==
          "1 claim is retracted in scope#2001 \"plans\" or under it since tick 1\n");
    CHECK(sh.handle("retractions count plans tree since 0") ==
          "2 claims are retracted in scope#2001 \"plans\" or under it\n");
    CHECK(has(sh.handle("retractions count plans tree since x"),
              "usage: retractions count <scope> [tree] [since <tick>]"));
}

TEST_CASE("retractions count <scope> since <tick> counts only the retractions from a tick on (M2.341)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions count <scope> [tree] since <tick>"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    const auto a = sh.handle("note plans alpha");
    const auto b = sh.handle("note plans beta");
    const auto id = [](const std::string& out) {
        return out.substr(out.find("claim#") + 6, out.find('\n') - out.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(a)), "retracted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));         // tick 1
    REQUIRE(has(sh.handle("retract " + id(b)), "retracted"));
    CHECK(sh.handle("retractions count plans since 1") ==
          "1 claim is retracted in scope#2001 \"plans\" since tick 1\n");
    CHECK(sh.handle("retractions count plans since 0") == "2 claims are retracted in scope#2001 \"plans\"\n");
    CHECK(has(sh.handle("retractions count plans since x"), "usage: retractions count <scope> [tree] [since <tick>]"));
    CHECK(has(sh.handle("retractions count plans x"), "usage: retractions count <scope> [tree] [since <tick>]"));
}

TEST_CASE("retractions count <scope> tree counts a subtree's retracted claims (M2.336)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions count <scope> [tree]"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    REQUIRE(has(sh.handle("scope work"), "created"));
    const auto id = [](const std::string& noted) {
        return noted.substr(noted.find("claim#") + 6, noted.find('\n') - noted.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note home lights"))), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note kitchen sink"))), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note work standup"))), "retracted"));
    CHECK(sh.handle("retractions count home tree") == "2 claims are retracted in scope#2001 \"home\" or under it\n");
    CHECK(sh.handle("retractions count home") == "1 claim is retracted in scope#2001 \"home\"\n");
}

TEST_CASE("retractions count <scope> prints only how many claims of a scope are retracted (M2.321)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions count <scope>"));
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    const auto id = [](const std::string& noted) {
        return noted.substr(noted.find("claim#") + 6, noted.find('\n') - noted.find("claim#") - 6);
    };
    CHECK(sh.handle("retractions count plans") == "0 claims are retracted in scope#2001 \"plans\"\n");
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note plans call the bank"))), "retracted"));
    CHECK(sh.handle("retractions count plans") == "1 claim is retracted in scope#2001 \"plans\"\n");
    REQUIRE(has(sh.handle("retract " + id(sh.handle("note plans pay rent"))), "retracted"));
    CHECK(sh.handle("retractions count plans") == "2 claims are retracted in scope#2001 \"plans\"\n");
    CHECK(has(sh.handle("retractions count nowhere"), "no knowledge scope is named"));
}

TEST_CASE("retractions by reason counts the retractions in every readable scope per reason (M2.287)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions by reason ["));
    CHECK(sh.handle("retractions by reason") == "nothing was retracted in the knowledge scopes you can read\n");
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2002"));
    const auto a = sh.handle("note plans call the bank");
    const auto b = sh.handle("note chores sweep");
    const auto id = [](const std::string& noted) {
        return noted.substr(noted.find("claim#") + 6, noted.find('\n') - noted.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(a)), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(b)), "retracted"));
    CHECK(sh.handle("retractions by reason") == "  2 retracted by you\n");
    CHECK(has(sh.handle("retractions by x"), "usage: retractions"));
}

TEST_CASE("retract <claim> and restore <claim> undo a note, each as the user's own Step (M2.130)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retract <claim>"));
    CHECK(has(sh.handle("help"), "restore <claim>"));
    CHECK(has(sh.handle("retract x"), "usage"));
    CHECK(has(sh.handle("restore 5"), "no knowledge claim#5 you can read"));
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    const auto noted = sh.handle("note 2001 call the bank");
    REQUIRE(has(noted, "as claim#"));
    const std::string id = noted.substr(noted.find("claim#") + 6, noted.find('\n') - noted.find("claim#") - 6);
    CHECK(has(sh.handle("restore " + id), "was not retracted"));
    CHECK(has(sh.handle("retract 2001"), "rename"));  // a scope's name changes only by rename

    CHECK(has(sh.handle("retract " + id), "retracted claim#" + id));
    CHECK_FALSE(has(sh.handle("ask 2001"), "call the bank"));
    CHECK(has(sh.handle("retract " + id), "already retracted"));
    auto why = sh.handle("explain");
    CHECK(has(why, "knowledge.retract"));
    CHECK(has(why, "approved by principal 1"));

    const auto restored = sh.handle("restore " + id);
    CHECK(has(restored, "restored claim#" + id + " as claim#"));
    CHECK(has(sh.handle("ask 2001"), "call the bank"));
    why = sh.handle("explain");
    CHECK(has(why, "knowledge.restore"));
    CHECK(has(why, "approved by principal 1"));
    CHECK(has(sh.handle("restore " + id), "cannot be restored"));  // once only

    // A name retracted by rename comes back only by rename.
    REQUIRE(has(sh.handle("rename 2001 trips"), "renamed"));
    CHECK(has(sh.handle("restore 2001"), "is a scope's name; use rename"));
    CHECK(has(sh.handle("audit"), "verified"));
}

TEST_CASE("scope <name> limit <n> creates a scope with a Claim limit, which scopes and note show (M2.131)") {
    Shell sh;
    CHECK(has(sh.handle("scope plans limit 0"), "at least 1"));  // its name is its first Claim
    CHECK(has(sh.handle("scope plans limit x"), "usage"));
    REQUIRE(has(sh.handle("scope plans limit 2"), "created knowledge scope#2001 \"plans\" (limit 2 claims)"));
    REQUIRE(has(sh.handle("scope trips under 2001 limit 3"), "under scope#2001 (limit 3 claims)"));
    CHECK(has(sh.handle("scopes"), "scope#2001 \"plans\": 1 of 2 claims"));
    REQUIRE(has(sh.handle("note 2001 call the bank"), "noted"));
    CHECK(has(sh.handle("note 2001 one more"), "knowledge scope#2001 is full (limit 2 claims)"));
    CHECK(has(sh.handle("scopes"), "scope#2001 \"plans\": 2 of 2 claims"));
    CHECK(has(sh.handle("scopes"), "scope#2002 \"trips\": 1 of 3 claims"));
}

TEST_CASE("scope commands take a scope's name as well as its id (M2.132)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    CHECK(has(sh.handle("note plans call the bank"), "noted in knowledge scope#2001"));
    CHECK(has(sh.handle("ask plans"), "call the bank"));
    CHECK(has(sh.handle("scope trips under plans"), "created knowledge scope#2002 \"trips\" under scope#2001"));
    CHECK(has(sh.handle("rename trips summer"), "renamed knowledge scope#2002 to \"summer\""));
    CHECK(has(sh.handle("ask trips"), "no knowledge scope is named \"trips\""));
    CHECK(has(sh.handle("ask nothing"), "no knowledge scope is named \"nothing\""));

    CHECK(has(sh.handle("ask 2002"), "scope.name: summer"));  // an id still works

    // A closed scope keeps its name; an open scope of the same name wins (M2.172), and two closed
    // ones of one name need an id.
    REQUIRE(has(sh.handle("close summer"), "close knowledge scope#2002"));
    REQUIRE(has(sh.handle("approve"), "closed knowledge scope#2002"));
    CHECK(has(sh.handle("retractions summer"), "scope#2002"));  // only the closed one has it
    REQUIRE(has(sh.handle("scope summer"), "created knowledge scope#2003"));
    CHECK(has(sh.handle("ask summer"), "scope.name: summer"));
    REQUIRE(has(sh.handle("close summer"), "close knowledge scope#2003"));
    REQUIRE(has(sh.handle("approve"), "closed knowledge scope#2003"));
    CHECK(has(sh.handle("retractions summer"), "more than one closed knowledge scope is named \"summer\""));
    REQUIRE(has(sh.handle("close plans"), "close knowledge scope#2001"));
    CHECK(has(sh.handle("cancel"), "nothing ran"));
}

TEST_CASE("scopes marks a scope the last reviews suggested or kept, as reviews does (M2.134)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("scope trips"), "created knowledge scope#2002"));
    CHECK_FALSE(has(sh.handle("scopes"), "in reviews"));
    for (int i = 0; i < 6; ++i) {
        REQUIRE(has(sh.handle("do read 2"), "completed"));
    }
    REQUIRE(has(sh.handle("ask trips"), "scope.name"));  // trips is used, plans is not
    const auto listed = sh.handle("reviews");
    REQUIRE(has(listed, "1. knowledge scope#2001"));
    REQUIRE_FALSE(has(listed, "scope#2002"));
    auto scopes = sh.handle("scopes");
    CHECK(has(scopes, "scope#2001 \"plans\": 1 claim, last used at tick 0, created at tick 0, idle: in reviews"));
    CHECK_FALSE(has(scopes.substr(scopes.find("scope#2002")), "reviews"));
    REQUIRE(has(sh.handle("keep 1"), "kept"));
    scopes = sh.handle("scopes");
    CHECK(has(scopes, "scope#2001 \"plans\": 1 claim, last used at tick 0, created at tick 0, kept in reviews"));
}

TEST_CASE("promote <memory claim> <scope> copies a record into Knowledge, citing it (M2.135)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "promote <claim> <scope>"));
    CHECK(has(sh.handle("promote x plans"), "usage"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // memory claim#1
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    CHECK(has(sh.handle("promote 99 plans"), "no memory claim#99 in your space"));
    CHECK(has(sh.handle("promote 1 nothing"), "no knowledge scope is named"));
    const auto promoted = sh.handle("promote 1 plans");
    REQUIRE(has(promoted, "promoted memory claim#1 into knowledge scope#2001 as claim#"));
    const auto from = promoted.find("as claim#") + 9;
    const std::string copy = promoted.substr(from, promoted.find('\n') - from);
    CHECK(has(sh.handle("why " + copy), "cites claim#1"));
    CHECK(has(sh.handle("explain"), "knowledge.promote"));

    // Forgetting the record while its copy is believed would leave the content in Knowledge.
    CHECK(has(sh.handle("forget 1"), "retract knowledge claim#" + copy));  // offered first (M2.138)
    REQUIRE(has(sh.handle("cancel"), "nothing ran"));
    REQUIRE(has(sh.handle("retract " + copy), "retracted"));
    CHECK_FALSE(has(sh.handle("forget 1"), "retract knowledge claim#"));  // retracted: nothing to offer
    REQUIRE(has(sh.handle("approve"), "forgot memory claim#1"));
    CHECK(has(sh.handle("restore " + copy), "its memory source claim#1 was forgotten"));
    CHECK(has(sh.handle("audit"), "verified"));
}

TEST_CASE("forget offers one approval that retracts believed promoted copies first (M2.138)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // memory claim#1
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope notes"), "created"));
    const auto copy_in = [&](const std::string& scope) {
        const auto out = sh.handle("promote 1 " + scope);
        const auto from = out.find("as claim#") + 9;
        return out.substr(from, out.find('\n') - from);
    };
    const std::string a = copy_in("plans");
    const std::string b = copy_in("notes");
    const auto shown = sh.handle("forget 1");
    CHECK(has(shown, "retract knowledge claim#" + a));
    CHECK(has(shown, "retract knowledge claim#" + b));
    CHECK(shown.find("retract knowledge claim#") < shown.find("forget memory claim#1"));  // copies first
    CHECK(has(shown, "approve"));
    REQUIRE(has(sh.handle("cancel"), "nothing ran"));
    CHECK(has(sh.handle("ask plans"), "claim#" + a));  // cancel retracted nothing

    REQUIRE(has(sh.handle("forget 1"), "approve"));
    const auto done = sh.handle("approve");
    CHECK(has(done, "retracted claim#" + a));
    CHECK(has(done, "retracted claim#" + b));
    CHECK(has(done, "forgot memory claim#1"));
    CHECK_FALSE(has(sh.handle("ask plans"), "claim#" + a));
    const auto explained = sh.handle("explain");
    CHECK(has(explained, "knowledge.retract"));
    CHECK(has(explained, "memory.forget"));
    CHECK(has(sh.handle("restore " + a), "its memory source claim#1 was forgotten"));
    CHECK(has(sh.handle("audit"), "verified"));
}

TEST_CASE("drop of a suggested record is refused while a promoted copy is believed (M2.135)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // memory claim#1
    REQUIRE(has(sh.handle("scope plans"), "created"));
    const auto promoted = sh.handle("promote 1 plans");
    REQUIRE(has(promoted, "as claim#"));
    const auto from = promoted.find("as claim#") + 9;
    const std::string copy = promoted.substr(from, promoted.find('\n') - from);
    for (int i = 0; i < 7; ++i) {
        REQUIRE(has(sh.handle("do read 2"), "completed"));
    }
    const auto listed = sh.handle("reviews");
    const auto at = listed.find(". memory claim#1 ");
    REQUIRE(at != std::string::npos);
    const std::string n = listed.substr(listed.rfind('\n', at) + 1, at - listed.rfind('\n', at) - 1);
    CHECK(has(sh.handle("drop " + n), "promoted into knowledge as claim#" + copy + "; retract it first"));
    REQUIRE(has(sh.handle("retract " + copy), "retracted"));
    REQUIRE(has(sh.handle("reviews"), ". memory claim#1 "));
    CHECK(has(sh.handle("drop " + n), "approve"));
}

TEST_CASE("why on a retraction says it was never believed (review of #695)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("rename 2001 trips"), "renamed"));
    const auto chain = sh.handle("why 2001");
    const auto at = chain.find("retracted by claim#");
    REQUIRE(at != std::string::npos);
    const auto from = at + 19;
    const std::string marker = chain.substr(from, chain.find_first_not_of("0123456789", from) - from);
    const auto shown = sh.handle("why " + marker);
    CHECK(has(shown, "the retraction of claim#2001, never believed"));
    CHECK_FALSE(has(shown, ", believed"));
    CHECK(has(sh.handle("ask 2001"), "scope.name: trips"));
    const auto current = sh.handle("ask 2001");
    const auto id_at = current.find("claim#") + 6;
    const std::string id = current.substr(id_at, current.find(' ', id_at) - id_at);
    CHECK(has(sh.handle("why " + id), ", believed"));
}

TEST_CASE("restore never brings back an old scope name beside the current one (review of #696)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("rename 2001 trips"), "renamed"));
    REQUIRE(has(sh.handle("rename 2001 plans"), "renamed"));
    CHECK(has(sh.handle("restore 2001"), "use rename"));  // the same value as the current name
    REQUIRE(has(sh.handle("rename 2001 chores"), "renamed knowledge scope#2001 to \"chores\""));
    const auto held = sh.handle("ask 2001");
    CHECK(has(held, "scope.name: chores"));
    CHECK_FALSE(has(held, "scope.name: plans"));
    CHECK(has(sh.handle("scopes"), "scope#2001 \"chores\": 1 claim"));
}

TEST_CASE("history lists typed commands with their tick and the Governor's decisions (M2.136)") {
    Shell sh;
    CHECK(has(sh.handle("history"), "no intents yet"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("note plans call the bank"), "noted"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    const auto listed = sh.handle("history");
    CHECK(has(listed, "#1 read object#1"));
    CHECK(has(listed, "typed commands:"));
    CHECK(has(listed,
              "scope: create knowledge scope \"plans\": Allowed knowledge.create_scope, Allowed knowledge.assert"));
    CHECK(has(listed, "note: in knowledge scope#2001: Allowed knowledge.assert"));
    CHECK(has(listed, "share: memory claim#1 with principal#7:"));
    CHECK(listed.find("scope: create") < listed.find("note: in"));  // in the order typed
    CHECK(has(sh.handle("rename 9999 x"), "no knowledge scope#9999"));
    CHECK_FALSE(has(sh.handle("history"), "rename:"));  // refused before any decision: not listed
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    const auto after = sh.handle("history");
    const auto share = after.substr(after.find("share: memory claim#1"));
    CHECK_FALSE(has(share, "object.read"));  // a later goal's decisions are not the share's
}

TEST_CASE("help <command> shows one command's usage, what it changes and its contracts (M2.137)") {
    Shell sh;
    CHECK(has(sh.handle("help nothing"), "no command nothing; type help"));
    CHECK(has(sh.handle("help ls"), "  ls "));  // a read-only command: its help line
    const auto rename = sh.handle("help rename");
    CHECK(has(rename, "usage: rename <scope> <name>"));
    CHECK(has(rename, "changes:"));
    CHECK(has(rename, "contracts: knowledge.retract, knowledge.assert"));
    const std::vector<std::string> changing{"share",   "unshare", "scope",  "note",  "rename", "retract",
                                            "restore", "promote", "forget", "close", "drop",   "approve"};
    for (const auto& c : changing) {
        CAPTURE(c);
        const auto shown = sh.handle("help " + c);
        REQUIRE(has(shown, "usage: "));
        // Every contract named is one the Governor knows.
        const auto at = shown.find("contracts: ");
        REQUIRE(at != std::string::npos);
        std::string list = shown.substr(at + 11, shown.find('\n', at) - at - 11);
        for (std::size_t from = 0; from < list.size();) {
            const auto end = std::min(list.find(", ", from), list.size());
            const std::string contract = list.substr(from, end - from);
            if (contract.find('.') != std::string::npos) {
                CHECK_FALSE(has(sh.handle("audit " + contract), "no contract named"));
            }
            from = end + 2;
        }
    }
}

TEST_CASE("history never shows a later command's audit records under a typed command (review of #701)") {
    Shell sh;
    for (int i = 0; i < 7; ++i) {
        REQUIRE(has(sh.handle("do read 1"), "completed"));
    }
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("reviews"), "1. memory claim#"));
    REQUIRE(has(sh.handle("drop 1"), "approve"));  // its precheck is audited
    REQUIRE(has(sh.handle("cancel"), "nothing ran"));
    REQUIRE(has(sh.handle("model use completer 1"), "completer v1 is active"));
    const auto listed = sh.handle("history");
    const auto start = listed.find("share: memory claim#1");
    REQUIRE(start != std::string::npos);
    const auto share = listed.substr(start, listed.find('\n', start) - start);
    CHECK(has(share, "memory.share"));
    CHECK_FALSE(has(share, "Prechecked"));  // the drop's precheck is not the share's
    CHECK_FALSE(has(share, "model"));       // nor is the model activation
    CHECK_FALSE(has(share, ", "));          // one decision: the share's own
}

TEST_CASE("scopes shows a snoozed scope as snoozed until its tick, not as kept (review of #699)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    for (int i = 0; i < 6; ++i) {
        REQUIRE(has(sh.handle("do read 2"), "completed"));
    }
    REQUIRE(has(sh.handle("reviews"), "1. knowledge scope#2001"));
    REQUIRE(has(sh.handle("snooze 1 10"), "snoozed"));
    const auto scopes = sh.handle("scopes");
    CHECK(has(scopes, "snoozed in reviews until tick 16"));
    CHECK_FALSE(has(scopes, "kept in reviews"));
}

TEST_CASE("a restored promoted copy keeps its Memory source, so a forget cannot be undone (review of #700)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // memory claim#1
    REQUIRE(has(sh.handle("scope plans"), "created"));
    const auto id_after = [](const std::string& out, const std::string& marker) {
        const auto from = out.find(marker) + marker.size();
        return out.substr(from, out.find_first_not_of("0123456789", from) - from);
    };
    const std::string a = id_after(sh.handle("promote 1 plans"), "as claim#");
    REQUIRE(has(sh.handle("retract " + a), "retracted"));
    const std::string b = id_after(sh.handle("restore " + a), "as claim#");  // allowed: record 1 still there
    REQUIRE_FALSE(b.empty());
    CHECK(has(sh.handle("forget 1"), "retract knowledge claim#" + b));  // the restored copy is guarded
    REQUIRE(has(sh.handle("cancel"), "nothing ran"));
    REQUIRE(has(sh.handle("retract " + b), "retracted"));
    REQUIRE(has(sh.handle("forget 1"), "approve"));
    REQUIRE(has(sh.handle("approve"), "forgot memory claim#1"));
    CHECK(has(sh.handle("restore " + b), "its memory source claim#1 was forgotten"));
    CHECK(has(sh.handle("restore " + a), "cannot be restored"));  // already restored once, and its source is gone
}

TEST_CASE("unshare all shows each grant's last recall in its plan (M2.169)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("do read 3"), "completed"));  // moves the clock to tick 3
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77});
    const auto shown = sh.handle("unshare all 7");
    CHECK(has(shown, "memory claim#1 (last recalled at tick 3)"));
    CHECK(has(shown, "memory claim#2 (last recalled at tick 3)"));
    CHECK(has(sh.handle("cancel"), "cancel"));
    REQUIRE(has(sh.handle("do read 4"), "completed"));
    REQUIRE(has(sh.handle("share 4 8"), "shared"));
    CHECK(has(sh.handle("unshare all 8"), "memory claim#4 (never recalled)"));
}

TEST_CASE("records shows the user's last recall of each record (M2.170)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // the goal itself uses its record
    REQUIRE(has(sh.handle("remember buy milk"), "remembered"));
    CHECK(has(sh.handle("records"),
              "claim#1 intent, recorded at tick 1, 80 bytes, not shared, last recalled at tick 1\n"));
    CHECK(has(sh.handle("records"), " note, recorded at tick 1, 80 bytes, not shared, never recalled\n"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // moves the clock
    REQUIRE(has(sh.handle("recall 1"), "recalled at tick 2"));
    CHECK(has(sh.handle("records"),
              "claim#1 intent, recorded at tick 1, 80 bytes, not shared, last recalled at tick 2\n"));
}

TEST_CASE("note refuses an exact duplicate of a believed note in that scope (M2.171)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("scope other"), "created knowledge scope#2002"));
    const auto first = sh.handle("note plans ship friday");
    REQUIRE(has(first, "noted in knowledge scope#2001 as claim#"));
    const std::string id = first.substr(first.find("claim#") + 6, first.find('\n') - first.find("claim#") - 6);
    CHECK(has(sh.handle("note plans ship friday"), "already noted in knowledge scope#2001 as claim#" + id + "\n"));
    CHECK(has(sh.handle("note plans ship monday"), "noted in knowledge scope#2001"));
    CHECK(has(sh.handle("note other ship friday"), "noted in knowledge scope#2002"));  // another scope
    // Once retracted it is no longer believed, so noting it again is allowed; its restored copy
    // then counts as the believed duplicate.
    REQUIRE(has(sh.handle("retract " + id), "retracted"));
    const auto again = sh.handle("note plans ship friday");
    REQUIRE(has(again, "noted in knowledge scope#2001 as claim#"));
    const std::string id2 = again.substr(again.find("claim#") + 6, again.find('\n') - again.find("claim#") - 6);
    REQUIRE(has(sh.handle("retract " + id2), "retracted"));
    const auto restored = sh.handle("restore " + id);
    REQUIRE(has(restored, "restored"));
    CHECK(has(sh.handle("note plans ship friday"), "already noted in knowledge scope#2001"));
}

TEST_CASE("scope and rename refuse a name an open scope already has (M2.172)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("scope trips"), "created knowledge scope#2002"));
    CHECK(has(sh.handle("scope plans"), "knowledge scope#2001 is already named \"plans\"\n"));
    CHECK(has(sh.handle("rename 2002 plans"), "knowledge scope#2001 is already named \"plans\"\n"));
    CHECK(has(sh.handle("scopes"), "\"trips\""));
    CHECK(has(sh.handle("rename 2002 travel"), "renamed"));
    CHECK(has(sh.handle("scope trips"), "created knowledge scope#2003"));  // the old name is free again
}

TEST_CASE("scopes by use lists open scopes, most recently used first (M2.173)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes by use"));
    CHECK(has(sh.handle("scopes by use"), "no knowledge scopes"));
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("scope trips"), "created knowledge scope#2002"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // moves the clock
    REQUIRE(has(sh.handle("note plans call the bank"), "noted"));
    const auto listed = sh.handle("scopes by use");
    const auto plans = listed.find("scope#2001");
    const auto trips = listed.find("scope#2002");
    REQUIRE(plans != std::string::npos);
    REQUIRE(trips != std::string::npos);
    CHECK(plans < trips);
    CHECK(has(listed, "\"plans\": 2 claims, last used at tick 1\n"));
    CHECK(has(sh.handle("scopes by"), "no knowledge scope is named \"by\""));
    CHECK(has(
        sh.handle("scopes by use now"),
        "usage: scopes [<scope> | by use | by size | by age | since <tick> | empty [since <tick> | under <scope>]]"));
}

TEST_CASE("records by use lists records least recently recalled first (M2.174)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records [<kind>] by use"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));           // claim#1, used at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));           // claim#2, used at tick 2
    REQUIRE(has(sh.handle("remember buy milk"), "remembered"));  // never recalled
    REQUIRE(has(sh.handle("do read 3"), "completed"));
    REQUIRE(has(sh.handle("recall 1"), "recalled at tick"));  // claim#1 now the most recent
    const auto listed = sh.handle("records by use");
    const auto note = listed.find(" note,");
    const auto two = listed.find("claim#2 ");
    const auto one = listed.find("claim#1 ");
    REQUIRE(note != std::string::npos);
    REQUIRE(two != std::string::npos);
    REQUIRE(one != std::string::npos);
    CHECK(note < two);
    CHECK(two < one);
    CHECK(has(sh.handle("records by use now"), "usage: records [<kind>] [by use]"));
}

TEST_CASE("forget all <kind> shows each record's last recall in its plan (M2.175)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));
    REQUIRE(has(sh.handle("remember call the bank"), "remembered"));
    const auto notes = sh.handle("records note");
    const auto first = notes.find("claim#") + 6;
    const std::string a = notes.substr(first, notes.find(' ', first) - first);
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // moves the clock
    REQUIRE(has(sh.handle("recall " + a), "recalled at tick"));
    const auto shown = sh.handle("forget all note");
    CHECK(has(shown, "forget memory claim#" + a + " (last recalled at tick 2)"));
    CHECK(has(shown, " (never recalled)"));
    CHECK(has(sh.handle("cancel"), "nothing ran"));
}

TEST_CASE("note says how much room a limited scope has left (M2.176)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans limit 3"), "created"));
    REQUIRE(has(sh.handle("scope open"), "created"));
    CHECK(has(sh.handle("note plans call the bank"), " (2 of 3 claims used)\n"));
    CHECK(has(sh.handle("note plans pay rent"), " (3 of 3 claims used)\n"));
    const auto unlimited = sh.handle("note open anything");
    CHECK(has(unlimited, "noted in knowledge scope#2002 as claim#"));
    CHECK_FALSE(has(unlimited, "claims used"));
}

TEST_CASE("history <command> lists only one typed command's entries (M2.177)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history <command>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("note plans call the bank"), "noted"));
    REQUIRE(has(sh.handle("share 1 8"), "shared"));
    const auto shares = sh.handle("history share");
    CHECK(has(shares, "share: memory claim#1 with principal#7"));
    CHECK(has(shares, "share: memory claim#1 with principal#8"));
    CHECK_FALSE(has(shares, "note:"));
    CHECK_FALSE(has(shares, "read object#1"));  // intents are not typed commands
    CHECK(has(sh.handle("history note"), "note: in knowledge scope#"));
    CHECK(has(sh.handle("history forget all"), "no forget all commands in history"));
}

TEST_CASE("shares says how many grants have ended but await the expiry sweep (M2.178)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7 until 4"), "shared"));
    REQUIRE(has(sh.handle("share 2 8 until 4"), "shared"));
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    CHECK_FALSE(has(sh.handle("shares"), "ended"));
    for (int i = 0; i < 3; ++i) {
        REQUIRE(has(sh.handle("do read 3"), "completed"));  // past tick 4
    }
    const auto listed = sh.handle("shares");
    CHECK(has(listed, "claim#2 with principal#7"));
    CHECK_FALSE(has(listed, "claim#1 with principal#7"));
    CHECK(has(listed, "(2 grants have ended and await the expiry sweep; recall no longer sees them)"));
    CHECK(has(sh.handle("shares 7"), "(1 grant has ended and awaits"));
    const auto eight = sh.handle("shares 8");
    CHECK(has(eight, "nothing shared with principal#8"));
    CHECK(has(eight, "(1 grant has ended"));
}

TEST_CASE("shares by use lists grants least recently recalled first (M2.179)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares [<principal>] by use"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    REQUIRE(has(sh.handle("do read 3"), "completed"));
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77});
    const auto listed = sh.handle("shares by use");
    const auto eight = listed.find("with principal#8");
    const auto seven = listed.find("with principal#7");
    REQUIRE(eight != std::string::npos);
    REQUIRE(seven != std::string::npos);
    CHECK(eight < seven);  // never recalled before recalled
    CHECK(has(sh.handle("shares by use now"),
              "usage: shares [<principal> | by use | since <tick> | expiring before <tick>]"));
}

TEST_CASE("remember <text> until <tick> keeps a note that Memory erases at that tick (M2.180)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "remember <text> [as <kind>] [until <tick>]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // the clock at tick 1
    CHECK(has(sh.handle("remember pay rent until 1"), "tick 1 has passed"));
    CHECK(has(sh.handle("remember pay rent until x"), "usage: remember <text> [as <kind>] [until <tick>]"));
    const auto kept = sh.handle("remember pay rent until 5");
    CHECK(has(kept, "remembered as memory claim#"));
    CHECK(has(kept, ", until tick 5\n"));
    CHECK(has(sh.handle("records note"), ", expires at tick 5"));
    CHECK(has(sh.handle("find rent"), "pay rent"));
}

TEST_CASE("history since <tick> lists only the typed commands from that tick on (M2.181)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history since <tick>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));  // at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));  // at tick 2
    const auto recent = sh.handle("history since 2");
    CHECK(has(recent, "principal#8"));
    CHECK_FALSE(has(recent, "principal#7"));
    CHECK_FALSE(has(recent, "read object#"));
    CHECK(has(sh.handle("history since 0"), "principal#7"));
    CHECK(has(sh.handle("history since 9"), "no typed commands since tick 9"));
    CHECK(has(sh.handle("history since x"), "usage: history since <tick>"));
}

TEST_CASE("records <kind> by use lists one kind, least recently recalled first (M2.182)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records [<kind>] by use"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));
    REQUIRE(has(sh.handle("remember call the bank"), "remembered"));
    const auto notes = sh.handle("records note");
    const auto first = notes.find("claim#") + 6;
    const std::string a = notes.substr(first, notes.find(' ', first) - first);
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("recall " + a), "recalled at tick"));  // `a` is now the most recent
    const auto listed = sh.handle("records note by use");
    CHECK_FALSE(has(listed, " intent,"));
    const auto recalled = listed.find("claim#" + a + " ");
    const auto never = listed.find("never recalled");
    REQUIRE(recalled != std::string::npos);
    REQUIRE(never != std::string::npos);
    CHECK(never < recalled);
    CHECK(has(sh.handle("records task by use"), "no memory records of kind \"task\""));
}

TEST_CASE("scopes shows how many claims each scope has retracted (M2.183)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2001"));
    const auto noted = sh.handle("note plans call the bank");
    REQUIRE(has(noted, "as claim#"));
    const auto from = noted.find("claim#") + 6;
    const std::string id = noted.substr(from, noted.find('\n') - from);
    CHECK_FALSE(has(sh.handle("scopes"), "retracted"));
    REQUIRE(has(sh.handle("retract " + id), "retracted"));
    CHECK(has(sh.handle("scopes"), "scope#2001 \"plans\": 1 claim, 1 retracted"));
}

TEST_CASE("scopes by use shows each scope's claims and limit (M2.184)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans limit 3"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("scope trips"), "created knowledge scope#2002"));
    const auto listed = sh.handle("scopes by use");
    CHECK(has(listed, "scope#2001 \"plans\": 1 of 3 claims, "));
    CHECK(has(listed, "scope#2002 \"trips\": 1 claim, "));
}

TEST_CASE("why <claim> for a note says which typed command wrote it and when (M2.185)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    const auto noted = sh.handle("note plans call the bank");
    const auto from = noted.find("claim#") + 6;
    const std::string id = noted.substr(from, noted.find('\n') - from);
    CHECK(has(sh.handle("why " + id), "  written by \"note: in knowledge scope#2001\" at tick 1\n"));
}

TEST_CASE("kinds shows a kind's retention when one is set (M2.186)") {
    Shell sh;
    REQUIRE(has(sh.handle("remember call the bank"), "remembered"));
    REQUIRE(has(sh.handle("remember buy milk as errand"), "remembered"));
    aios::shell::ShellTestAccess::set_retention(sh, "errand", 50);
    const std::string out = sh.handle("kinds");
    CHECK(has(out, "  errand: 1 record, 82 bytes, never recalled, expires 50 ticks after recording"));
    CHECK(has(out, "  note: 1 record,"));
    CHECK_FALSE(has(out, "  note: 1 record, expires"));
}

TEST_CASE("shared by use lists what is shared with the user, least recently recalled first (M2.188)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shared by use"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    aios::shell::ShellTestAccess::share_into_user(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77},
                                                  aios::core::ClaimId{900}, "secret plan", std::nullopt);
    aios::shell::ShellTestAccess::share_into_user(sh, aios::core::PrincipalId{8}, aios::core::ObjectId{88},
                                                  aios::core::ClaimId{910}, "lunch at noon", std::nullopt);
    REQUIRE(has(sh.handle("recall 900"), "secret plan"));
    const auto listed = sh.handle("shared by use");
    const auto never = listed.find("claim#910 from principal#8, note, recorded at tick 1, never recalled\n");
    const auto used = listed.find("claim#900 from principal#7, note, recorded at tick 1, last recalled at tick 1\n");
    REQUIRE(never != std::string::npos);
    REQUIRE(used != std::string::npos);
    CHECK(never < used);
    CHECK_FALSE(has(listed, "secret plan"));
    CHECK_FALSE(has(sh.handle("shared"), "recalled"));  // plain `shared` is unchanged
    CHECK(has(sh.handle("shared by"), "usage: shared [by use | from <principal> | since <tick>]"));
}

TEST_CASE("records since <tick> lists only records recorded at or after that tick (M2.189)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records [<kind>] since <tick>"));
    REQUIRE(has(sh.handle("remember call the bank"), "remembered"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));                // tick 1
    REQUIRE(has(sh.handle("remember buy milk"), "remembered"));       // tick 1
    const auto all = sh.handle("records since 0");
    CHECK(has(all, "recorded at tick 0"));
    CHECK(has(all, "recorded at tick 1"));
    const auto later = sh.handle("records since 1");
    CHECK_FALSE(has(later, "recorded at tick 0"));
    CHECK(has(later, "note, recorded at tick 1"));
    CHECK(has(sh.handle("records since 9"), "no memory records since tick 9"));
    CHECK(has(sh.handle("records since x"), "usage: records since <tick>"));
}

TEST_CASE("unshare <claim> ends every grant of a record in one Step (M2.190)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "unshare <claim>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 1 8"), "shared"));
    const auto out = sh.handle("unshare 1");
    CHECK(has(out, "stopped sharing memory claim#1 with principal#7\n"));
    CHECK(has(out, "stopped sharing memory claim#1 with principal#8\n"));
    CHECK(has(sh.handle("records"), "claim#1 intent, recorded at tick 1, 80 bytes, not shared"));
    const auto history = sh.handle("history unshare");
    CHECK(has(history, "unshare: memory claim#1 from everyone: Allowed memory.unshare, Allowed memory.unshare"));
    CHECK(has(sh.handle("unshare 1"), "memory claim#1 is not shared; nothing changed"));
    CHECK(has(sh.handle("unshare 99"), "no memory claim#99 in your space"));
}

TEST_CASE("why scope <scope> says which typed command created it, when, and its parent (M2.191)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "why scope <scope>"));
    REQUIRE(has(sh.handle("scope plans"), "created"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("scope trips under plans"), "created"));
    const auto top = sh.handle("why scope plans");
    CHECK(has(top, "a top-level scope\n"));
    CHECK(has(top, R"(  created at tick 0 by the typed command scope: create knowledge scope "plans")"));
    const auto child = sh.handle("why scope trips");
    CHECK(has(child, ", under "));
    CHECK(has(child, "plans"));
    CHECK(has(child, "  created at tick 1 by the typed command scope: "));
    CHECK(has(sh.handle("why scope nope"), "nope"));
    CHECK(has(sh.handle("why x"), "usage: why <claim id> | why scope <scope>"));
}

TEST_CASE("find <word> also lists believed knowledge notes that mention it, after memory (M2.192)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "then knowledge notes"));
    REQUIRE(has(sh.handle("remember call the Bank"), "remembered"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("note plans bank opens at nine"), "noted"));
    REQUIRE(has(sh.handle("note plans buy milk"), "noted"));
    const auto out = sh.handle("find bank");
    const auto memory = out.find("note: call the Bank");
    const auto knowledge = out.find("knowledge notes:\n");
    REQUIRE(memory != std::string::npos);
    REQUIRE(knowledge != std::string::npos);
    CHECK(memory < knowledge);
    CHECK(has(out, "in scope#2001 \"plans\": bank opens at nine\n"));
    CHECK_FALSE(has(out, "buy milk"));
    const auto only_notes = sh.handle("find milk");
    CHECK(has(only_notes, "knowledge notes:\n"));
    CHECK_FALSE(has(only_notes, "count as used"));
}

TEST_CASE("records shows what each record counts against the space quota (M2.193)") {
    Shell sh;
    REQUIRE(has(sh.handle("remember a"), "remembered"));
    REQUIRE(has(sh.handle("remember a much longer note to keep"), "remembered"));
    const auto usage = sh.handle("usage");
    const auto listed = sh.handle("records");
    // The two sizes differ by the text's extra length, and add up to what `usage` reports.
    std::vector<std::uint64_t> sizes;
    for (std::size_t at = listed.find(" bytes"); at != std::string::npos; at = listed.find(" bytes", at + 1)) {
        const std::size_t from = listed.rfind(", ", at) + 2;
        sizes.push_back(std::stoull(listed.substr(from, at - from)));
    }
    REQUIRE(sizes.size() == 2);
    CHECK(sizes[1] - sizes[0] == std::string("a much longer note to keep").size() - 1);
    CHECK(has(usage, "2 records, " + std::to_string(sizes[0] + sizes[1]) + " bytes"));
}

TEST_CASE("kinds shows the bytes each kind's records take together (M2.194)") {
    Shell sh;
    REQUIRE(has(sh.handle("remember buy milk"), "remembered"));
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));
    REQUIRE(has(sh.handle("declare errand"), "declared"));
    const auto listed = sh.handle("kinds");
    CHECK(has(listed, "  note: 2 records, 160 bytes,"));  // 80 bytes each, as `records` shows
    CHECK(has(listed, "  errand: 0 records\n"));
    CHECK_FALSE(has(listed, " 0 bytes"));
}

TEST_CASE("scopes shows the tick each scope was created at (M2.195)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("scope trips under plans"), "created"));
    const auto listed = sh.handle("scopes");
    CHECK(has(listed, "scope#2001 \"plans\": 1 claim, last used at tick 0, created at tick 0\n"));
    CHECK(has(listed, "scope#2002 \"trips\": 1 claim, last used at tick 1, created at tick 1\n"));
}

TEST_CASE("history refused lists only typed commands with a Denied decision (M2.196)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history refused"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    CHECK(has(sh.handle("history refused"), "the Governor refused none of your typed commands"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));  // its root is revoked
    const auto listed = sh.handle("history refused");
    CHECK(has(listed, "note: in knowledge scope#2001: Denied ("));
    CHECK_FALSE(has(listed, "scope: create"));  // allowed commands are left out
    CHECK_FALSE(has(listed, "no intents yet"));
}

TEST_CASE("shared from <principal> lists only what one principal shares with the user (M2.197)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shared from <principal>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    aios::shell::ShellTestAccess::share_into_user(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77},
                                                  aios::core::ClaimId{900}, "secret plan", std::nullopt);
    aios::shell::ShellTestAccess::share_into_user(sh, aios::core::PrincipalId{8}, aios::core::ObjectId{88},
                                                  aios::core::ClaimId{910}, "lunch at noon", std::nullopt);
    const auto seven = sh.handle("shared from 7");
    CHECK(has(seven, "claim#900 from principal#7"));
    CHECK_FALSE(has(seven, "principal#8"));
    CHECK(has(sh.handle("shared from 9"), "principal#9 shares nothing with you"));
    CHECK(has(sh.handle("shared from x"), "usage: shared [by use | from <principal> | since <tick>]"));
}

TEST_CASE("records shared lists only records shared with someone now (M2.198)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records shared"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // claim#1
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // claim#2
    CHECK(has(sh.handle("records shared"), "none of your memory records is shared now"));
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("share 1 8 until 3"), "shared"));
    auto listed = sh.handle("records shared");
    CHECK(has(listed, "claim#1 intent"));
    CHECK(has(listed, "claim#2 intent"));
    REQUIRE(has(sh.handle("do read 3"), "completed"));  // tick 3: the grant of claim#1 has ended
    listed = sh.handle("records shared");
    CHECK_FALSE(has(listed, "claim#1 intent"));
    CHECK(has(listed, "claim#2 intent, recorded at tick 2"));
}

TEST_CASE("records by size lists the user's records largest first (M2.199)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records [<kind>] by size"));
    REQUIRE(has(sh.handle("remember a"), "remembered"));
    REQUIRE(has(sh.handle("remember a much longer note to keep"), "remembered"));
    REQUIRE(has(sh.handle("remember medium note"), "remembered"));
    const auto listed = sh.handle("records by size");
    std::vector<std::uint64_t> sizes;
    for (std::size_t at = listed.find(" bytes"); at != std::string::npos; at = listed.find(" bytes", at + 1)) {
        const std::size_t from = listed.rfind(", ", at) + 2;
        sizes.push_back(std::stoull(listed.substr(from, at - from)));
    }
    REQUIRE(sizes.size() == 3);
    CHECK(sizes[0] > sizes[1]);
    CHECK(sizes[1] > sizes[2]);
}

TEST_CASE("kinds by size lists kinds by the bytes their records take, largest first (M2.200)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds by size"));
    REQUIRE(has(sh.handle("remember a as alpha"), "remembered"));
    REQUIRE(has(sh.handle("remember one fairly long note as zulu"), "remembered"));
    REQUIRE(has(sh.handle("remember another fairly long note as zulu"), "remembered"));
    const auto listed = sh.handle("kinds by size");
    const auto zulu = listed.find("  zulu: 2 records");
    const auto alpha = listed.find("  alpha: 1 record");
    REQUIRE(zulu != std::string::npos);
    REQUIRE(alpha != std::string::npos);
    CHECK(zulu < alpha);
    const auto plain = sh.handle("kinds");
    CHECK(plain.find("  alpha:") < plain.find("  zulu:"));  // by name, as before
    CHECK(has(
        sh.handle("kinds by"),
        "usage: kinds [by size | by use | by age | empty [count | by age] [since <tick>] | since <tick> [by size]]"));
}

TEST_CASE("history <command> since <tick> combines the command and tick filters (M2.201)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history <command> [since <tick>]"));
    REQUIRE(has(sh.handle("remember first"), "remembered"));   // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));         // tick 1
    REQUIRE(has(sh.handle("remember second"), "remembered"));  // tick 1
    REQUIRE(has(sh.handle("scope plans"), "created"));         // tick 1
    const auto listed = sh.handle("history remember since 1");
    CHECK(has(listed, "tick 1 remember:"));
    CHECK_FALSE(has(listed, "tick 0 remember:"));
    CHECK_FALSE(has(listed, "scope:"));
    CHECK(has(sh.handle("history remember since 5"), "no remember commands since tick 5"));
    CHECK(has(sh.handle("history remember since x"), "usage: history <command> since <tick>"));
}

TEST_CASE("why <claim> for a memory record names the typed command that recorded it (M2.202)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1; claim#1 comes from a goal
    const auto kept = sh.handle("remember pay rent");
    const auto from = kept.find("claim#") + 6;
    const std::string id = kept.substr(from, kept.find('\n') - from);
    CHECK(has(sh.handle("why " + id), "  recorded by the typed command remember: a note in your memory at tick 1\n"));
    CHECK_FALSE(has(sh.handle("why 1"), "recorded by the typed command"));
}

TEST_CASE("scopes since <tick> lists only scopes created at or after that tick (M2.203)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes since <tick>"));
    REQUIRE(has(sh.handle("scope plans"), "created"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("scope trips"), "created"));
    const auto listed = sh.handle("scopes since 1");
    CHECK(has(listed, "\"trips\""));
    CHECK_FALSE(has(listed, "\"plans\""));
    CHECK(has(sh.handle("scopes since 0"), "\"plans\""));
    CHECK(has(sh.handle("scopes since 9"), "no knowledge scopes created since tick 9"));
    CHECK(has(sh.handle("scopes since x"), "usage: scopes since <tick>"));
}

TEST_CASE("shares by age since <tick> lists only the live grants made from a tick on, oldest first (M2.275)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares by age since <tick>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 8"), "shared"));     // granted at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 8"), "shared"));     // granted at tick 2
    REQUIRE(has(sh.handle("do read 3"), "completed"));  // tick 3
    REQUIRE(has(sh.handle("share 3 7"), "shared"));     // granted at tick 3
    const auto out = sh.handle("shares by age since 2");
    CHECK_FALSE(has(out, "claim#1 "));
    CHECK(has(out, "claim#2 with principal#8, granted at tick 2"));
    CHECK(has(out, "claim#3 with principal#7, granted at tick 3"));
    CHECK(out.find("claim#2 ") < out.find("claim#3 "));
    CHECK(has(sh.handle("shares by age since 9"), "nothing shared since tick 9"));
    CHECK(has(sh.handle("shares by age since x"), "usage: shares by age [since <tick>]"));
}

TEST_CASE("shares <principal> by age lists one principal's live grants oldest first (M2.272)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares [<principal>] by age"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 7"), "shared"));     // granted at tick 2
    REQUIRE(has(sh.handle("share 1 8"), "shared"));     // another principal
    REQUIRE(has(sh.handle("do read 3"), "completed"));  // tick 3
    REQUIRE(has(sh.handle("share 1 7"), "shared"));     // granted at tick 3
    const auto out = sh.handle("shares 7 by age");
    CHECK(has(out, "claim#2 with principal#7, granted at tick 2"));
    CHECK(has(out, "claim#1 with principal#7, granted at tick 3"));
    CHECK(out.find("claim#2 ") < out.find("claim#1 "));
    CHECK_FALSE(has(out, "principal#8"));
    CHECK(has(sh.handle("shares 9 by age"), "nothing shared with principal#9"));
}

TEST_CASE("shares by age lists live grants oldest first with the tick each was made (M2.271)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "] by age  list your live grants"));
    CHECK(has(sh.handle("shares by age"), "nothing shared"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 8"), "shared"));     // granted at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 7"), "shared"));     // granted at tick 2
    const auto plain = sh.handle("shares");
    REQUIRE(plain.find("principal#7") < plain.find("principal#8"));  // by principal otherwise
    const auto out = sh.handle("shares by age");
    CHECK(has(out, "claim#1 with principal#8, granted at tick 1"));
    CHECK(has(out, "claim#2 with principal#7, granted at tick 2"));
    CHECK(out.find("claim#1 ") < out.find("claim#2 "));
}

TEST_CASE("shares <principal> since <tick> lists one principal's grants made from a tick on (M2.285)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));     // granted at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 7"), "shared"));     // granted at tick 2
    REQUIRE(has(sh.handle("share 2 8"), "shared"));     // another principal
    const auto out = sh.handle("shares 7 since 2");
    CHECK(has(out, "claim#2 with principal#7, granted at tick 2"));
    CHECK_FALSE(has(out, "claim#1 "));
    CHECK_FALSE(has(out, "principal#8"));
    CHECK(has(sh.handle("shares 7 since 9"), "nothing shared since tick 9"));
    CHECK(has(sh.handle("shares 7 since x"), "usage: shares <principal> since <tick>"));
}

TEST_CASE("shares since <tick> lists only grants made at or after that tick (M2.204)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares [<principal>] since <tick>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));     // granted at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 8"), "shared"));     // granted at tick 2
    const auto listed = sh.handle("shares since 2");
    CHECK(has(listed, "claim#2 with principal#8, granted at tick 2"));
    CHECK_FALSE(has(listed, "claim#1 with principal#7"));
    CHECK(has(sh.handle("shares since 9"), "nothing shared since tick 9"));
    CHECK(has(sh.handle("shares since x"),
              "usage: shares [<principal> | by use | since <tick> | expiring before <tick>]"));
}

TEST_CASE("shares expiring before <tick> lists grants ending before a tick, soonest first (M2.246)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares expiring before <tick>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("do read 3"), "completed"));
    REQUIRE(has(sh.handle("share 1 7 until 50"), "shared"));
    REQUIRE(has(sh.handle("share 2 8 until 20"), "shared"));
    REQUIRE(has(sh.handle("share 3 9"), "shared"));  // no end: never expiring
    const auto out = sh.handle("shares expiring before 40");
    CHECK(has(out, "claim#2 with principal#8"));
    CHECK_FALSE(has(out, "claim#1 with principal#7"));  // ends at 50
    CHECK_FALSE(has(out, "claim#3"));
    const auto both = sh.handle("shares expiring before 60");
    REQUIRE(has(both, "claim#1 with principal#7"));
    CHECK(both.find("claim#2 with principal#8") < both.find("claim#1 with principal#7"));  // soonest first
    CHECK(has(sh.handle("shares expiring before 10"), "no grant ends before tick 10"));
    CHECK(has(sh.handle("shares expiring before x"),
              "usage: shares [<principal> | by use | since <tick> | expiring before <tick>]"));
}

TEST_CASE("retractions <scope> since <tick> lists only retractions from that tick on (M2.205)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));
    REQUIRE(has(sh.handle("note plans beta"), "noted"));
    REQUIRE(has(sh.handle("retract 35184372088833"), "retracted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));               // tick 1
    REQUIRE(has(sh.handle("retract 35184372088834"), "retracted"));
    const auto listed = sh.handle("retractions plans since 1");
    CHECK(has(listed, "note: beta, retracted"));
    CHECK_FALSE(has(listed, "alpha"));
    CHECK(has(sh.handle("retractions plans all since 0"), "alpha"));
    CHECK(has(sh.handle("retractions plans since 5"), "nothing was retracted in knowledge scope#2001 since tick 5"));
    CHECK(has(sh.handle("retractions plans since x"), "usage: retractions <scope> [tree] [all] [since <tick>]"));
}

TEST_CASE("audit since <tick> lists only audit records from that tick on (M2.206)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit since <tick>"));
    REQUIRE(has(sh.handle("scope plans"), "created"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    const auto listed = sh.handle("audit since 1");
    CHECK(has(listed, "memory.share"));
    CHECK_FALSE(has(listed, "knowledge.create_scope"));
    CHECK(has(sh.handle("audit since 0"), "knowledge.create_scope"));
    CHECK(has(sh.handle("audit since 9"), "no decisions recorded since tick 9"));
    CHECK(has(sh.handle("audit since"), "usage: audit since <tick>"));
    CHECK(has(sh.handle("audit"), "verified"));  // reading it changed nothing
}

TEST_CASE("shared since <tick> lists only shared-in records recorded at or after that tick (M2.207)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shared since <tick>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    aios::shell::ShellTestAccess::share_into_user(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77},
                                                  aios::core::ClaimId{900}, "secret plan", std::nullopt);
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    aios::shell::ShellTestAccess::share_into_user(sh, aios::core::PrincipalId{8}, aios::core::ObjectId{88},
                                                  aios::core::ClaimId{910}, "lunch at noon", std::nullopt);
    const auto listed = sh.handle("shared since 2");
    CHECK(has(listed, "claim#910 from principal#8"));
    CHECK_FALSE(has(listed, "claim#900"));
    CHECK(has(sh.handle("shared since 9"), "nothing recorded since tick 9 is shared with you"));
    CHECK(has(sh.handle("shared since x"), "usage: shared [by use | from <principal> | since <tick>]"));
}

TEST_CASE("help groups its commands under headings, and help <command> still finds each (M2.208)") {
    Shell sh;
    const auto all = sh.handle("help");
    const auto goals = all.find("\ngoals and models:\n");
    const auto memory = all.find("\nmemory:\n");
    const auto knowledge = all.find("\nknowledge:\n");
    const auto reviews = all.find("\nreviews:\n");
    const auto audit = all.find("\nhistory:\n");
    REQUIRE(goals != std::string::npos);
    REQUIRE(audit != std::string::npos);
    CHECK(goals < memory);
    CHECK(memory < knowledge);
    CHECK(knowledge < reviews);
    CHECK(reviews < audit);
    CHECK(all.find("  remember <text>") > memory);
    CHECK(all.find("  remember <text>") < knowledge);
    CHECK(all.find("  note <scope> <text>") > knowledge);
    CHECK(has(sh.handle("help shared"), "  shared "));  // a heading is never taken for a command
    CHECK(has(sh.handle("help memory"), "no command memory"));
}

TEST_CASE("scopes by use since <tick> lists only the scopes created from a tick on, by use (M2.293)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes by use since <tick>"));
    REQUIRE(has(sh.handle("scope home"), "created"));   // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("scope work"), "created"));   // tick 1
    REQUIRE(has(sh.handle("scope yard"), "created"));   // tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("note yard rake"), "noted"));
    const auto out = sh.handle("scopes by use since 1");
    CHECK_FALSE(has(out, "\"home\""));
    REQUIRE(has(out, "\"yard\""));
    REQUIRE(has(out, "\"work\""));
    CHECK(out.find("\"yard\"") < out.find("\"work\""));
    CHECK(sh.handle("scopes by use since 9") == "no knowledge scopes created since tick 9\n");
    CHECK(has(sh.handle("scopes by use since x"), "usage: scopes by use [under <scope> | since <tick>]"));
}

TEST_CASE("scopes by use under <scope> lists one subtree's open scopes, most recently used first (M2.277)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes by use [under <scope>]"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope work"), "created"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("note kitchen sink"), "noted"));
    const auto out = sh.handle("scopes by use under home");
    const auto kitchen = out.find("\"kitchen\"");
    const auto home = out.find("\"home\"");
    REQUIRE(kitchen != std::string::npos);
    REQUIRE(home != std::string::npos);
    CHECK(kitchen < home);
    CHECK_FALSE(has(out, "\"work\""));
    CHECK(has(sh.handle("scopes by use under nowhere"), "no knowledge scope is named"));
}

TEST_CASE("scopes by size since <tick> lists only the scopes created from a tick on, largest first (M2.282)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes by size since <tick>"));
    REQUIRE(has(sh.handle("scope home"), "created"));   // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("scope work"), "created"));   // tick 1
    REQUIRE(has(sh.handle("scope yard"), "created"));   // tick 1
    REQUIRE(has(sh.handle("note yard rake"), "noted"));
    const auto out = sh.handle("scopes by size since 1");
    CHECK_FALSE(has(out, "\"home\""));
    const auto yard = out.find("\"yard\": 2 claims");
    const auto work = out.find("\"work\": 1 claim");
    REQUIRE(yard != std::string::npos);
    REQUIRE(work != std::string::npos);
    CHECK(yard < work);
    CHECK(sh.handle("scopes by size since 9") == "no knowledge scopes created since tick 9\n");
    CHECK(has(sh.handle("scopes by size since x"), "usage: scopes by size [under <scope> | since <tick>]"));
}

TEST_CASE("scopes by size under <scope> lists one subtree's open scopes, most claims first (M2.274)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes by size [under <scope>]"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope work"), "created"));
    REQUIRE(has(sh.handle("note work one"), "noted"));
    REQUIRE(has(sh.handle("note work two"), "noted"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    REQUIRE(has(sh.handle("note kitchen sink"), "noted"));
    const auto out = sh.handle("scopes by size under home");
    const auto kitchen = out.find("\"kitchen\": 2 claims");  // its name and one note
    const auto home = out.find("\"home\": 1 claim");
    REQUIRE(kitchen != std::string::npos);
    REQUIRE(home != std::string::npos);
    CHECK(kitchen < home);
    CHECK_FALSE(has(out, "\"work\""));
    CHECK(has(sh.handle("scopes by size under nowhere"), "no knowledge scope is named"));
}

TEST_CASE("scopes by size lists open scopes by believed claim count, most first (M2.209)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes by size"));
    REQUIRE(has(sh.handle("scope small"), "created"));
    REQUIRE(has(sh.handle("scope big"), "created"));
    REQUIRE(has(sh.handle("note big one"), "noted"));
    REQUIRE(has(sh.handle("note big two"), "noted"));
    const auto listed = sh.handle("scopes by size");
    const auto big = listed.find("\"big\": 3 claims");  // its name and two notes
    const auto small = listed.find("\"small\": 1 claim");
    REQUIRE(big != std::string::npos);
    REQUIRE(small != std::string::npos);
    CHECK(big < small);
}

TEST_CASE("notes <scope> tree by age since <tick> keeps a subtree's notes from a tick on, with ages (M2.312)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "notes <scope> tree by age since <tick>"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    REQUIRE(has(sh.handle("note home lights"), "noted"));   // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));      // tick 1
    REQUIRE(has(sh.handle("note kitchen sink"), "noted"));  // tick 1
    const auto out = sh.handle("notes home tree by age since 1");
    CHECK(has(out, ": sink, 0 ticks old\n"));
    CHECK_FALSE(has(out, "lights"));
    CHECK(has(sh.handle("notes home tree by age since 0"), ": lights, 1 tick old\n"));
    CHECK(has(sh.handle("notes home tree by age since x"), "usage: notes"));
    CHECK(has(sh.handle("notes nowhere tree by age since 1"), "no knowledge scope is named"));
}

TEST_CASE("notes <scope> tree by age adds each note's age to the subtree listing (M2.290)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "notes <scope> tree by age"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    REQUIRE(has(sh.handle("note home lights"), "noted"));   // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));      // tick 1
    REQUIRE(has(sh.handle("note kitchen sink"), "noted"));  // tick 1
    const auto out = sh.handle("notes home tree by age");
    CHECK(has(out, ": lights, 1 tick old\n"));
    CHECK(has(out, ": sink, 0 ticks old\n"));
    CHECK(out.find("lights") < out.find("\"kitchen\""));
    CHECK(has(sh.handle("notes home tree by"), "usage: notes"));
}

TEST_CASE("notes <scope> by age since <tick> keeps only the notes written from a tick on, with ages (M2.305)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "notes <scope> by age since <tick>"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));     // tick 1
    REQUIRE(has(sh.handle("note plans beta"), "noted"));   // tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));     // tick 2
    const auto out = sh.handle("notes plans by age since 1");
    CHECK(has(out, "  tick 1 claim#35184372088834: beta, 1 tick old\n"));
    CHECK_FALSE(has(out, "alpha"));
    CHECK(has(sh.handle("notes plans by age since 0"), "alpha, 2 ticks old"));
    CHECK(has(sh.handle("notes plans by age since x"), "usage: notes <scope>"));
    CHECK(has(sh.handle("notes nowhere by age since 1"), "no knowledge scope is named"));
}

TEST_CASE("notes <scope> tree count by scope since <tick> counts only the notes from a tick on (M2.373)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips under plans"), "created"));
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));     // tick 1
    REQUIRE(has(sh.handle("note trips beta"), "noted"));
    CHECK(sh.handle("notes plans tree count by scope since 1") ==
          "1 note is believed in scope#2001 \"plans\" or under it written since tick 1: scope#2001 \"plans\" 0, "
          "scope#2002 \"trips\" 1\n");
    CHECK(has(sh.handle("notes plans tree count by scope since x"), "usage: notes <scope> tree count by scope"));
}

TEST_CASE("notes <scope> tree count by scope prints each subtree scope's note count in one line (M2.360)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "notes <scope> tree count by scope [since <tick>]"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips under plans"), "created"));
    REQUIRE(has(sh.handle("note trips alpha"), "noted"));
    REQUIRE(has(sh.handle("note trips beta"), "noted"));
    CHECK(sh.handle("notes plans tree count by scope") ==
          "2 notes are believed in scope#2001 \"plans\" or under it: scope#2001 \"plans\" 0, scope#2002 \"trips\" 2\n");
    CHECK(has(sh.handle("notes nowhere tree count by scope"), "no knowledge scope is named"));
}

TEST_CASE("notes <scope> tree count since <tick> counts a subtree's notes from a tick on (M2.347)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips under plans"), "created"));
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));     // tick 1
    REQUIRE(has(sh.handle("note trips beta"), "noted"));
    REQUIRE(has(sh.handle("note plans gamma"), "noted"));
    CHECK(sh.handle("notes plans tree count since 1") ==
          "2 notes are believed in scope#2001 \"plans\" or under it written since tick 1\n");
    CHECK(sh.handle("notes plans tree count since 0") == "3 notes are believed in scope#2001 \"plans\" or under it\n");
    CHECK(has(sh.handle("notes plans tree count since x"), "usage: notes <scope> tree count [since <tick>]"));
}

TEST_CASE("notes <scope> tree count counts the notes of a scope and its subtree (M2.340)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "notes <scope> tree count [since <tick>]"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips under plans"), "created"));
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));
    REQUIRE(has(sh.handle("note trips beta"), "noted"));
    REQUIRE(has(sh.handle("note chores gamma"), "noted"));
    CHECK(sh.handle("notes plans tree count") == "2 notes are believed in scope#2001 \"plans\" or under it\n");
    CHECK(sh.handle("notes trips tree count") == "1 note is believed in scope#2002 \"trips\" or under it\n");
    CHECK(has(sh.handle("notes nowhere tree count"), "no knowledge scope is named"));
}

TEST_CASE("notes <scope> count since <tick> counts only the notes written from a tick on (M2.331)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "notes <scope> count [since <tick>]"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));     // tick 1
    REQUIRE(has(sh.handle("note plans beta"), "noted"));
    CHECK(sh.handle("notes plans count since 1") ==
          "1 note is believed in scope#2001 \"plans\" written since tick 1\n");
    CHECK(sh.handle("notes plans count since 0") == "2 notes are believed in scope#2001 \"plans\"\n");
    CHECK(has(sh.handle("notes plans count since x"), "usage: notes <scope> count [since <tick>]"));
}

TEST_CASE("notes <scope> count prints only how many notes a scope believes (M2.327)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "notes <scope> count"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    CHECK(sh.handle("notes plans count") == "0 notes are believed in scope#2001 \"plans\"\n");
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));
    CHECK(sh.handle("notes plans count") == "1 note is believed in scope#2001 \"plans\"\n");
    const auto noted = sh.handle("note plans beta");
    CHECK(sh.handle("notes plans count") == "2 notes are believed in scope#2001 \"plans\"\n");
    const auto id = noted.substr(noted.find("claim#") + 6, noted.find('\n') - noted.find("claim#") - 6);
    REQUIRE(has(sh.handle("retract " + id), "retracted"));
    CHECK(sh.handle("notes plans count") == "1 note is believed in scope#2001 \"plans\"\n");
    CHECK(has(sh.handle("notes nowhere count"), "no knowledge scope is named"));
}

TEST_CASE("notes <scope> by age lists a scope's believed notes oldest first with their age (M2.286)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "notes <scope> by age"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));     // tick 1
    REQUIRE(has(sh.handle("note plans beta"), "noted"));   // tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));     // tick 2
    const auto out = sh.handle("notes plans by age");
    const auto alpha = out.find("  tick 0 claim#35184372088833: alpha, 2 ticks old\n");
    const auto beta = out.find("  tick 1 claim#35184372088834: beta, 1 tick old\n");
    REQUIRE(alpha != std::string::npos);
    REQUIRE(beta != std::string::npos);
    CHECK(alpha < beta);
    CHECK(has(sh.handle("notes nowhere by age"), "no knowledge scope is named"));
}

TEST_CASE("notes <scope> lists only the believed notes, with the tick each was written (M2.210)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "notes <scope>"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    CHECK(has(sh.handle("notes plans"), "no notes believed in scope#2001 \"plans\""));
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));     // tick 1
    REQUIRE(has(sh.handle("note plans beta"), "noted"));
    const auto listed = sh.handle("notes plans");
    const auto alpha = listed.find("  tick 0 claim#35184372088833: alpha\n");
    const auto beta = listed.find("  tick 1 claim#35184372088834: beta\n");
    REQUIRE(alpha != std::string::npos);
    REQUIRE(beta != std::string::npos);
    CHECK(alpha < beta);
    CHECK_FALSE(has(listed, "scope.name"));  // the scope's name is not a note
    REQUIRE(has(sh.handle("retract 35184372088833"), "retracted"));
    CHECK_FALSE(has(sh.handle("notes plans"), "alpha"));
    CHECK(has(sh.handle("notes"), "usage: notes <scope> [tree] [since <tick>]"));
}

TEST_CASE("export since <tick> prints only records recorded at or after that tick (M2.211)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "export since <tick>"));
    REQUIRE(has(sh.handle("remember old note"), "remembered"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));           // tick 1
    REQUIRE(has(sh.handle("remember new note"), "remembered"));
    const auto out = sh.handle("export since 1");
    CHECK(has(out, "exported 2 records recorded since tick 1 (of 3)\n"));
    CHECK(has(out, "\"new note\""));
    CHECK_FALSE(has(out, "\"old note\""));
    CHECK(has(sh.handle("export since x"), "usage: export [<kind>] [since <tick>]"));
    CHECK(has(sh.handle("history export"), "export: your memory: Allowed memory.export"));
}

TEST_CASE("forget since <tick> shows, then on approve forgets every record from that tick on (M2.212)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "forget since <tick>"));
    REQUIRE(has(sh.handle("remember keep me"), "remembered"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));          // tick 1: claim#1
    REQUIRE(has(sh.handle("remember drop me"), "remembered"));
    const auto plan = sh.handle("forget since 1");
    CHECK(has(plan, "plan: forget every memory record recorded since tick 1"));
    CHECK(has(plan, "forget memory claim#1"));
    CHECK(has(plan, "cannot be undone"));
    CHECK(has(sh.handle("approve"), "approved"));
    const auto left = sh.handle("export");
    CHECK(has(left, "\"keep me\""));
    CHECK_FALSE(has(left, "\"drop me\""));
    CHECK(has(sh.handle("forget since 5"), "no memory records recorded since tick 5"));
    CHECK(has(sh.handle("forget since x"), "usage: forget since <tick>"));
    CHECK(has(sh.handle("history forget since"), "forget since: memory recorded since tick 1: Approved memory.forget"));
}

TEST_CASE("why <claim> for a retracted claim names the typed command that retracted it (M2.213)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));  // claim#35184372088833
    REQUIRE(has(sh.handle("do read 1"), "completed"));     // tick 1
    REQUIRE(has(sh.handle("retract 35184372088833"), "retracted"));
    const auto told = sh.handle("why 35184372088833");
    CHECK(has(told, "(typed command retract: "));
    CHECK(has(told, " at tick 1)"));
}

TEST_CASE("notes <scope> since <tick> lists only notes written from that tick on (M2.214)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));     // tick 1
    REQUIRE(has(sh.handle("note plans beta"), "noted"));
    const auto listed = sh.handle("notes plans since 1");
    CHECK(has(listed, ": beta\n"));
    CHECK_FALSE(has(listed, "alpha"));
    CHECK(has(sh.handle("notes plans since 5"), "written since tick 5"));
    CHECK(has(sh.handle("notes plans since x"), "usage: notes <scope> [tree] [since <tick>]"));
}

TEST_CASE("why scope <scope> lists the scope's renames with their typed command and tick (M2.215)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("rename plans trips"), "renamed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("rename trips travel"), "renamed"));
    const auto told = sh.handle("why scope travel");
    const auto first =
        told.find("  renamed at tick 1 by the typed command rename: knowledge scope#2001 to \"trips\"\n");
    const auto second =
        told.find("  renamed at tick 2 by the typed command rename: knowledge scope#2001 to \"travel\"\n");
    REQUIRE(first != std::string::npos);
    REQUIRE(second != std::string::npos);
    CHECK(first < second);
}

TEST_CASE("records <kind> since <tick> combines the kind and tick filters (M2.216)") {
    Shell sh;
    REQUIRE(has(sh.handle("remember old note"), "remembered"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));           // tick 1: an intent record
    REQUIRE(has(sh.handle("remember new note"), "remembered"));
    const auto listed = sh.handle("records note since 1");
    CHECK(has(listed, "note, recorded at tick 1"));
    CHECK_FALSE(has(listed, "recorded at tick 0"));
    CHECK_FALSE(has(listed, "intent"));
    CHECK(has(sh.handle("records intent since 2"), "no memory records of kind \"intent\" since tick 2"));
    CHECK(has(sh.handle("records note since x"), "usage: records <kind> since <tick>"));
}

TEST_CASE("shares <principal> by use combines the principal filter with the by-use order (M2.217)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("share 1 8"), "shared"));
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77});
    REQUIRE(has(sh.handle("unshare 2 7"), "stopped"));  // claim#1 stays recalled, claim#2 regranted unused
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    const auto listed = sh.handle("shares 7 by use");
    const auto unused = listed.find("claim#2 with principal#7");
    const auto used = listed.find("claim#1 with principal#7");
    REQUIRE(unused != std::string::npos);
    REQUIRE(used != std::string::npos);
    CHECK(unused < used);
    CHECK_FALSE(has(listed, "principal#8"));
    CHECK(has(sh.handle("shares x by use"), "usage: shares <principal> by use"));
}

TEST_CASE("kinds shows when a record of each kind was last recalled (M2.218)") {
    Shell sh;
    REQUIRE(has(sh.handle("remember buy milk as errand"), "remembered"));
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("find milk"), "milk"));       // recalls the errand at tick 1
    const auto listed = sh.handle("kinds");
    CHECK(has(listed, "  errand: 1 record, 82 bytes, last recalled at tick 1"));
    CHECK(has(listed, "  note: 1 record, 80 bytes, never recalled"));
}

TEST_CASE("records <kind> by size combines the kind filter with the by-size order (M2.219)") {
    Shell sh;
    REQUIRE(has(sh.handle("remember a"), "remembered"));
    REQUIRE(has(sh.handle("remember a much longer note to keep"), "remembered"));
    REQUIRE(has(sh.handle("remember an errand that is very long indeed as errand"), "remembered"));
    const auto listed = sh.handle("records note by size");
    CHECK_FALSE(has(listed, "errand"));
    const auto first = listed.find(" note, ");
    const auto second = listed.find(" note, ", first + 1);
    REQUIRE(second != std::string::npos);
    const auto size_at = [&listed](std::size_t from) {
        const std::size_t end = listed.find(" bytes", from);
        const std::size_t begin = listed.rfind(", ", end) + 2;
        return std::stoull(listed.substr(begin, end - begin));
    };
    CHECK(size_at(first) > size_at(second));
}

TEST_CASE("kinds by use lists kinds least recently recalled first, never-recalled first of all (M2.220)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds by use"));
    REQUIRE(has(sh.handle("remember buy milk as errand"), "remembered"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("find milk"), "milk"));       // the errand recalled at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2: intents recalled by the goal
    REQUIRE(has(sh.handle("remember pay rent"), "remembered"));
    const auto listed = sh.handle("kinds by use");
    const auto note = listed.find("  note:");
    const auto intent = listed.find("  intent:");
    const auto errand = listed.find("  errand:");
    REQUIRE(note != std::string::npos);
    REQUIRE(intent != std::string::npos);
    REQUIRE(errand != std::string::npos);
    CHECK(note < errand);  // never recalled first
    CHECK(errand < intent);
}

TEST_CASE("find <word> in <scope> searches memory and only that scope's notes (M2.221)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "find <word> [in <scope>]"));
    REQUIRE(has(sh.handle("remember call the bank"), "remembered"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope errands"), "created"));
    REQUIRE(has(sh.handle("note plans bank opens at nine"), "noted"));
    REQUIRE(has(sh.handle("note errands bank closes at five"), "noted"));
    const auto out = sh.handle("find bank in plans");
    CHECK(has(out, "note: call the bank"));
    CHECK(has(out, "\"plans\": bank opens at nine\n"));
    CHECK_FALSE(has(out, "closes at five"));
    CHECK(has(sh.handle("find bank"), "closes at five"));
    CHECK(has(sh.handle("find bank in nowhere"), "no knowledge scope"));
    CHECK(has(sh.handle("find bank in"), "usage: find <word> [in | under <scope> | since <tick>]"));
    CHECK(has(sh.handle("find bank at plans"), "usage: find <word> [in | under <scope> | since <tick>]"));
}

TEST_CASE("history refused since <tick> combines both filters (M2.222)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history refused [since <tick>]"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    const auto all = sh.handle("history refused since 0");
    CHECK(has(all, "note: in knowledge scope#2001: Denied ("));
    CHECK_FALSE(has(all, "scope: create"));
    CHECK(has(sh.handle("history refused since 100000"),
              "the Governor refused none of your typed commands since tick 100000"));
    CHECK(has(sh.handle("history refused since x"), "usage: history refused [since <tick>]"));
}

TEST_CASE("export <kind> prints only the records of one kind (M2.223)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "export <kind>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("remember buy milk"), "remembered"));
    const auto notes = sh.handle("export note");
    CHECK(has(notes, "exported 1 record of kind note (of 2)\n"));
    CHECK(has(notes, " note note: \"buy milk\""));
    CHECK_FALSE(has(notes, " intent "));
    CHECK(has(sh.handle("export intent"), " intent "));
    CHECK(has(sh.handle("export plans"), "exported 0 records of kind plans (of 2)\n"));
    CHECK(has(sh.handle("export note extra"), "usage: export [<kind>] [since <tick>]"));
}

TEST_CASE("export <kind> since <tick> combines both filters (M2.224)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "export <kind> since <tick>"));
    REQUIRE(has(sh.handle("remember buy milk"), "remembered"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("remember call mum"), "remembered"));
    const auto all = sh.handle("export note since 0");
    CHECK(has(all, "exported 2 records recorded since tick 0 of kind note (of 3)\n"));
    const auto late = sh.handle("export note since 100000");
    CHECK(has(late, "exported 0 records recorded since tick 100000 of kind note (of 3)\n"));
    CHECK(has(sh.handle("export note since x"), "usage: export [<kind>] [since <tick>]"));
}

TEST_CASE("find <word> under <scope> searches the notes of the whole subtree (M2.225)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "find <word> under <scope>"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    REQUIRE(has(sh.handle("scope shelf under kitchen"), "created"));
    REQUIRE(has(sh.handle("scope work"), "created"));
    REQUIRE(has(sh.handle("note home bank card in drawer"), "noted"));
    REQUIRE(has(sh.handle("note shelf bank statements on top"), "noted"));
    REQUIRE(has(sh.handle("note work bank meeting"), "noted"));
    const auto out = sh.handle("find bank under home");
    CHECK(has(out, "card in drawer"));
    CHECK(has(out, "statements on top"));
    CHECK_FALSE(has(out, "bank meeting"));
    const auto kitchen = sh.handle("find bank under kitchen");
    CHECK(has(kitchen, "statements on top"));
    CHECK_FALSE(has(kitchen, "card in drawer"));
    CHECK_FALSE(has(sh.handle("find bank in home"), "statements on top"));
    CHECK(has(sh.handle("find bank under nowhere"), "no knowledge scope"));
}

TEST_CASE("notes <scope> tree lists the notes of a scope and every scope under it (M2.226)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "notes <scope> tree"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    REQUIRE(has(sh.handle("scope work"), "created"));
    REQUIRE(has(sh.handle("note home keys by the door"), "noted"));
    REQUIRE(has(sh.handle("note kitchen milk in fridge"), "noted"));
    REQUIRE(has(sh.handle("note work standup at ten"), "noted"));
    const auto out = sh.handle("notes home tree");
    const auto home = out.find("\"home\":\n");
    const auto kitchen = out.find("\"kitchen\":\n");
    REQUIRE(home != std::string::npos);
    REQUIRE(kitchen != std::string::npos);
    CHECK(home < kitchen);
    CHECK(out.find("keys by the door") < kitchen);
    CHECK(out.find("milk in fridge") > kitchen);
    CHECK_FALSE(has(out, "standup"));
    CHECK(has(sh.handle("notes kitchen tree"), "milk in fridge"));
    CHECK_FALSE(has(sh.handle("notes kitchen tree"), "keys by the door"));
    CHECK(has(sh.handle("notes home branch"), "usage: notes <scope> [tree] [since <tick>]"));
}

TEST_CASE("history refused <command> combines the refused and command filters (M2.227)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history refused <command>"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    const auto notes = sh.handle("history refused note");
    CHECK(has(notes, "note: in knowledge scope#2001: Denied ("));
    CHECK_FALSE(has(notes, "scope: create"));
    CHECK(has(sh.handle("history refused scope"), "the Governor refused none of your scope commands"));
    CHECK(has(sh.handle("history refused note since 0"), "note: in knowledge scope#2001: Denied ("));
}

TEST_CASE("kinds since <tick> counts only records recorded at or after it (M2.228)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds since <tick>"));
    REQUIRE(has(sh.handle("remember buy milk"), "remembered"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));           // the intent at tick 1
    REQUIRE(has(sh.handle("remember call mum"), "remembered"));  // tick 1
    CHECK(has(sh.handle("kinds"), "note: 2 records"));
    const auto later = sh.handle("kinds since 1");
    CHECK(has(later, "note: 1 record, 80 bytes"));
    CHECK(has(later, "intent: 1 record"));
    CHECK(has(sh.handle("kinds since 0"), "note: 2 records"));
    CHECK(has(sh.handle("kinds since 100000"), "no memory records recorded since tick 100000\n"));
    CHECK(has(
        sh.handle("kinds since x"),
        "usage: kinds [by size | by use | by age | empty [count | by age] [since <tick>] | since <tick> [by size]]"));
}

TEST_CASE("notes <scope> tree since <tick> combines the subtree and tick filters (M2.229)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "notes <scope> tree since <tick>"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    REQUIRE(has(sh.handle("note kitchen milk in fridge"), "noted"));
    const auto all = sh.handle("notes home tree since 0");
    CHECK(has(all, "\"kitchen\":\n"));
    CHECK(has(all, "milk in fridge"));
    const auto none = sh.handle("notes home tree since 100000");
    CHECK(has(none, "\"kitchen\":\n"));
    CHECK_FALSE(has(none, "milk in fridge"));
    CHECK(has(none, "written since tick 100000"));
    CHECK(has(sh.handle("notes home tree since x"), "usage: notes <scope> [tree] [since <tick>]"));
}

TEST_CASE("find <word> in memory searches only the user's memory records (M2.230)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "find <word> in memory"));
    REQUIRE(has(sh.handle("remember call the bank"), "remembered"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("note plans bank opens at nine"), "noted"));
    const auto out = sh.handle("find bank in memory");
    CHECK(has(out, "note: call the bank"));
    CHECK_FALSE(has(out, "knowledge notes"));
    CHECK_FALSE(has(out, "opens at nine"));
    CHECK(has(sh.handle("find opens in memory"), "no memory record mentions \"opens\""));
}

TEST_CASE("scopes empty lists the open scopes holding nothing but their name (M2.231)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes empty"));
    CHECK(has(sh.handle("scopes empty"), "every open knowledge scope holds a claim besides its name"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope work"), "created"));
    REQUIRE(has(sh.handle("note work standup at ten"), "noted"));
    const auto out = sh.handle("scopes empty");
    CHECK(has(out, "\"plans\""));
    CHECK_FALSE(has(out, "\"work\""));
    REQUIRE(has(sh.handle("note plans buy milk"), "noted"));
    CHECK(has(sh.handle("scopes empty"), "every open knowledge scope holds a claim besides its name"));
}

TEST_CASE("scopes empty count since <tick> counts only the empty scopes created from a tick on (M2.342)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope home"), "created"));                // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));               // tick 1
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));  // tick 1
    REQUIRE(has(sh.handle("scope work"), "created"));
    CHECK(sh.handle("scopes empty count since 1") ==
          "2 open knowledge scopes created since tick 1 hold nothing but their name\n");
    CHECK(sh.handle("scopes empty count under home since 1") ==
          "1 open knowledge scope created since tick 1 holds nothing but its name\n");
    CHECK(sh.handle("scopes empty count since 0") == "3 open knowledge scopes hold nothing but their name\n");
    CHECK(has(sh.handle("scopes empty count since x"), "usage: scopes empty count [since <tick>] [under <scope>]"));
    CHECK(has(sh.handle("scopes empty count since 1 since 1"), "usage: scopes empty count"));
}

TEST_CASE("scopes empty count under <scope> counts the empty scopes of one subtree (M2.319)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes empty count [since <tick>] [under <scope>]"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    REQUIRE(has(sh.handle("scope work"), "created"));
    REQUIRE(has(sh.handle("note home lights"), "noted"));
    CHECK(sh.handle("scopes empty count under home") == "1 open knowledge scope holds nothing but its name\n");
    CHECK(sh.handle("scopes empty count") == "2 open knowledge scopes hold nothing but their name\n");
    CHECK(has(sh.handle("scopes empty count under nowhere"), "no knowledge scope is named"));
    CHECK(has(sh.handle("scopes empty count since"), "usage: scopes empty count"));
}

TEST_CASE("scopes count under <scope> counts the open scopes of one subtree (M2.335)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count under <scope>"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    REQUIRE(has(sh.handle("scope work"), "created"));
    CHECK(sh.handle("scopes count under home") == "2 open knowledge scopes at or under scope#2001 \"home\"\n");
    CHECK(sh.handle("scopes count under kitchen") == "1 open knowledge scope at or under scope#2002 \"kitchen\"\n");
    CHECK(has(sh.handle("scopes count under nowhere"), "no knowledge scope is named"));
    CHECK(has(sh.handle("scopes count extra"),
              "usage: scopes count [under <scope> | by notes [under <scope>] [since <tick>] | by retractions [under "
              "<scope>] [since <tick>]]"));
}

TEST_CASE("scopes count by retractions since <tick> counts only retractions from a tick on (M2.387)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));  // tick 0
    const auto a = sh.handle("note trips alpha");
    const auto b = sh.handle("note trips beta");
    const auto id = [](const std::string& r) {
        return r.substr(r.find("claim#") + 6, r.find('\n') - r.find("claim#") - 6);
    };
    REQUIRE(has(sh.handle("retract " + id(a)), "retracted"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("retract " + id(b)), "retracted"));
    CHECK(sh.handle("scopes count by retractions since 1") ==
          "1 open knowledge scope: scope#2001 \"trips\" 1 retracted (0 notes)\n");
    CHECK(sh.handle("scopes count by retractions") ==
          "1 open knowledge scope: scope#2001 \"trips\" 2 retracted (0 notes)\n");
    CHECK(has(sh.handle("scopes count by retractions since x"), "usage: scopes count"));
}

TEST_CASE("scopes count by retractions under <scope> prints one subtree's counts in one line (M2.381)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by retractions [under <scope>] [since <tick>] [retracted]"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips under plans"), "created"));
    REQUIRE(has(sh.handle("scope chores"), "created"));
    const auto a = sh.handle("note trips alpha");
    REQUIRE(
        has(sh.handle("retract " + a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6)), "retracted"));
    CHECK(sh.handle("scopes count by retractions under plans") ==
          "2 open knowledge scopes: scope#2001 \"plans\" 0 retracted (0 notes), scope#2002 \"trips\" 1 retracted "
          "(0 notes)\n");
    CHECK(has(sh.handle("scopes count by retractions under nowhere"), "no knowledge scope is named"));
}

TEST_CASE("scopes count by retractions prints each scope's retraction and note counts in one line (M2.376)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by retractions"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    const auto a = sh.handle("note trips alpha");
    REQUIRE(has(sh.handle("note trips beta"), "noted"));
    REQUIRE(
        has(sh.handle("retract " + a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6)), "retracted"));
    CHECK(sh.handle("scopes count by retractions") ==
          "2 open knowledge scopes: scope#2001 \"plans\" 0 retracted (0 notes), scope#2002 \"trips\" 1 retracted "
          "(1 note)\n");
}

TEST_CASE("scopes count by notes since <tick> counts only the notes written from a tick on (M2.364)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by notes [under <scope>] since <tick> [nonempty]"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));     // tick 1
    REQUIRE(has(sh.handle("note trips beta"), "noted"));
    CHECK(sh.handle("scopes count by notes since 1") ==
          "2 open knowledge scopes: scope#2001 \"plans\" 0, scope#2002 \"trips\" 1\n");
    CHECK(has(sh.handle("scopes count by notes since x"), "usage: scopes count"));
}

TEST_CASE("scopes count by notes by use since <tick> counts only notes written from a tick on (M2.411)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));  // tick 0
    REQUIRE(has(sh.handle("note trips alpha"), "noted"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("note trips beta"), "noted"));
    CHECK(sh.handle("scopes count by notes by use since 1") ==
          "1 open knowledge scope: scope#2001 \"trips\" 1 (never read)\n");
    CHECK(has(sh.handle("scopes count by notes by use since x"), "usage: scopes count by notes by use"));
}

TEST_CASE("scopes count by notes by use under <scope> prints one subtree's scopes only (M2.405)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips under plans"), "created"));
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note trips alpha"), "noted"));
    CHECK(sh.handle("scopes count by notes by use under plans") ==
          "2 open knowledge scopes: scope#2001 \"plans\" 0 (never read), scope#2002 \"trips\" 1 (never read)\n");
    CHECK(has(sh.handle("scopes count by notes by use under nowhere"), "no knowledge scope is named"));
}

TEST_CASE("audit count by verdict by contract with stray words is refused with its usage (M2.423)") {
    // A contract after the verdict/contract pair used to be refused too; since M2.445 it is a prefix.
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    for (const char* line : {"audit count by verdict by contract since 1 extra",
                             "audit count by contract by verdict knowledge. since x"}) {
        CAPTURE(line);
        CHECK(sh.handle(line).starts_with("usage: audit count"));
    }
    CHECK(has(sh.handle("audit count by verdict by contract knowledge.assert"), "for contracts starting"));
}

TEST_CASE("scopes count by use since <tick> counts a scope as read only if read from a tick on (M2.425)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("note plans a"), "noted"));
    REQUIRE(has(sh.handle("note trips b"), "noted"));
    REQUIRE(has(sh.handle("ask plans"), "a"));          // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("ask trips"), "b"));
    CHECK(sh.handle("scopes count by use since 1") == "2 open knowledge scopes: 1 read since tick 1, 1 not\n");
    CHECK(sh.handle("scopes count by use") == "2 open knowledge scopes: 2 read, 0 never\n");
    CHECK(has(sh.handle("scopes count by use since x"), "usage: scopes count by use"));
}

TEST_CASE("scopes count by use under <scope> counts one subtree's scopes only (M2.424)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by use [under <scope>] [since <tick>] [unread]"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips under plans"), "created"));
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note chores dust"), "noted"));
    REQUIRE(has(sh.handle("ask chores"), "dust"));
    CHECK(sh.handle("scopes count by use under plans") == "2 open knowledge scopes: 0 read, 2 never\n");
    CHECK(has(sh.handle("scopes count by use under nowhere"), "no knowledge scope is named"));
}

TEST_CASE("scopes count by use prints how many open scopes were read and how many never (M2.422)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by use "));
    CHECK(sh.handle("scopes count by use") == "0 open knowledge scopes: 0 read, 0 never\n");
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("note trips alpha"), "noted"));
    REQUIRE(has(sh.handle("ask trips"), "alpha"));
    CHECK(sh.handle("scopes count by use") == "2 open knowledge scopes: 1 read, 1 never\n");
    CHECK(sh.handle("scopes count by use") == "2 open knowledge scopes: 1 read, 1 never\n");  // not a read
}

TEST_CASE("scopes count by notes by use prints each scope's note count beside its last read (M2.402)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by notes by use [under <scope>] [since <tick>] [unread]"));
    CHECK(sh.handle("scopes count by notes by use") == "0 open knowledge scopes\n");
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("note trips alpha"), "noted"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("ask trips"), "alpha"));
    CHECK(
        sh.handle("scopes count by notes by use") ==
        "2 open knowledge scopes: scope#2001 \"plans\" 0 (never read), scope#2002 \"trips\" 1 (last read at tick 1)\n");
}

TEST_CASE("scopes count by notes under <scope> prints one subtree's note counts in one line (M2.358)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips under plans"), "created"));
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note trips alpha"), "noted"));
    CHECK(sh.handle("scopes count by notes under plans") ==
          "2 open knowledge scopes: scope#2001 \"plans\" 0, scope#2002 \"trips\" 1\n");
    CHECK(has(sh.handle("scopes count by notes under nowhere"), "no knowledge scope is named"));
}

TEST_CASE("scopes count by notes prints each open scope's note count in one line (M2.350)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by notes [under <scope>]"));
    CHECK(sh.handle("scopes count by notes") == "0 open knowledge scopes\n");
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));
    REQUIRE(has(sh.handle("note plans beta"), "noted"));
    CHECK(sh.handle("scopes count by notes") ==
          "2 open knowledge scopes: scope#2001 \"plans\" 2, scope#2002 \"trips\" 0\n");
    CHECK(has(sh.handle("scopes count by kind"),
              "usage: scopes count [under <scope> | by notes [under <scope>] [since <tick>] | by retractions [under "
              "<scope>] [since <tick>]]"));
}

TEST_CASE("scopes count prints only how many open scopes you can read (M2.332)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count"));
    CHECK(sh.handle("scopes count") == "0 open knowledge scopes you can read\n");
    REQUIRE(has(sh.handle("scope home"), "created"));
    CHECK(sh.handle("scopes count") == "1 open knowledge scope you can read\n");
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    CHECK(sh.handle("scopes count") == "2 open knowledge scopes you can read\n");
}

TEST_CASE("scopes empty count prints only how many open scopes hold nothing but their name (M2.318)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes empty count"));
    CHECK(sh.handle("scopes empty count") == "0 open knowledge scopes hold nothing but their name\n");
    REQUIRE(has(sh.handle("scope plans"), "created"));
    CHECK(sh.handle("scopes empty count") == "1 open knowledge scope holds nothing but its name\n");
    REQUIRE(has(sh.handle("scope trips"), "created"));
    CHECK(sh.handle("scopes empty count") == "2 open knowledge scopes hold nothing but their name\n");
    REQUIRE(has(sh.handle("note trips pack"), "noted"));
    CHECK(sh.handle("scopes empty count") == "1 open knowledge scope holds nothing but its name\n");
}

TEST_CASE("scopes empty by age lists the empty scopes oldest first with their creation tick (M2.303)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes empty by age"));
    REQUIRE(has(sh.handle("scope plans"), "created"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("scope work"), "created"));
    REQUIRE(has(sh.handle("note work standup at ten"), "noted"));
    const auto out = sh.handle("scopes empty by age");
    const auto plans = out.find("\"plans\", created at tick 0");
    const auto trips = out.find("\"trips\", created at tick 1");
    REQUIRE(plans != std::string::npos);
    REQUIRE(trips != std::string::npos);
    CHECK(plans < trips);
    CHECK_FALSE(has(out, "\"work\""));  // holds a note
    const auto recent = sh.handle("scopes empty by age since 1");
    CHECK(has(recent, "\"trips\", created at tick 1"));
    CHECK_FALSE(has(recent, "\"plans\""));
    CHECK(has(sh.handle("scopes empty since 1 by age"), "\"trips\", created at tick 1"));
    CHECK_FALSE(has(sh.handle("scopes empty"), "created at tick"));  // unchanged without `by age`
    CHECK(has(sh.handle("scopes empty by age by age"),
              "usage: scopes empty [count [since <tick>] [under <scope>] | [by age]"));
}

TEST_CASE("scopes empty since <tick> lists only empty scopes created at or after a tick (M2.240)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes empty since <tick>"));
    REQUIRE(has(sh.handle("scope plans"), "created"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("scope work"), "created"));
    REQUIRE(has(sh.handle("note work standup at ten"), "noted"));
    const auto out = sh.handle("scopes empty since 1");
    CHECK(has(out, "\"trips\""));
    CHECK_FALSE(has(out, "\"plans\""));  // empty, but created before tick 1
    CHECK_FALSE(has(out, "\"work\""));   // recent, but holds a note
    CHECK(has(sh.handle("scopes empty since 0"), "\"plans\""));
    CHECK(has(sh.handle("scopes empty since 9"), "no empty knowledge scope created since tick 9"));
    CHECK(has(sh.handle("scopes empty since x"),
              "usage: scopes empty [count [since <tick>] [under <scope>] | [by age] [since <tick>] [under <scope>]]"));
}

TEST_CASE("scopes empty under <scope> lists only the empty scopes in one subtree (M2.244)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes empty under <scope>"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    REQUIRE(has(sh.handle("scope garden under home"), "created"));
    REQUIRE(has(sh.handle("scope work"), "created"));
    REQUIRE(has(sh.handle("note garden roses"), "noted"));
    const auto out = sh.handle("scopes empty under home");
    CHECK(has(out, "\"home\""));  // the subtree's root counts too
    CHECK(has(out, "\"kitchen\""));
    CHECK_FALSE(has(out, "\"garden\""));  // holds a note
    CHECK_FALSE(has(out, "\"work\""));    // outside the subtree
    REQUIRE(has(sh.handle("note kitchen milk"), "noted"));
    REQUIRE(has(sh.handle("note home keys"), "noted"));
    CHECK(has(sh.handle("scopes empty under home"),
              "every open knowledge scope under scope#2001 \"home\" holds a claim"));
    CHECK(has(sh.handle("scopes empty under nowhere"), "no knowledge scope is named"));
}

TEST_CASE("scopes empty since <tick> under <scope> combines the tick and subtree filters (M2.249)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes empty since <tick> under <scope>"));
    REQUIRE(has(sh.handle("scope home"), "created"));                // tick 0
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));               // tick 1
    REQUIRE(has(sh.handle("scope garden under home"), "created"));
    REQUIRE(has(sh.handle("scope work"), "created"));
    const auto out = sh.handle("scopes empty since 1 under home");
    CHECK(has(out, "\"garden\""));
    CHECK_FALSE(has(out, "\"kitchen\""));  // empty, but created before tick 1
    CHECK_FALSE(has(out, "\"work\""));     // recent and empty, but outside the subtree
    CHECK(has(sh.handle("scopes empty under home since 1"), "\"garden\""));  // either order
    CHECK(has(sh.handle("scopes empty since 9 under home"),
              "no empty knowledge scope under scope#2001 \"home\" created since tick 9"));
    CHECK(has(sh.handle("scopes empty since x under home"),
              "usage: scopes empty [count [since <tick>] [under <scope>] | [by age] [since <tick>] [under <scope>]]"));
}

TEST_CASE("audit refused lists only the Denied decisions (M2.232)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit refused"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    CHECK(has(sh.handle("audit refused"), "no decision in the audit log was Denied"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));  // its root is revoked
    const auto out = sh.handle("audit refused");
    CHECK(has(out, " Denied ("));
    CHECK(has(out, "knowledge."));
    CHECK_FALSE(has(out, " Allowed "));
    CHECK_FALSE(has(out, " Committed "));
}

TEST_CASE("records expiring before <tick> lists what retention will erase by then (M2.233)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records expiring before <tick>"));
    REQUIRE(has(sh.handle("remember pay rent until 5"), "remembered"));
    REQUIRE(has(sh.handle("remember renew passport until 50"), "remembered"));
    REQUIRE(has(sh.handle("remember keep forever"), "remembered"));
    const auto soon = sh.handle("records expiring before 10");
    CHECK(has(soon, ", expires at tick 5"));
    CHECK_FALSE(has(soon, "tick 50"));
    const auto all = sh.handle("records expiring before 100");
    CHECK(has(all, ", expires at tick 5"));
    CHECK(has(all, ", expires at tick 50"));
    CHECK_FALSE(has(all, "claim#9007199254740995"));  // the kept record has no expiry
    CHECK(has(sh.handle("records expiring before 5"), "no memory records expire before tick 5"));
    CHECK(has(sh.handle("records expiring before x"), "usage: records expiring before <tick> [as <kind>]"));
}

TEST_CASE("records expiring before <tick> lists the soonest expiry first (M2.234)") {
    Shell sh;
    REQUIRE(has(sh.handle("remember renew passport until 50"), "remembered"));
    REQUIRE(has(sh.handle("remember pay rent until 5"), "remembered"));
    REQUIRE(has(sh.handle("remember water plants until 20"), "remembered"));
    const auto out = sh.handle("records expiring before 100");
    const auto five = out.find("expires at tick 5,");
    const auto twenty = out.find("expires at tick 20,");
    const auto fifty = out.find("expires at tick 50,");
    REQUIRE(five != std::string::npos);
    REQUIRE(twenty != std::string::npos);
    REQUIRE(fifty != std::string::npos);
    CHECK(five < twenty);
    CHECK(twenty < fifty);
}

TEST_CASE("audit refused since <tick> combines the refused and tick filters (M2.236)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit refused [since <tick>] [<contract>]"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(has(sh.handle("audit refused since 0"), " Denied ("));
    CHECK(has(sh.handle("audit refused since 100000"), "no decision recorded since tick 100000 was Denied"));
    CHECK(has(sh.handle("audit refused since x"),
              "usage: audit refused [since <tick>] [<contract>] | by reason | by contract"));
}

TEST_CASE("notes <scope> tree indents each scope by its depth, children right under their parent (M2.242)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));
    REQUIRE(has(sh.handle("scope garden under home"), "created"));
    REQUIRE(has(sh.handle("scope shelf under kitchen"), "created"));
    REQUIRE(has(sh.handle("note shelf jam"), "noted"));
    REQUIRE(has(sh.handle("note garden roses"), "noted"));
    const auto out = sh.handle("notes home tree");
    CHECK(out.starts_with("scope#2001 \"home\":\n"));
    CHECK(has(out, "\n  scope#2002 \"kitchen\":\n"));
    CHECK(has(out, "\n    scope#2004 \"shelf\":\n      tick "));
    CHECK(has(out, "\n  scope#2003 \"garden\":\n    tick "));
    CHECK(out.find("\"shelf\"") < out.find("\"garden\""));  // pre-order, as `scopes` lists them
    CHECK(sh.handle("notes kitchen tree").starts_with("scope#2002 \"kitchen\":\n"));
}

TEST_CASE("audit refused <contract> lists only one contract's Denied decisions (M2.241)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit refused [since <tick>] [<contract>]"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    const auto out = sh.handle("audit refused knowledge.assert");
    CHECK(has(out, " Denied (MissingCapability) knowledge.assert"));
    CHECK_FALSE(has(out, "knowledge.close_scope"));
    CHECK(has(sh.handle("audit refused memory.forget"), "no memory.forget decision was Denied"));
    CHECK(has(sh.handle("audit refused no.such"), "no contract named no.such"));
    CHECK(has(sh.handle("audit refused x y"),
              "usage: audit refused [since <tick>] [<contract>] | by reason | by contract"));
}

TEST_CASE("shares <principal> expiring before <tick> limits the expiring list to one principal (M2.248)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares <principal> expiring before <tick>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7 until 20"), "shared"));
    REQUIRE(has(sh.handle("share 2 8 until 20"), "shared"));
    const auto out = sh.handle("shares 7 expiring before 40");
    CHECK(has(out, "claim#1 with principal#7"));
    CHECK_FALSE(has(out, "principal#8"));
    CHECK(has(sh.handle("shares 9 expiring before 40"), "no grant to principal#9 ends before tick 40"));
    CHECK(has(sh.handle("shares x expiring before 40"), "usage: shares <principal> expiring before <tick>"));
}

TEST_CASE("find <word> since <tick> searches only records and notes recorded from a tick on (M2.251)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "find <word> since <tick>"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("remember milk for tea"), "remembered"));  // tick 0
    REQUIRE(has(sh.handle("note home milk in fridge"), "noted"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("remember milk is out"), "remembered"));
    REQUIRE(has(sh.handle("note home milk on shelf"), "noted"));
    const auto out = sh.handle("find milk since 1");
    CHECK(has(out, "milk is out"));
    CHECK(has(out, "milk on shelf"));
    CHECK_FALSE(has(out, "milk for tea"));
    CHECK_FALSE(has(out, "milk in fridge"));
    CHECK(has(sh.handle("find milk since 9"), "nothing recorded since tick 9 mentions \"milk\""));
    CHECK(has(sh.handle("find milk since x"), "usage: find <word> [in | under <scope> | since <tick>]"));
}

TEST_CASE("find <word> in memory since <tick> combines the memory-only and tick filters (M2.253)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "find <word> in memory [as <kind>] since <tick>"));
    REQUIRE(has(sh.handle("scope home"), "created"));
    REQUIRE(has(sh.handle("remember milk for tea"), "remembered"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));               // tick 1
    REQUIRE(has(sh.handle("remember milk is out"), "remembered"));
    REQUIRE(has(sh.handle("note home milk on shelf"), "noted"));
    const auto out = sh.handle("find milk in memory since 1");
    CHECK(has(out, "milk is out"));
    CHECK_FALSE(has(out, "milk for tea"));
    CHECK_FALSE(has(out, "milk on shelf"));  // a knowledge note, not memory
    CHECK(has(sh.handle("find milk in memory since 9"), "no memory record recorded since tick 9 mentions \"milk\""));
    CHECK(has(sh.handle("find milk in memory since x"), "usage: find <word> in memory [as <kind>] [since <tick>]"));
}

TEST_CASE("audit refused by reason <contract> since <tick> counts from a tick on (M2.309)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit refused by reason <contract> [since <tick>]"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));   // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));      // tick 1
    CHECK(has(sh.handle("note chores sweep"), "refused"));  // tick 1
    CHECK(sh.handle("audit refused by reason knowledge.assert since 1") == "  MissingCapability: 1 decision\n");
    CHECK(sh.handle("audit refused by reason knowledge.assert since 0") == "  MissingCapability: 2 decisions\n");
    CHECK(sh.handle("audit refused by reason knowledge.assert since 9") ==
          "no knowledge.assert decision recorded since tick 9 was Denied\n");
    CHECK(has(sh.handle("audit refused by reason knowledge.assert since x"),
              "usage: audit refused by reason <contract> [since <tick>]"));
}

TEST_CASE("audit refused by reason <contract> counts one contract's Denied decisions per reason (M2.308)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit refused by reason <contract> ["));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(sh.handle("audit refused by reason knowledge.assert") == "  MissingCapability: 2 decisions\n");
    CHECK(sh.handle("audit refused by reason memory.record") == "no memory.record decision was Denied\n");
    CHECK(sh.handle("audit refused by reason no.such") == "no contract named no.such\n");
}

TEST_CASE("audit refused by reason counts the Denied decisions per denial reason (M2.250)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit refused by reason"));
    CHECK(has(sh.handle("audit refused by reason"), "no decision in the audit log was Denied"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    const auto out = sh.handle("audit refused by reason");
    CHECK(has(out, "  MissingCapability: 2 decisions\n"));
    CHECK_FALSE(has(out, " Denied ("));  // counts, not the records themselves
    CHECK(has(sh.handle("audit refused by kind"),
              "usage: audit refused [since <tick>] [<contract>] | by reason | by contract"));
}

TEST_CASE("audit refused by contract counts the Denied decisions per contract (M2.254)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit refused by contract"));
    CHECK(has(sh.handle("audit refused by contract"), "no decision in the audit log was Denied"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    const auto out = sh.handle("audit refused by contract");
    CHECK(has(out, "  knowledge.assert: 2 decisions\n"));
    CHECK_FALSE(has(out, "knowledge.close_scope"));
    CHECK(has(sh.handle("audit refused by kind"),
              "usage: audit refused [since <tick>] [<contract>] | by reason | by contract"));
}

TEST_CASE("shares count since <tick> counts only the live grants made from a tick on (M2.338)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count [<principal>] since <tick>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));     // granted at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    CHECK(sh.handle("shares count since 2") == "2 live grants made since tick 2 to 2 principals\n");
    CHECK(sh.handle("shares count 7 since 2") == "1 live grant made since tick 2 to principal#7\n");
    CHECK(sh.handle("shares count since 0") == "3 live grants to 2 principals\n");
    CHECK(has(sh.handle("shares count since x"),
              "usage: shares count [<principal>] [since <tick>] | shares count by principal [since <tick>]"));
}

TEST_CASE("shares count by principal by expiry is the same command in the other order (M2.407)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by principal by expiry [since <tick>] [ending]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 1 8 until 50"), "shared"));
    CHECK(sh.handle("shares count by principal by expiry") == sh.handle("shares count by expiry by principal"));
    CHECK(sh.handle("shares count by principal by expiry since 1") ==
          sh.handle("shares count by expiry by principal since 1"));
    CHECK(has(sh.handle("shares count by principal by expiry"), "principal#8 1 with an end, 0 without"));
}

TEST_CASE("shares count by expiry by principal since <tick> counts only grants made from a tick on (M2.396)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 7 until 50"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    CHECK(sh.handle("shares count by expiry by principal since 2") ==
          "2 live grants made since tick 2: principal#7 1 with an end, 0 without; principal#8 0 with an end, 1 "
          "without\n");
    CHECK(has(sh.handle("shares count by expiry by principal since x"), "usage: shares count"));
}

TEST_CASE("complete help headings offers count and says the rest are your own words (M2.547)") {
    Shell sh;
    CHECK(has(sh.handle("complete help headings "), "\nnext words from help: count; or one of your own: <words>\n"));
    CHECK(has(sh.handle("complete help count headings "),
              "\nnext words from help: count; or one of your own: <words>\n"));
}

TEST_CASE("history names refused <command> since <tick> counts its refused kept entries from a tick on (M2.546)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close 2001"), "close"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "refused"));  // tick 1
    CHECK(sh.handle("history names refused note since 1") == "  note: 1 refused kept\n");
    CHECK(sh.handle("history names refused note since 0") == "  note: 2 refused kept\n");
    CHECK(sh.handle("history names refused scope since 0") == "no refused scope commands in history since tick 0\n");
    CHECK(sh.handle("history names refused note since x") == "usage: history names refused <command> [since <tick>]\n");
}

TEST_CASE("help count headings count gives how many count forms there are, under how many headings (M2.545)") {
    Shell sh;
    const auto out = sh.handle("help count headings count");
    const auto per = sh.handle("help count headings");
    std::size_t forms = 0;
    for (std::size_t at = per.find(": "); at != std::string::npos; at = per.find(": ", per.find('\n', at))) {
        forms += std::stoul(per.substr(at + 2));
    }
    CHECK(out == std::to_string(forms) + " count forms under " + std::to_string(std::ranges::count(per, '\n')) +
                     " headings\n");
    CHECK(has(sh.handle("help session:"), "  help count headings count "));
}

TEST_CASE("history names since <tick> by verdict reads as by verdict since <tick> (M2.544)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("rename 2001 a"), "renamed"));
    CHECK(sh.handle("history names since 1 by verdict") == sh.handle("history names by verdict since 1"));
    CHECK(sh.handle("history names since 1 by verdict") == "  rename: 1 allowed, 0 refused\n");
}

TEST_CASE("complete history names by verdict names the commands history holds (M2.543)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));
    const auto out = sh.handle("complete history names by verdict ");
    CHECK(has(out, "\nnext words from help: since, refused; or one of your own: <command> (one of: "));
    CHECK(has(out, "\ncommands history holds: scope\n"));
}

TEST_CASE("help headings <words> takes several words in any order (M2.542)") {
    Shell sh;
    // `history count by verdict` holds both words, but not side by side in this order.
    const auto out = sh.handle("help headings verdict count");
    CHECK(has(out, "  history: "));
    CHECK(has(out, "  audit: "));
    CHECK(sh.handle("help count headings verdict count") == sh.handle("help count headings count verdict"));
    CHECK(sh.handle("help headings verdict zebra") == "no help form holds \"verdict zebra\"; type help headings\n");
}

TEST_CASE("history names by verdict refused lists only the names with refused kept entries (M2.541)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    CHECK(sh.handle("history names by verdict refused") == "no refused typed commands in history\n");
    REQUIRE(has(sh.handle("close 2001"), "close"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    CHECK(sh.handle("history names by verdict refused") == "  note: 0 allowed, 1 refused\n");
    CHECK(has(sh.handle("help history"), "  history names by verdict refused "));
}

TEST_CASE("help headings count gives how many headings and forms the help has (M2.540)") {
    Shell sh;
    const auto out = sh.handle("help headings count");
    CHECK(out.ends_with(" forms in all\n"));
    // As many headings as `help headings` lists, and as many forms as the full help's form lines.
    const auto headings = sh.handle("help headings");
    const auto all = sh.handle("help");
    std::size_t lines = 0;
    for (std::size_t at = 0; at < all.size();) {
        if (all.compare(at, 2, "  ") == 0) {
            ++lines;
        }
        const std::size_t end = all.find('\n', at);
        at = end == std::string::npos ? all.size() : end + 1;
    }
    CHECK(out == std::to_string(std::ranges::count(headings, '\n')) + " headings, " + std::to_string(lines) +
                     " forms in all\n");
    CHECK(has(sh.handle("help session:"), "  help headings count "));
}

TEST_CASE("history names count since <tick> counts the names with kept entries from a tick on (M2.539)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("rename 2001 a"), "renamed"));  // tick 1
    CHECK(sh.handle("history names count since 1") == "1 command name with kept entries since tick 1\n");
    CHECK(sh.handle("history names count since 0") == "2 command names with kept entries since tick 0\n");
    CHECK(sh.handle("history names count since x") == "usage: history names count [since <tick>]\n");
    CHECK(has(sh.handle("help history"), "  history names count since <tick> "));
}

TEST_CASE("complete help <heading>: offers count, for headings of several words too (M2.538)") {
    Shell sh;
    CHECK(has(sh.handle("complete help history: "), "\nnext words from help: count\n"));
    CHECK(has(sh.handle("complete help goals and models: "), "\nnext words from help: count\n"));
    CHECK(has(sh.handle("complete help history: c"), "\nwords from help that finish \"c\": count\n"));
}

TEST_CASE("history names by verdict <command> shows one command's allowed and refused entries (M2.537)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "close"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    CHECK(sh.handle("history names by verdict note") == "  note: 1 allowed, 1 refused\n");
    CHECK(has(sh.handle("history names by verdict rename"), "no rename commands in history; it holds "));
    CHECK(has(sh.handle("help history"), "  history names by verdict <command> "));
}

TEST_CASE("history names by verdict since <tick> counts only entries typed from a tick on (M2.536)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));  // tick 0
    REQUIRE(has(sh.handle("close 2001"), "close"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));  // tick 1
    CHECK(sh.handle("history names by verdict since 1") == "  note: 0 allowed, 1 refused\n");
    CHECK(has(sh.handle("history names by verdict since 0"), "  scope: 1 allowed, 0 refused\n"));
    CHECK(sh.handle("history names by verdict since x") == "usage: history names by verdict [since <tick>]\n");
    CHECK(has(sh.handle("help history"), "  history names by verdict [since <tick>] "));
}

TEST_CASE("help count headings <words> counts only the count forms holding the words (M2.535)") {
    Shell sh;
    const auto out = sh.handle("help count headings verdict");
    CHECK(has(out, "  history: "));
    CHECK(has(out, "  audit: "));
    CHECK_FALSE(has(out, "  memory: "));
    CHECK(has(out, " count forms (first: history count by command by verdict "));
    CHECK(sh.handle("help count headings zebra") == "no help form holds \"zebra\"; type help headings\n");
    CHECK(has(sh.handle("help session:"), "  help count headings <words> "));
}

TEST_CASE("history names count gives how many command names history holds (M2.533)") {
    Shell sh;
    CHECK(sh.handle("history names count") == "0 command names in history: 0 with kept entries, 0 with let-go ones\n");
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (int i = 0; i < 300; ++i) {
        REQUIRE(has(sh.handle("rename 2001 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history names count") == "2 command names in history: 1 with kept entries, 2 with let-go ones\n");
    CHECK(has(sh.handle("help history"), "  history names count "));
}

TEST_CASE("complete help offers <heading>: once and names the headings on their own line (M2.532)") {
    Shell sh;
    const auto out = sh.handle("complete help ");
    CHECK(has(out, ", <heading>:\n<heading>: is one of: goals and models:, memory:, "));
    const auto line = out.substr(out.find("next words from help: "));
    CHECK_FALSE(line.substr(0, line.find('\n')).contains("memory:"));  // not on the next-word line
}

TEST_CASE("history names marks the names whose every kept entry was refused (M2.531)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close 2001"), "close"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    const auto out = sh.handle("history names");
    CHECK(has(out, "  note: 1 kept, 0 let go (all refused)\n"));
    CHECK(has(out, "  scope: 1 kept, 0 let go\n"));
    CHECK(has(sh.handle("history names since 0"), "  note: 1 kept (all refused)\n"));
    CHECK_FALSE(has(sh.handle("history names refused"), "(all refused)"));  // there every entry is
}

TEST_CASE("help <heading>: count <words> keeps the heading's count forms holding the words (M2.530)") {
    Shell sh;
    const auto out = sh.handle("help history: count verdict");
    CHECK(out.starts_with("  history count by command by verdict "));
    CHECK(has(out, "  history count by verdict <command> "));
    CHECK_FALSE(has(out, "audit count"));  // audit's verdict forms sit under audit:
    CHECK_FALSE(has(out, "  history count refused"));
    CHECK(sh.handle("help history: count zebra") == "no count command has \"zebra\"; type help count\n");
}

TEST_CASE("help <heading>: count lists only the count forms under one heading (M2.529)") {
    Shell sh;
    const auto out = sh.handle("help history: count");
    CHECK(out.starts_with("  history count "));
    CHECK_FALSE(has(out, "  records count"));
    CHECK_FALSE(has(out, "  audit count"));
    // As many forms as `help count headings` counts under history:.
    std::size_t n = 0;
    for (std::size_t at = 0; at < out.size();) {
        if (out.compare(at, 10, "  history ") == 0) {
            ++n;
        }
        const std::size_t end = out.find('\n', at);
        at = end == std::string::npos ? out.size() : end + 1;
    }
    CHECK(has(sh.handle("help count headings"), "  history: " + std::to_string(n) + " count form"));
    CHECK(sh.handle("help zebra: count") == "no help heading zebra:; type help\n");
    CHECK(has(sh.handle("help session:"), "  help <heading>: count [<words>] "));
}

TEST_CASE("history names refused <command> shows one command's refused entries (M2.528)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "close"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    CHECK(sh.handle("history names refused note") == "  note: 1 refused kept, 0 let go\n");
    CHECK(sh.handle("history names refused scope") == "no refused scope commands in history\n");
    CHECK(has(sh.handle("help history"), "  history names refused <command> [since <tick>] "));
}

TEST_CASE("help headings come in the order of the full help (M2.527)") {
    Shell sh;
    const auto all = sh.handle("help");
    const auto headings = sh.handle("help headings");
    // Each listed heading appears in the full help after the one listed before it.
    std::size_t in_help = 0;
    std::size_t listed = 0;
    for (std::size_t at = 0; at < headings.size();) {
        const std::size_t colon = headings.find(": ", at);
        REQUIRE(colon != std::string::npos);
        const std::string heading = headings.substr(at + 2, colon + 1 - at - 2);
        CAPTURE(heading);
        const std::size_t where = all.find("\n" + heading + "\n", in_help);
        CHECK(where != std::string::npos);
        in_help = where == std::string::npos ? in_help : where + 1;
        ++listed;
        const std::size_t end = headings.find('\n', at);
        at = end == std::string::npos ? headings.size() : end + 1;
    }
    CHECK(listed >= 6);
}

TEST_CASE("complete names the commands history holds after a history form's <command> (M2.526)") {
    Shell sh;
    CHECK_FALSE(has(sh.handle("complete history names "), "commands history holds"));  // none yet
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("rename 2001 a"), "renamed"));
    CHECK(has(sh.handle("complete history names "), "\ncommands history holds: rename, scope\n"));
    CHECK_FALSE(has(sh.handle("complete help "), "commands history holds"));  // not a history form
}

TEST_CASE("history names <command> since <tick> counts one command's kept entries from a tick on (M2.525)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("rename 2001 a"), "renamed"));  // tick 1
    CHECK(sh.handle("history names rename since 1") == "  rename: 1 kept\n");
    CHECK(sh.handle("history names scope since 1") == "no scope commands kept since tick 1\n");
    CHECK(sh.handle("history names scope since 0") == "  scope: 1 kept\n");
    CHECK(sh.handle("history names note since 0") == "no note commands in history; it holds rename, scope\n");
    CHECK(sh.handle("history names rename since x") == "usage: history names <command> [since <tick>]\n");
}

TEST_CASE("history names <command> shows one command's kept and let-go entries (M2.524)") {
    Shell sh;
    CHECK(sh.handle("history names rename") == "no typed commands in history\n");
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (int i = 0; i < 300; ++i) {
        REQUIRE(has(sh.handle("rename 2001 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history names rename") == "  rename: 256 kept, 44 let go\n");
    CHECK(sh.handle("history names scope") == "  scope: 0 kept, 1 let go\n");
    CHECK(sh.handle("history names note") == "no note commands in history; it holds rename, scope\n");
    CHECK(has(sh.handle("help history"), "  history names <command> [since <tick>] "));
}

TEST_CASE("complete says when no help form starts with the typed words (M2.523)") {
    Shell sh;
    CHECK(has(sh.handle("complete zebra "), "\nno help form starts with these words; type help\n"));
    CHECK(has(sh.handle("complete history zz"), "\nno help form starts with these words; type help\n"));
    CHECK_FALSE(has(sh.handle("complete history "), "no help form starts"));
}

TEST_CASE("help headings <words> lists only the headings with forms holding the words (M2.522)") {
    Shell sh;
    const auto out = sh.handle("help headings verdict");
    CHECK(has(out, "  history: "));
    CHECK(has(out, "  audit: "));
    CHECK_FALSE(has(out, "  memory: "));
    CHECK(has(out, " lines (first: history count by command by verdict "));
    CHECK(sh.handle("help headings zebra") == "no help form holds \"zebra\"; type help headings\n");
    CHECK(has(sh.handle("help session:"), "  help headings [<words>] "));
}

TEST_CASE("history names by verdict shows each name's allowed and refused kept entries (M2.521)") {
    Shell sh;
    CHECK(sh.handle("history names by verdict") == "no typed commands in history\n");
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "close"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    const auto out = sh.handle("history names by verdict");
    CHECK(has(out, "  note: 1 allowed, 1 refused\n"));
    CHECK(has(out, "  scope: 1 allowed, 0 refused\n"));
    CHECK(has(sh.handle("help history"), "  history names by verdict [since <tick>] "));
}

TEST_CASE("complete names the commands a <command> placeholder stands for (M2.520)") {
    Shell sh;
    const auto out = sh.handle("complete history by command ");
    CHECK(has(out, "; or one of your own: <command> (one of: ls, do, say, "));
    CHECK(has(out, ", history, audit, help, quit)\n"));
    CHECK_FALSE(has(out, "memory:"));                              // headings are not commands
    CHECK_FALSE(has(sh.handle("complete records "), "(one of:"));  // no <command> here
}

TEST_CASE("help <command> count headings counts one command's count forms under each heading (M2.519)") {
    Shell sh;
    const std::string out = sh.handle("help history count headings");
    CHECK(out.starts_with("  history: "));
    CHECK(std::ranges::count(out, '\n') == 1);  // history's count forms all sit under history:
    // The number matches the forms `help history count` lists.
    const std::string listed = sh.handle("help history count");
    std::size_t n = 0;
    for (std::size_t at = 0; at < listed.size();) {
        if (listed.compare(at, 10, "  history ") == 0) {
            ++n;
        }
        const std::size_t end = listed.find('\n', at);
        at = end == std::string::npos ? listed.size() : end + 1;
    }
    CHECK(out.starts_with("  history: " + std::to_string(n) + " count form"));
    CHECK(sh.handle("help zebra count headings") == "no count command for zebra; type help count\n");
}

TEST_CASE("complete says when the typed words are a whole form that nothing may follow (M2.518)") {
    Shell sh;
    CHECK(has(sh.handle("complete history names refused since 3 "),
              "\nno form continues here: the typed words are a whole help form\n"));
    CHECK(has(sh.handle("complete quit "), "\nno form continues here"));
    CHECK_FALSE(has(sh.handle("complete history "), "no form continues"));  // `history` is whole, yet more may follow
    CHECK_FALSE(has(sh.handle("complete zebra "), "no form continues"));    // not a form at all
}

TEST_CASE("history names since <tick> counts only the kept entries typed from a tick on (M2.517)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("rename 2001 a"), "renamed"));  // tick 1
    CHECK(sh.handle("history names since 1") == "  rename: 1 kept\n");
    CHECK(sh.handle("history names since 0") == "  rename: 1 kept\n  scope: 1 kept\n");
    CHECK(sh.handle("history names refused since 1") == "no refused typed commands in history since tick 1\n");
    CHECK(sh.handle("history names since x") ==
          "usage: history names [refused] [since <tick>] | history names by verdict | history names <command>\n");
    for (int i = 0; i < 300; ++i) {
        REQUIRE(has(sh.handle("rename 2001 t" + std::to_string(i)), "renamed"));
    }
    // The let-go entries were typed up to tick 1, so a list from tick 0 on may miss some.
    CHECK(sh.handle("history names since 0") ==
          "  rename: 256 kept\n  (commands typed up to tick 1 were let go; this list may miss some since tick 0; "
          "audit has them)\n");
    CHECK(has(sh.handle("help history"), "  history names [refused] since <tick> "));
}

TEST_CASE("complete help offers the help headings (M2.516)") {
    Shell sh;
    CHECK(
        has(sh.handle("complete help "),
            "\n<heading>: is one of: goals and models:, memory:, knowledge:, reviews:, history:, audit:, session:\n"));
    CHECK(has(sh.handle("complete help h"), "\nwords from help that finish \"h\": headings, history:\n"));
    CHECK_FALSE(has(sh.handle("complete history "), "memory:"));  // only after help
}

TEST_CASE("help headings names each heading's first form (M2.515)") {
    Shell sh;
    const auto headings = sh.handle("help headings");
    CHECK(has(headings, "  session: "));
    CHECK(has(headings, " lines (first: help [command])\n"));
    // The first form is the start of the first line `help <heading>` lists.
    const auto history = sh.handle("help history:");
    const auto line = history.substr(history.find('\n') + 3);
    const auto at = headings.find("  history: ");
    REQUIRE(at != std::string::npos);
    const auto form = headings.substr(headings.find("(first: ", at) + 8);
    CHECK(line.starts_with(form.substr(0, form.find(")\n"))));
    CHECK(has(sh.handle("help count headings"), " count forms (first: records count [as <kind>])\n"));
}

TEST_CASE("help count headings counts the count forms under each help heading (M2.514)") {
    Shell sh;
    const std::string out = sh.handle("help count headings");
    CHECK(out.starts_with("  memory: "));  // goals and models has no count form, so it is left out
    CHECK(has(out, " count forms ("));
    CHECK_FALSE(has(out, "session:"));  // help's own count lines are not count forms
    // The numbers add up to the lines `help count` lists.
    const std::string all = sh.handle("help count");
    std::size_t listed = 0;  // the form lines, not the notes in parentheses at the end
    for (std::size_t at = 0; at < all.size();) {
        if (all.compare(at, 2, "  ") == 0 && all.compare(at, 3, "  (") != 0) {
            ++listed;
        }
        const std::size_t end = all.find('\n', at);
        at = end == std::string::npos ? all.size() : end + 1;
    }
    std::size_t counted = 0;
    for (std::size_t at = out.find(": "); at != std::string::npos; at = out.find(": ", out.find('\n', at))) {
        counted += std::stoul(out.substr(at + 2));
    }
    CHECK(counted == listed);
    CHECK(has(sh.handle("help session:"), "  help [<command>] count headings "));
}

TEST_CASE("history names refused lists only the names with refused entries (M2.513)") {
    Shell sh;
    CHECK(sh.handle("history names refused") == "no refused typed commands in history\n");
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "close"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    CHECK(sh.handle("history names refused") == "  note: 1 refused kept, 0 let go\n");
    REQUIRE(has(sh.handle("scope trips"), "scope#2002"));
    for (int i = 0; i < 300; ++i) {
        REQUIRE(has(sh.handle("rename 2002 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history names refused") == "  note: 0 refused kept, 1 let go\n");
    CHECK(has(sh.handle("help history"), "  history names refused "));
}

TEST_CASE("complete reads optional parts and placeholders in earlier words (M2.512)") {
    Shell sh;
    // `history count [refused [<command>]] [since <tick>]` also allows `since` right away.
    CHECK(has(sh.handle("complete history count "), "\nnext words from help: refused, since, by\n"));
    // A typed kind stands for `<kind>` in `records [<kind>] by use` and `records [<kind>] by size`.
    CHECK(has(sh.handle("complete records trips by "), "\nnext words from help: use, size\n"));
    // A literal word of the help is never read as a placeholder: `history by ` is not `history <n>`.
    CHECK(has(sh.handle("complete history by "), "\nnext words from help: command, verdict\n"));
    CHECK(has(sh.handle("complete history by verdict "),
              "\nnext words from help: refused, since; or one of your own: <n>, <command> (one of: ls, do, "));
}

TEST_CASE("complete finishes the last unfinished word from the help lines (M2.511)") {
    Shell sh;
    CHECK(has(sh.handle("complete history b"), "\nwords from help that finish \"b\": by\n"));
    CHECK(has(sh.handle("complete history count by v"), "\nwords from help that finish \"v\": verdict\n"));
    CHECK(has(sh.handle("complete hist"), "\nwords from help that finish \"hist\": history\n"));
    CHECK_FALSE(has(sh.handle("complete history zz"), "words from help"));
    CHECK_FALSE(has(sh.handle("complete history <"), "words from help"));  // placeholders are not typed
}

TEST_CASE("complete names placeholders apart from words to type (M2.510)") {
    Shell sh;
    CHECK(has(sh.handle("complete history "),
              "\nnext words from help: since, refused, count, names, by; or one of your own: <n>, <command> (one of: "
              "ls, do, "));
    CHECK(has(sh.handle("complete history count "), "\nnext words from help: refused, since, by\n"));
    CHECK(has(sh.handle("complete help "),
              "\nnext words from help: command, count, headings; or one of your own: <command> (one of: ls, do, "));
}

TEST_CASE("complete offers the next words the help lines allow (M2.509)") {
    Shell sh;
    const auto by = sh.handle("complete history by ");
    CHECK(has(by, "\nnext words from help: command, verdict\n"));
    CHECK(has(by, "not run"));  // the model's guess is still only a proposal
    CHECK(has(sh.handle("complete history count by "), "next words from help: command, verdict, reason\n"));
    CHECK_FALSE(has(sh.handle("complete zebra "), "next words"));
}

TEST_CASE("history names lists each command name with its kept and let-go entries (M2.508)") {
    Shell sh;
    CHECK(sh.handle("history names") == "no typed commands in history\n");
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (int i = 0; i < 300; ++i) {
        REQUIRE(has(sh.handle("rename 2001 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history names") == "  rename: 256 kept, 44 let go\n  scope: 0 kept, 1 let go\n");
    CHECK(has(sh.handle("help history"), "  history names "));
}

TEST_CASE("history count by verdict <command> names the commands history holds for an unknown one (M2.507)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    CHECK(sh.handle("history count by verdict zap") == "no zap commands in history; it holds scope\n");
    CHECK(sh.handle("history count by verdict scope") == "1 typed scope command in history: 1 allowed, 0 refused\n");
}

TEST_CASE("history refused by reason <command> names the commands history holds for an unknown one (M2.506)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    CHECK(sh.handle("history refused by reason zap") == "no zap commands in history; it holds scope\n");
    CHECK(sh.handle("history refused by reason scope") ==
          "the Governor refused none of your scope commands still kept\n");
}

TEST_CASE("history <command> names the commands history holds for an unknown one (M2.505)") {
    Shell sh;
    CHECK(sh.handle("history zap") == "no zap commands in history\n");
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    CHECK(sh.handle("history zap") == "no zap commands in history; it holds note, scope\n");
    CHECK(has(sh.handle("history note"), "note: in knowledge scope#2001"));
}

TEST_CASE("history by verdict and by command name the commands history holds for an unknown one (M2.504)") {
    Shell sh;
    CHECK(sh.handle("history by verdict zap") == "no zap commands reached the Governor\n");  // history is empty
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    CHECK(sh.handle("history by verdict zap") == "no zap commands in history; it holds note, scope\n");
    CHECK(sh.handle("history by command zap") == "no zap commands in history; it holds note, scope\n");
    CHECK(has(sh.handle("history by verdict note"), "allowed (1):"));
    CHECK(sh.handle("history by verdict note since 5") == "no note commands reached the Governor since tick 5\n");
}

TEST_CASE("history refused by reason since <tick> keeps the commands typed from a tick on (M2.503)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));     // tick 1
    REQUIRE(has(sh.handle("note 2001 lint"), "refused"));  // tick 1
    CHECK(sh.handle("history refused by reason since 1") == "  MissingCapability: 1 command\n");
    CHECK(sh.handle("history refused by reason note since 0") == "  MissingCapability: 2 commands\n");
    CHECK(sh.handle("history refused by reason since 9") ==
          "the Governor refused none of your typed commands still kept since tick 9\n");
    CHECK(sh.handle("history refused by reason since x") ==
          "usage: history refused by reason [<command>] [since <tick>]\n");
}

TEST_CASE("history count by reason counts the refusals of kept commands per reason in one line (M2.502)") {
    Shell sh;
    CHECK(sh.handle("history count by reason") == "0 refusals of typed commands still kept\n");
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    REQUIRE(has(sh.handle("note 2001 lint"), "refused"));
    CHECK(sh.handle("history count by reason") == "2 refusals of typed commands still kept: MissingCapability 2\n");
    CHECK(has(sh.handle("help history"), "  history count by reason "));
}

TEST_CASE("help headings lists each help heading with how many lines it has (M2.501)") {
    Shell sh;
    const auto headings = sh.handle("help headings");
    CHECK(headings.starts_with("  goals and models: "));  // a heading with no lines of its own is left out
    // Every line of the full help sits under a heading: none is a stray piece of another.
    const auto all = sh.handle("help");
    for (std::size_t at = 0; at < all.size();) {
        const std::size_t end = all.find('\n', at);
        const std::string line = all.substr(at, end - at);
        CHECK((line.starts_with("  ") || line.ends_with(":")));
        at = end + 1;
    }
    for (const char* heading : {"memory:", "knowledge:", "reviews:", "history:", "audit:", "session:"}) {
        CAPTURE(heading);
        const auto at = headings.find(std::string("  ") + heading + " ");
        REQUIRE(at != std::string::npos);
        // The count matches what `help <heading>` lists, less its heading line.
        const auto listed = sh.handle(std::string("help ") + heading);
        const auto n = static_cast<std::size_t>(std::ranges::count(listed, '\n')) - 1;
        CHECK(headings.compare(at + 3 + std::string(heading).size(), std::to_string(n).size() + 1,
                               std::to_string(n) + " ") == 0);
    }
}

TEST_CASE("help <heading>: lists the lines under one help heading (M2.500)") {
    Shell sh;
    const auto audit = sh.handle("help audit:");
    CHECK(audit.starts_with("audit:\n  audit "));
    CHECK_FALSE(has(audit, "\n  history "));
    const auto goals = sh.handle("help goals and models:");
    CHECK(goals.starts_with("goals and models:\n  "));
    CHECK_FALSE(has(goals, "\nmemory:"));
    const auto all = sh.handle("help");
    CHECK(has(all, sh.handle("help memory:")));  // the same lines, in the same order
    CHECK(sh.handle("help nothing:") == "no help heading nothing:; type help\n");
    CHECK(has(sh.handle("help memory"), "no command memory"));  // without the colon, still a command
}

TEST_CASE("help lists the history lines and the audit lines under their own headings (M2.499)") {
    Shell sh;
    const auto help = sh.handle("help");
    const auto history = help.find("\nhistory:\n");
    const auto audit = help.find("\naudit:\n");
    REQUIRE(history != std::string::npos);
    REQUIRE(audit != std::string::npos);
    CHECK(history < audit);
    CHECK(help.find("\n  history ", audit) == std::string::npos);  // no history line under audit
    const auto first_audit = help.find("\n  audit ");
    CHECK(first_audit > audit);  // no audit line under history
    CHECK_FALSE(has(help, "history and audit:"));
}

TEST_CASE("history <command> refused is history refused <command> (M2.497)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    CHECK(sh.handle("history note refused") == sh.handle("history refused note"));
    CHECK(has(sh.handle("history note refused"), "Denied"));
    CHECK(sh.handle("history scope refused") == "the Governor refused none of your scope commands\n");
    CHECK(sh.handle("history note refused since 0") == sh.handle("history refused note since 0"));
}

TEST_CASE("history refused by reason <command> keeps one command's refused entries (M2.496)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    CHECK(sh.handle("history refused by reason note") == "  MissingCapability: 1 command\n");
    CHECK(sh.handle("history refused by reason scope") ==
          "the Governor refused none of your scope commands still kept\n");
}

TEST_CASE("history refused by reason counts the kept refused commands per denial reason (M2.495)") {
    Shell sh;
    CHECK(sh.handle("history refused by reason") == "the Governor refused none of your typed commands still kept\n");
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    REQUIRE(has(sh.handle("note 2001 lint"), "refused"));
    CHECK(sh.handle("history refused by reason") == "  MissingCapability: 2 commands\n");
    CHECK(sh.handle("history refused by reason x y") ==
          "usage: history refused by reason [<command>] [since <tick>]\n");
    CHECK(has(sh.handle("help history"), "  history refused by reason "));
}

TEST_CASE("help audit and help history each point to the other (M2.494)") {
    Shell sh;
    CHECK(
        sh.handle("help history").ends_with("  (see help audit for every decision the Governor made, typed or not)\n"));
    CHECK(sh.handle("help audit")
              .ends_with("  (see help history for your typed commands and what the Governor decided on each)\n"));
    CHECK_FALSE(has(sh.handle("help audit refused"), "see help history"));  // a filtered list stays plain
}

TEST_CASE("history by verdict <n> keeps the last n of each section (M2.491)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    CHECK(sh.handle("history by verdict 1") ==
          "allowed (3):\n"
          "  (2 earlier not shown; history by verdict lists them)\n"
          "  tick 0 close: knowledge scope#2001\n"
          "refused (1):\n"
          "  tick 0 note: in knowledge scope#2001: Denied (MissingCapability) knowledge.assert\n");
    CHECK(sh.handle("history by verdict 9") == sh.handle("history by verdict"));
    CHECK(has(sh.handle("history by verdict 0"), "usage: history by verdict"));
}

TEST_CASE("history by verdict refused lists only the refused commands, grouped by command (M2.490)") {
    Shell sh;
    CHECK(sh.handle("history by verdict refused") == "refused (0):\n");
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    REQUIRE(has(sh.handle("note 2001 lint"), "refused"));
    CHECK(sh.handle("history by verdict refused") ==
          "refused (2):\n"
          "  note:\n"
          "    tick 0 note: in knowledge scope#2001: Denied (MissingCapability) knowledge.assert\n"
          "    tick 0 note: in knowledge scope#2001: Denied (MissingCapability) knowledge.assert\n");
    CHECK(has(sh.handle("help history"), "  history by verdict refused "));
}

TEST_CASE("history count by verdict and history by verdict agree (M2.489)") {
    Shell sh;
    const auto agree = [&](const std::string& suffix) {
        CAPTURE(suffix);
        const auto list = sh.handle("history by verdict" + suffix);
        const auto count = sh.handle("history count by verdict" + suffix);
        if (has(count, "; it holds ")) {  // an unknown command: both name what history holds (M2.507)
            CHECK(list == count);
            return;
        }
        std::size_t allowed = 0;
        std::size_t refused = 0;
        if (list.starts_with("allowed (")) {
            allowed = std::stoul(list.substr(9));
            const auto at = list.find("\nrefused (");
            REQUIRE(at != std::string::npos);
            refused = std::stoul(list.substr(at + 10));
        }
        CHECK(has(count, ": " + std::to_string(allowed) + " allowed, " + std::to_string(refused) + " refused"));
    };
    agree("");
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (const char* suffix : {"", " note", " scope", " since 1", " note since 1", " rename"}) {
        agree(suffix);
    }
    for (std::size_t i = 0; i < Shell::kMaxTyped; ++i) {
        REQUIRE(has(sh.handle("rename 2002 t" + std::to_string(i)), "renamed"));
    }
    for (const char* suffix : {"", " note", " rename", " since 1"}) {
        agree(suffix);
    }
}

TEST_CASE("every history form the shell handles has a help line, by verdict last (M2.488)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));
    const auto help = sh.handle("help history");
    // Each form typed, and the start of its help line.
    const std::vector<std::pair<std::string, std::string>> forms{
        {"history 1", "  history [<n>]"},
        {"history scope", "  history <command> [since <tick>]"},
        {"history since 0", "  history since <tick>"},
        {"history refused", "  history refused [since <tick>]"},
        {"history refused scope", "  history refused <command>"},
        {"history refused 1", "  history refused <n>"},
        {"history count", "  history count [refused] [since <tick>]"},
        {"history count refused scope", "  history count refused <command>"},
        {"history count by command", "  history count by command [since <tick>]"},
        {"history count by command refused", "  history count by command refused"},
        {"history count by command by verdict", "  history count by command by verdict"},
        {"history count by verdict by command", "  history count by verdict by command"},
        {"history count by verdict", "  history count by verdict [since <tick>]"},
        {"history count by verdict scope", "  history count by verdict <command>"},
        {"history by command", "  history by command "},
        {"history by command since 0", "  history by command since <tick>"},
        {"history by command scope", "  history by command <command>"},
        {"history by command refused", "  history by command refused"},
        {"history by verdict", "  history by verdict [<command>] [since <tick>]"},
    };
    for (const auto& [typed, line] : forms) {
        CAPTURE(typed);
        CHECK_FALSE(sh.handle(typed).starts_with("usage:"));
        CHECK(has(help, line));
    }
    // `history by verdict` is listed with the list forms, after `history by command refused`.
    CHECK(help.find("  history by verdict ") > help.find("  history by command refused"));
}

TEST_CASE("history by verdict shows a refused command's decisions and reasons (M2.487)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    const auto out = sh.handle("history by verdict");
    CHECK(has(out,
              "refused (1):\n  tick 0 note: in knowledge scope#2001: Denied (MissingCapability) knowledge.assert\n"));
    CHECK(has(out, "  tick 0 scope: create knowledge scope \"chores\"\n"));  // allowed ones stay plain
    CHECK(has(sh.handle("history refused"),
              "note: in knowledge scope#2001: Denied (MissingCapability) knowledge.assert\n"));
}

TEST_CASE("history by verdict <command> keeps one command's entries (M2.486)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    CHECK(sh.handle("history by verdict note") ==
          "allowed (1):\n"
          "  tick 0 note: in knowledge scope#2001\n"
          "refused (1):\n"
          "  tick 0 note: in knowledge scope#2001: Denied (MissingCapability) knowledge.assert\n");
    CHECK(sh.handle("history by verdict rename") == "no rename commands in history; it holds close, note, scope\n");
    CHECK(sh.handle("history by verdict note since 1") == "no note commands reached the Governor since tick 1\n");
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (std::size_t i = 0; i < Shell::kMaxTyped; ++i) {
        REQUIRE(has(sh.handle("rename 2002 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history by verdict note") ==
          "no note commands reached the Governor\n  (2 earlier let go: 1 allowed, 1 refused; audit has them)\n");
}

TEST_CASE("history by verdict since <tick> keeps the commands typed from a tick on (M2.485)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));   // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));    // tick 1
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));  // tick 1
    CHECK(sh.handle("history by verdict since 1") ==
          "allowed (1):\n"
          "  tick 1 note: in knowledge scope#2001\n"
          "refused (0):\n");
    CHECK(sh.handle("history by verdict since 5") == "no typed commands reached the Governor since tick 5\n");
    CHECK(sh.handle("history by verdict since x") == "usage: history by verdict [<command>] [since <tick>]\n");
    CHECK(sh.handle("history by verdict now 1") == "usage: history by verdict [<command>] [since <tick>]\n");
    for (std::size_t i = 0; i < Shell::kMaxTyped; ++i) {
        REQUIRE(has(sh.handle("rename 2001 t" + std::to_string(i)), "renamed"));  // tick 1
    }
    const auto later = sh.handle("history by verdict since 1");
    CHECK(has(later,
              "  (commands typed up to tick 1 were let go; this list may miss some since tick 1; audit has "
              "them)\n"));
    CHECK_FALSE(has(later, "earlier let go"));
}

TEST_CASE("history by verdict lists the kept typed commands, allowed then refused (M2.484)") {
    Shell sh;
    CHECK(sh.handle("history by verdict") == "no typed commands reached the Governor\n");
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    CHECK(sh.handle("history by verdict") ==
          "allowed (3):\n"
          "  tick 0 scope: create knowledge scope \"chores\"\n"
          "  tick 0 note: in knowledge scope#2001\n"
          "  tick 0 close: knowledge scope#2001\n"
          "refused (1):\n"
          "  tick 0 note: in knowledge scope#2001: Denied (MissingCapability) knowledge.assert\n");
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (std::size_t i = 0; i < Shell::kMaxTyped; ++i) {
        REQUIRE(has(sh.handle("rename 2002 t" + std::to_string(i)), "renamed"));
    }
    const auto later = sh.handle("history by verdict");
    CHECK(has(later, "refused (0):\n"));
    CHECK(has(later, " earlier let go: 4 allowed, 1 refused; audit has them)\n"));
    CHECK(has(sh.handle("help history"), "  history by verdict "));
}

TEST_CASE("history since <tick> says when commands from that tick on were let go (M2.483)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));        // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));        // tick 1
    REQUIRE(has(sh.handle("rename 2001 early"), "renamed"));  // tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));        // tick 2
    CHECK_FALSE(has(sh.handle("history since 1"), "were let go"));
    for (std::size_t i = 0; i < Shell::kMaxTyped; ++i) {
        REQUIRE(has(sh.handle("rename 2001 t" + std::to_string(i)), "renamed"));  // tick 2
    }
    const std::string note =
        "  (commands typed up to tick 1 were let go; this list may miss some since tick 1; "
        "audit has them)\n";
    CHECK(has(sh.handle("history since 1"), note));
    CHECK_FALSE(has(sh.handle("history since 2"), "were let go"));
    CHECK(sh.handle("history scope since 1") == "no scope commands since tick 1\n" + note);
}

TEST_CASE("the shell's setup writes no audit record, so audit counts start at the first command (M2.482)") {
    Shell sh;
    CHECK(sh.handle("audit count by contract") == "0 decisions in the audit log\n");
    REQUIRE(has(sh.handle("scope trips"), "created"));
    CHECK(sh.handle("audit count by contract") ==
          "2 decisions in the audit log: knowledge.assert 1, knowledge.create_scope 1\n");
}

TEST_CASE("help <command> <words> lists only that command's forms holding the words (M2.481)") {
    Shell sh;
    const auto refused = sh.handle("help history refused");
    CHECK(refused.starts_with("  history refused "));
    std::size_t at = 0;
    while (at < refused.size()) {
        const std::size_t end = refused.find('\n', at);
        const std::string line = refused.substr(at, end - at);
        CHECK(line.starts_with("  history "));
        CHECK(has(line.substr(0, line.find("  ", 2)), "refused"));
        at = end + 1;
    }
    CHECK_FALSE(has(refused, "history keeps your last"));
    CHECK(has(sh.handle("help audit by verdict"), "  audit count by verdict "));
    CHECK(sh.handle("help audit zebra") == "no audit form holds \"zebra\"; type help audit\n");
    CHECK(has(sh.handle("help history count"), "  history count by verdict "));  // still the count forms
}

TEST_CASE("help <command> lists every form of a reader command (M2.480)") {
    Shell sh;
    for (const char* command : {"audit", "records", "shares", "scopes", "kinds", "retractions"}) {
        const auto help = sh.handle(std::string("help ") + command);
        const std::string prefix = std::string("  ") + command + " ";
        CHECK(help.starts_with(prefix));
        CHECK(has(help, "\n" + prefix));  // more than one form
        std::size_t at = 0;
        while (at < help.size()) {
            const std::size_t end = help.find('\n', at);
            CHECK((help.compare(at, prefix.size(), prefix) == 0 || help.compare(at, 7, "  (see ") == 0));
            at = end + 1;
        }
    }
    CHECK(has(sh.handle("help audit"), "\n  audit count by verdict "));
}

TEST_CASE("help history lists every history form (M2.479)") {
    Shell sh;
    const auto help = sh.handle("help history");
    CHECK(help.starts_with("  history [<n>]"));
    CHECK(has(help, "\n  history refused <command> "));
    CHECK(has(help, "\n  history count by verdict "));
    CHECK(has(help, "\n  history by command "));
    CHECK(has(help, "the audit log keeps every one)\n"));
    CHECK_FALSE(has(help, "\n  audit "));
}

TEST_CASE("history <n> says how many commands were let go besides those not shown (M2.477)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (int i = 0; i < 300; ++i) {
        REQUIRE(has(sh.handle("rename 2001 t" + std::to_string(i)), "renamed"));
    }
    const auto last = sh.handle("history 2");
    CHECK(has(last,
              "  (45 earlier typed commands not kept; audit has them)\n"
              "  (254 earlier typed commands not shown; history lists them)\n"));
}

TEST_CASE("history count refused names the commands of the refused entries let go (M2.478)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (std::size_t i = 0; i < Shell::kMaxTyped; ++i) {
        REQUIRE(has(sh.handle("rename 2002 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history count refused") ==
          "0 typed commands refused, and 1 earlier refused command let go: note 1 (audit has them)\n");
    CHECK(sh.handle("history count refused note") ==
          "0 typed note commands refused, and 1 earlier refused note command let go (audit has them)\n");
}

TEST_CASE("history count by command refused adds each command's let-go refused entries (M2.476)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    CHECK(sh.handle("history count by command refused") == "1 typed command refused: note 1\n");
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (std::size_t i = 0; i < Shell::kMaxTyped; ++i) {
        REQUIRE(has(sh.handle("rename 2002 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history count by command refused") ==
          "0 typed commands refused: note 0 (+1 let go); 1 earlier refused let go (audit has them)\n");
    CHECK(sh.handle("history count by command refused since 1") == "0 typed commands refused since tick 1\n");
}

TEST_CASE("history by command refused lists a command whose refused entries were all let go (M2.475)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (std::size_t i = 0; i < Shell::kMaxTyped; ++i) {
        REQUIRE(has(sh.handle("rename 2002 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history by command refused") ==
          "  note: 0 commands, none refused; 1 earlier refused let go (audit has them)\n");
    CHECK(sh.handle("history by command refused since 1") == "no typed command was refused since tick 1\n");
}

TEST_CASE("history by command lists a command whose entries were all let go (M2.474)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (int i = 0; i < 300; ++i) {
        REQUIRE(has(sh.handle("rename 2001 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history by command") ==
          "  rename: 256 commands, none refused; 44 earlier let go (audit has them)\n"
          "  scope: 0 commands, none refused; 1 earlier let go (audit has them)\n");
    CHECK(sh.handle("history by command scope") ==
          "  scope: 0 commands, none refused; 1 earlier let go (audit has them)\n");
    CHECK(sh.handle("history by command since 1") == "no typed commands reached the Governor since tick 1\n");
}

TEST_CASE("help history says how many typed commands history keeps (M2.473)") {
    Shell sh;
    const auto help = sh.handle("help history");
    CHECK(help.starts_with("  history [<n>]"));
    CHECK(has(help, "\n  (history keeps your last " + std::to_string(Shell::kMaxTyped) +
                        " typed commands and says how many it let go; the audit log keeps every one)\n"));
    CHECK_FALSE(has(sh.handle("help audit"), "history keeps"));
}

TEST_CASE("history count by command by verdict shows each command's let-go entries (M2.472)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (int i = 0; i < 300; ++i) {
        REQUIRE(has(sh.handle("rename 2002 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history count by command by verdict refused") ==
          "256 typed commands in history, 0 refused: note 0 of 0 refused (+2 let go, 1 refused); 49 earlier let go: "
          "48 allowed, 1 refused (audit has them)\n");
    const auto all = sh.handle("history count by verdict by command");
    CHECK(has(all, "rename 0 of 256 refused (+44 let go, 0 refused)"));
    CHECK(has(all, "scope 0 of 0 refused (+2 let go, 0 refused)"));
    CHECK(sh.handle("history count by command by verdict since 1") ==
          "0 typed commands in history since tick 1, 0 refused\n");
}

TEST_CASE("history count refused <command> counts one command's refused entries and those let go (M2.471)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    CHECK(sh.handle("history count refused note") == "1 typed note command refused\n");
    CHECK(sh.handle("history count refused rename") == "0 typed rename commands refused\n");
    CHECK(sh.handle("history count refused note since 99") == "0 typed note commands refused since tick 99\n");
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (std::size_t i = 0; i < Shell::kMaxTyped; ++i) {
        REQUIRE(has(sh.handle("rename 2002 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history count refused note") ==
          "0 typed note commands refused, and 1 earlier refused note command let go (audit has them)\n");
    CHECK(has(sh.handle("history count refused note since"), "usage: history count [refused [<command>]]"));
}

TEST_CASE("history count by command shows each command's let-go entries beside its kept ones (M2.470)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (int i = 0; i < 300; ++i) {
        REQUIRE(has(sh.handle("rename 2001 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history count by command") ==
          "256 typed commands in history: rename 256 (+44 let go), scope 0 (+1 let go); 45 earlier let go (audit "
          "has them)\n");
    CHECK(sh.handle("history count by command since 1") == "0 typed commands in history since tick 1\n");
}

TEST_CASE("history count by verdict says apart how many allowed and refused commands were let go (M2.469)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (std::size_t i = 0; i < Shell::kMaxTyped; ++i) {
        REQUIRE(has(sh.handle("rename 2002 t" + std::to_string(i)), "renamed"));
    }
    const auto total = sh.handle("history count by verdict");
    CHECK(has(total, " refused; "));
    CHECK(has(total, " earlier let go: "));
    CHECK(has(total, " allowed, 1 refused (audit has them)\n"));
    CHECK(sh.handle("history count by verdict note") ==
          "0 typed note commands in history: 0 allowed, 0 refused; 2 earlier let go: 1 allowed, 1 refused (audit has "
          "them)\n");
    CHECK_FALSE(has(sh.handle("history count by verdict note since 1"), "let go"));
    CHECK_FALSE(has(sh.handle("history count by verdict rename"), "let go"));
}

TEST_CASE("history refused <command> says how many of that command's refused entries were let go (M2.468)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    REQUIRE(has(sh.handle("history refused note"), "note: "));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (std::size_t i = 0; i < Shell::kMaxTyped; ++i) {
        REQUIRE(has(sh.handle("rename 2002 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history refused note") ==
          "the Governor refused none of your note commands still kept; 1 earlier refused note command was let go "
          "(audit has them)\n");
    CHECK(sh.handle("history refused rename") == "the Governor refused none of your rename commands\n");
    CHECK(sh.handle("history refused note since 1") ==
          "the Governor refused none of your note commands since tick 1\n");
}

TEST_CASE("the typed history keeps kMaxTyped named commands; range markers take no slot (M2.467)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (int i = 0; i < 300; ++i) {
        REQUIRE(has(sh.handle("rename 2001 t" + std::to_string(i)), "renamed"));
    }
    const auto count = sh.handle("history count");
    CHECK(count.starts_with(std::to_string(aios::shell::Shell::kMaxTyped) + " typed commands in history"));
    CHECK(has(sh.handle("history 1"), "rename: knowledge scope#2001 to \"t299\""));
    // Goals add unnamed markers only; the record stays bounded all the same.
    for (int i = 0; i < 600; ++i) {
        REQUIRE(has(sh.handle("do read 1"), "completed"));
    }
    CHECK(has(sh.handle("history count"), "typed commands in history"));
}

TEST_CASE("history <command> says how many of that command's entries were let go (M2.466)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));
    for (int i = 0; i < 300; ++i) {
        REQUIRE(has(sh.handle("rename 2001 t" + std::to_string(i)), "renamed"));
    }
    const auto renames = sh.handle("history rename");
    CHECK(has(renames, "  (44 earlier rename commands not kept; audit has them)\n"));
    CHECK_FALSE(has(renames, "earlier typed command"));
    CHECK(sh.handle("history scope") ==
          "no scope commands in history\n  (1 earlier scope command not kept; audit has "
          "them)\n");
    CHECK(sh.handle("history note") == "no note commands in history; it holds rename, scope\n");
}

TEST_CASE("history count and history count by command say how many typed commands were let go (M2.465)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope trips"), "created"));
    CHECK(sh.handle("history count") == "1 typed command in history\n");
    for (int i = 0; i < 300; ++i) {
        REQUIRE(has(sh.handle("rename 2001 t" + std::to_string(i)), "renamed"));
    }
    const auto count = sh.handle("history count");
    CHECK(count == ("256 typed commands in history, and 45 earlier typed commands let go (audit has them)\n"));
    const auto by = sh.handle("history count by command");
    CHECK(by.ends_with("; 45 earlier let go (audit has them)\n"));
    CHECK_FALSE(has(sh.handle("history count by command since 1"), "let go"));
}

TEST_CASE("history count refused says apart the refused commands let go (M2.464)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    CHECK(sh.handle("history count refused") == "1 typed command refused\n");
    for (int i = 0; i < 300; ++i) {
        REQUIRE(has(sh.handle("rename 2002 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history count refused") ==
          "0 typed commands refused, and 1 earlier refused command let go: note 1 (audit has them)\n");
    CHECK(sh.handle("history count refused since 1") == "0 typed commands refused since tick 1\n");
}

TEST_CASE("history refused says how many refused commands fell out of the bounded history (M2.235)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note 2001 sweep"), "noted"));
    REQUIRE(has(sh.handle("close 2001"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("note 2001 dust"), "refused"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    CHECK_FALSE(has(sh.handle("history refused"), "not kept"));
    for (int i = 0; i < 300; ++i) {
        REQUIRE(has(sh.handle("rename 2002 t" + std::to_string(i)), "renamed"));
    }
    CHECK(sh.handle("history refused") ==
          "the Governor refused none of your typed commands still kept; 1 earlier "
          "refused command was let go (audit has them)\n");
    CHECK(sh.handle("history refused since 1") == "the Governor refused none of your typed commands since tick 1\n");
    REQUIRE(has(sh.handle("note 2001 again"), "refused"));
    const auto listed = sh.handle("history refused");
    CHECK(has(listed, "  (1 earlier refused command not kept; audit has them)\n"));
    CHECK(has(listed, "note: in knowledge scope#2001: Denied"));
    CHECK_FALSE(has(listed, "earlier typed command"));
    CHECK(has(sh.handle("history"), "earlier typed commands not kept; audit has them)\n"));
}

TEST_CASE("kinds count by use <kind> ... unused names that kind's records never recalled (M2.463)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds count by use <kind> [since <tick>] [unused]"));
    const auto milk = sh.handle("remember buy milk");
    const auto id =
        milk.substr(milk.find("claim#"), milk.find_first_of(" \n", milk.find("claim#")) - milk.find("claim#"));
    CHECK(sh.handle("kinds count by use note unused") == "kind note: 0 of 1 live record recalled (" + id + ")\n");
    CHECK(sh.handle("kinds count by use note") == "kind note: 0 of 1 live record recalled\n");
    CHECK(sh.handle("kinds count by use note since 0 unused") == sh.handle("kinds count by use note unused"));
}

TEST_CASE("shares count by use ... unused names the grants never recalled (M2.462)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by use [since <tick>] [unused]"));
    CHECK(has(sh.handle("help"), "shares count by use <principal> [since <tick>] [unused]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 1 8"), "shared"));
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77});
    CHECK(sh.handle("shares count by use unused") == "2 live grants: 1 recalled, 1 never (claim#1 to principal#8)\n");
    CHECK(sh.handle("shares count by use 8 since 0 unused") ==
          "1 live grant to principal#8: 0 recalled, 1 never (claim#1 to principal#8)\n");
    CHECK(sh.handle("shares count by use 7 unused") == "1 live grant to principal#7: 1 recalled, 0 never\n");
}

TEST_CASE("records count by use ... unused names the records never recalled (M2.461)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records count by use [as <kind>] [unused]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // an intent, which the goal recalls
    const auto milk = sh.handle("remember buy milk");
    const auto id =
        milk.substr(milk.find("claim#"), milk.find_first_of(" \n", milk.find("claim#")) - milk.find("claim#"));
    const auto out = sh.handle("records count by use unused");
    CHECK(out == "2 live records: 1 recalled, 1 never (" + id + ")\n");
    CHECK(sh.handle("records count by use") == "2 live records: 1 recalled, 1 never\n");
    CHECK(sh.handle("records count by use as note since 0 unused") ==
          "1 live record of kind note: 0 recalled, 1 never (" + id + ")\n");
    CHECK(sh.handle("records count by use as intent unused") == "1 live record of kind intent: 1 recalled, 0 never\n");
}

TEST_CASE("help count names the trailing filters its forms take (M2.460)") {
    Shell sh;
    const auto all = sh.handle("help count");
    CHECK(has(all,
              "  (filters: unused, nonempty, retracted, ending, unread, denied, refused; each form shows the "
              "ones it takes)\n"));
    CHECK(has(sh.handle("help shares count"), "  (filters: unused, ending; each form shows the ones it takes)\n"));
    CHECK_FALSE(has(sh.handle("help count by verdict"), "unused"));
    CHECK_FALSE(has(sh.handle("help history count by command [since"), "(filters:"));
}

TEST_CASE("scopes count by notes by use ... unread lists only scopes never read before (M2.459)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by notes by use [under <scope>] [since <tick>] [unread]"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("scope other"), "created"));
    REQUIRE(has(sh.handle("notes trips"), "note"));
    const auto out = sh.handle("scopes count by notes by use unread");
    CHECK(out.starts_with("2 open knowledge scopes: scope#2002 \"other\" 0 (never read)"));
    CHECK_FALSE(has(out, "\"trips\""));
    // The count above read both scopes, so now none was never read.
    CHECK(sh.handle("scopes count by use by notes since 0 unread") == "2 open knowledge scopes\n");
}

TEST_CASE("audit count by verdict by contract ... denied lists only contracts with a Denied decision (M2.458)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit count by verdict by contract [<prefix>] [since <tick>] [denied]"));
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    const auto all = sh.handle("audit count by verdict by contract");
    CHECK(has(all, "knowledge.create_scope 0 of"));
    const auto out = sh.handle("audit count by verdict by contract denied");
    CHECK(out.substr(0, out.find(':')) == all.substr(0, all.find(':')));
    CHECK(has(out, "knowledge.assert 1 of"));
    CHECK_FALSE(has(out, "knowledge.create_scope"));
    CHECK(has(sh.handle("audit count by contract by verdict knowledge. since 0 denied"), "knowledge.assert ("));
}

TEST_CASE("scopes count by retractions ... retracted lists only scopes with a retraction (M2.457)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by retractions [under <scope>] [since <tick>] [retracted]"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("scope other"), "created"));
    const auto a = sh.handle("note trips alpha");
    REQUIRE(
        has(sh.handle("retract " + a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6)), "retracted"));
    CHECK(has(sh.handle("scopes count by retractions"), "\"other\" 0 retracted"));
    const auto out = sh.handle("scopes count by retractions retracted");
    CHECK(out == "2 open knowledge scopes: scope#2001 \"trips\" 1 retracted (0 notes)\n");
    CHECK(sh.handle("scopes count by retractions since 0 retracted") == out);
}

TEST_CASE("kinds count by records ... nonempty lists only kinds holding a live record (M2.456)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds count by records [nonempty]"));
    REQUIRE(has(sh.handle("remember buy milk"), "remembered"));
    REQUIRE(has(sh.handle("declare chore"), "declared"));
    const auto all = sh.handle("kinds count by records");
    CHECK(has(all, "chore 0"));
    const auto out = sh.handle("kinds count by records nonempty");
    CHECK(out.substr(0, out.find(':')) == all.substr(0, all.find(':')));
    CHECK_FALSE(has(out, "chore"));
    CHECK(has(out, "note 1"));
    CHECK(sh.handle("kinds count by records since 0 nonempty") == out);
}

TEST_CASE("shares count by expiry by principal ending lists only principals with an ending grant (M2.455)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by expiry by principal [since <tick>] [ending]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 1 8 until 50"), "shared"));
    CHECK(has(sh.handle("shares count by expiry by principal"), "principal#7 0 with an end, 1 without"));
    const auto out = sh.handle("shares count by expiry by principal ending");
    CHECK(out == "2 live grants: principal#8 1 with an end, 0 without\n");
    CHECK(sh.handle("shares count by principal by expiry since 0 ending") == out);
}

TEST_CASE("scopes count by use ... unread names the scopes not read (M2.454)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by use [under <scope>] [since <tick>] [unread]"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("scope other"), "created"));
    REQUIRE(has(sh.handle("notes trips"), "note"));
    CHECK(sh.handle("scopes count by use unread") ==
          "2 open knowledge scopes: 1 read, 1 never (scope#2002 \"other\")\n");
    CHECK(sh.handle("scopes count by use") == "2 open knowledge scopes: 1 read, 1 never\n");
    CHECK(sh.handle("scopes count by use under trips unread") == "1 open knowledge scope: 1 read, 0 never\n");
    CHECK(has(sh.handle("scopes count by use since x unread"), "usage: scopes count by use"));
}

TEST_CASE("kinds count by records by use unused lists only kinds with a record never recalled (M2.453)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds count by records by use [since <tick>] [unused]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // an intent, which the goal recalls
    REQUIRE(has(sh.handle("remember buy milk"), "remembered"));
    const auto all = sh.handle("kinds count by records by use");
    CHECK(has(all, "intent 1 of 1"));
    CHECK(has(all, "note 0 of 1"));
    const auto out = sh.handle("kinds count by records by use unused");
    CHECK(out == all.substr(0, all.find(':')) + ": note 0 of 1\n");
    CHECK(sh.handle("kinds count by use by records since 0 unused") == out);
}

TEST_CASE("every command that is not a reader drops a pending yes/no question (M2.452)") {
    const std::vector<std::string> acting{"do read 1",
                                          "say find the budget",
                                          "approve",
                                          "cancel",
                                          "share 1 7",
                                          "unshare 1 7",
                                          "unshare all 7",
                                          "scope trips",
                                          "rename 2001 x",
                                          "note plans a",
                                          "remember buy milk",
                                          "declare chore",
                                          "forget 1",
                                          "close 2001",
                                          "drop 1",
                                          "keep 1",
                                          "snooze 1 5",
                                          "reconsider 1",
                                          "retract 1",
                                          "restore 1",
                                          "promote 1 2001",
                                          "model use intent 1",
                                          "reviews",
                                          "export",
                                          "ask plans scope.name"};
    for (const auto& line : acting) {
        CAPTURE(line);
        Shell sh;
        REQUIRE(has(sh.handle("scope plans"), "created"));
        REQUIRE(has(sh.handle("say move the budget into the holiday photo"), "yes/no"));
        sh.handle(line);
        if (line.starts_with("say ")) {
            continue;  // say asks its own question
        }
        CHECK(has(sh.handle("yes"), "nothing to confirm"));
    }
    for (const char* line : {"history", "help", "complete hist", "records", "scopes", "explain"}) {
        CAPTURE(line);
        Shell sh;
        REQUIRE(has(sh.handle("say move the budget into the holiday photo"), "yes/no"));
        sh.handle(line);
        CHECK_FALSE(has(sh.handle("yes"), "nothing to confirm"));  // a reader keeps the question
    }
}

TEST_CASE("records count by kind by use unused lists only kinds with a record never recalled (M2.451)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records count by kind by use [since <tick>] [unused]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // records an intent, which the goal recalls
    REQUIRE(has(sh.handle("remember buy milk"), "remembered"));
    REQUIRE(has(sh.handle("remember buy eggs"), "remembered"));
    const auto r = sh.handle("records");
    const auto note = r.substr(r.rfind("claim#") + 6, r.find(' ', r.rfind("claim#")) - r.rfind("claim#") - 6);
    REQUIRE(has(sh.handle("recall " + note), "buy"));
    const auto all = sh.handle("records count by kind by use");
    CHECK(has(all, "1 of 1 intent"));
    CHECK(has(all, "1 of 2 note"));
    const auto out = sh.handle("records count by kind by use unused");
    CHECK(out == all.substr(0, all.find(':')) + ": 1 of 2 note\n");
    CHECK(sh.handle("records count by use by kind since 0 unused") == out);
}

TEST_CASE("shares count by principal by use unused lists only principals with a grant never recalled (M2.450)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by principal by use [since <tick>] [unused]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 1 8"), "shared"));
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77});
    CHECK(has(sh.handle("shares count by principal by use"), "1 of 1 to principal#7"));
    const auto out = sh.handle("shares count by principal by use unused");
    CHECK(out == "2 live grants, 1 recalled: 0 of 1 to principal#8\n");
    CHECK(sh.handle("shares count by use by principal since 0 unused") == out);
}

TEST_CASE("scopes count by notes ... nonempty lists only scopes holding a note (M2.449)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by notes [under <scope>] [nonempty]"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("scope other"), "created"));
    REQUIRE(has(sh.handle("note trips alpha"), "noted"));
    CHECK(sh.handle("scopes count by notes nonempty") == "2 open knowledge scopes: scope#2001 \"trips\" 1\n");
    CHECK(sh.handle("scopes count by notes since 0 nonempty") == sh.handle("scopes count by notes nonempty"));
    CHECK(sh.handle("scopes count by notes under other nonempty") == "1 open knowledge scope\n");
    CHECK(has(sh.handle("scopes count by notes since x nonempty"), "usage: scopes count"));
}

TEST_CASE("retractions count by scope ... retracted lists only scopes with a retraction (M2.448)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions count by scope [since <tick>] [retracted]"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("scope other"), "created"));
    const auto a = sh.handle("note trips alpha");
    REQUIRE(
        has(sh.handle("retract " + a.substr(a.find("claim#") + 6, a.find('\n') - a.find("claim#") - 6)), "retracted"));
    CHECK(has(sh.handle("retractions count by scope"), "\"other\" 0"));
    const auto out = sh.handle("retractions count by scope retracted");
    CHECK(out == "1 claim is retracted in the knowledge scopes you can read: scope#2001 \"trips\" 1\n");
    CHECK(sh.handle("retractions count by scope since 0 retracted") == out);
    CHECK(sh.handle("retractions count by scope under trips since 0 retracted") == out);
    CHECK(has(sh.handle("retractions count by scope since x retracted"), "usage: retractions count by scope"));
}

TEST_CASE("help <command> count <words> filters one command's count forms by words (M2.447)") {
    Shell sh;
    CHECK(has(sh.handle("help"),
              "  help [<command>] count <words>  only the count commands whose form holds the words\n"));
    const auto out = sh.handle("help shares count by use");
    CHECK(has(out, "  shares count by use [since <tick>]"));
    CHECK(has(out, "  shares count by principal by use"));
    CHECK_FALSE(has(out, "  records count"));
    CHECK_FALSE(has(out, "  shares count by expiry [since"));
    CHECK(sh.handle("help records count by nothing") == "no count command has \"by nothing\"; type help count\n");
    CHECK(sh.handle("help records count") == sh.handle("help records count "));
}

TEST_CASE("history count by command by verdict refused lists only the commands with a refusal (M2.446)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history count by command by verdict [refused] [since <tick>]"));
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    const auto all = sh.handle("history count by command by verdict");
    const auto out = sh.handle("history count by command by verdict refused");
    CHECK(out.substr(0, out.find(':')) == all.substr(0, all.find(':')));
    CHECK(has(out, ": note 1 of 2 refused\n"));
    CHECK(has(all, "scope 0 of 1 refused"));
    CHECK(sh.handle("history count by verdict by command since 0 refused") == out);
    CHECK(sh.handle("history count by command by verdict refused since 0") == out);
    CHECK(has(sh.handle("history count by command by verdict refused since x"), "usage: history count"));
}

TEST_CASE("audit count by verdict by contract <prefix> limits the line to contracts with a prefix (M2.445)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit count by verdict by contract [<prefix>] [since <tick>] [denied]"));
    CHECK(has(sh.handle("help"), "audit count by contract by verdict [<prefix>] [since <tick>] [denied]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    const auto out = sh.handle("audit count by verdict by contract knowledge.");
    CHECK(has(out, "in the audit log for contracts starting \"knowledge.\": knowledge."));
    CHECK_FALSE(has(out, "object.read"));
    const auto other = sh.handle("audit count by contract by verdict object. since 0");
    CHECK(has(other, ": object.read ("));
    CHECK_FALSE(has(other, "knowledge."));
    CHECK(has(sh.handle("audit count by verdict by contract nothing."), "0 decisions"));
    CHECK(has(sh.handle("audit count by verdict by contract x since y"), "usage: audit count"));
}

TEST_CASE("help count <words> lists only the count forms that hold the words (M2.444)") {
    Shell sh;
    CHECK(has(sh.handle("help"),
              "  help [<command>] count <words>  only the count commands whose form holds the words\n"));
    const auto out = sh.handle("help count by use");
    CHECK(has(out, "  records count by kind by use"));
    CHECK(has(out, "  scopes count by use [under <scope>]"));
    CHECK_FALSE(has(out, "  audit count"));
    CHECK_FALSE(has(out, "  records count by kind [since"));
    for (std::size_t at = 0; at < out.size(); at = out.find('\n', at) + 1) {
        const auto line = out.substr(at, out.find('\n', at) - at);
        CHECK((line.substr(0, line.find("  ", 2)).find("by use") != std::string::npos || line.starts_with("  (")));
    }
    CHECK(sh.handle("help count by nothing") == "no count command has \"by nothing\"; type help count\n");
    CHECK(has(sh.handle("help count verdict"), "  history count by verdict [since <tick>]"));
}

TEST_CASE("help count lists each count command once, not its other order (M2.443)") {
    Shell sh;
    const auto all = sh.handle("help count");
    CHECK(has(all, "records count by kind by use"));
    CHECK_FALSE(has(all, "records count by use by kind"));
    CHECK_FALSE(has(all, "the same, in the other order"));
    CHECK(has(all, "(each `by A by B` form also takes `by B by A`)\n"));
    CHECK(has(sh.handle("help"), "records count by use by kind"));  // the full help still lists it
    const auto one = sh.handle("help shares count");
    CHECK(has(one, "shares count by principal by use"));
    CHECK_FALSE(has(one, "shares count by use by principal"));
    CHECK_FALSE(has(sh.handle("help ls count"), "by B by A"));
}

TEST_CASE("scopes count by notes under <scope> since <tick> counts one subtree's later notes (M2.442)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by notes [under <scope>] since <tick> [nonempty]"));
    REQUIRE(has(sh.handle("scope trips"), "created"));  // tick 0
    REQUIRE(has(sh.handle("scope other"), "created"));
    REQUIRE(has(sh.handle("note trips alpha"), "noted"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("note trips beta"), "noted"));
    REQUIRE(has(sh.handle("note other gamma"), "noted"));
    CHECK(sh.handle("scopes count by notes under trips since 1") == "1 open knowledge scope: scope#2001 \"trips\" 1\n");
    CHECK(sh.handle("scopes count by notes under trips since x") ==
          "usage: scopes count [under <scope> | by notes [under <scope>] [since <tick>] | by retractions [under "
          "<scope>] [since <tick>]]\n");
}

TEST_CASE("scopes count by retractions under <scope> since <tick> takes both filters (M2.441)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by retractions [under <scope>] [since <tick>] [retracted]"));
    REQUIRE(has(sh.handle("scope trips"), "created"));  // tick 0
    REQUIRE(has(sh.handle("scope other"), "created"));
    const auto id = [](const std::string& r) {
        return r.substr(r.find("claim#") + 6, r.find('\n') - r.find("claim#") - 6);
    };
    const auto a = sh.handle("note trips alpha");
    const auto b = sh.handle("note trips beta");
    const auto c = sh.handle("note other gamma");
    REQUIRE(has(sh.handle("retract " + id(a)), "retracted"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("retract " + id(b)), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(c)), "retracted"));
    CHECK(sh.handle("scopes count by retractions under trips since 1") ==
          "1 open knowledge scope: scope#2001 \"trips\" 1 retracted (0 notes)\n");
    CHECK(has(sh.handle("scopes count by retractions under trips since x"), "usage: scopes count"));
}

TEST_CASE("scopes count by use under <scope> since <tick> takes both filters (M2.440)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by use [under <scope>] [since <tick>] [unread]"));
    REQUIRE(has(sh.handle("scope trips"), "created"));  // tick 0
    REQUIRE(has(sh.handle("scope other"), "created"));
    REQUIRE(has(sh.handle("scope spain under trips"), "created"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("notes trips"), "note"));
    REQUIRE(has(sh.handle("notes other"), "note"));
    CHECK(sh.handle("scopes count by use under trips since 1") ==
          "2 open knowledge scopes: 1 read since tick 1, 1 not\n");
    CHECK(has(sh.handle("scopes count by use under trips since x"), "usage: scopes count by use"));
}

TEST_CASE("scopes count by notes by use under <scope> since <tick> takes both filters (M2.439)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by notes by use [under <scope>] [since <tick>] [unread]"));
    REQUIRE(has(sh.handle("scope trips"), "created"));  // tick 0
    REQUIRE(has(sh.handle("scope other"), "created"));
    REQUIRE(has(sh.handle("note trips alpha"), "noted"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("note trips beta"), "noted"));
    REQUIRE(has(sh.handle("note other gamma"), "noted"));
    const auto r = sh.handle("scopes count by notes by use under trips since 1");
    CHECK(r.starts_with("1 open knowledge scope: "));
    CHECK(has(r, "\"trips\" 1 ("));
    CHECK_FALSE(has(r, "\"other\""));
    CHECK(has(sh.handle("scopes count by use by notes under trips since 1"), "\"trips\" 1 ("));
    CHECK(has(sh.handle("scopes count by notes by use under trips since x"), "usage: scopes count by notes by use"));
}

TEST_CASE("history count by verdict <command> splits one command's entries by verdict (M2.438)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history count by verdict <command> [since <tick>]"));
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(sh.handle("history count by verdict note") == "2 typed note commands in history: 1 allowed, 1 refused\n");
    CHECK(sh.handle("history count by verdict nothing") ==
          "no nothing commands in history; it holds close, note, scope\n");
    CHECK(has(sh.handle("history count by verdict note since 0"), "2 typed note commands"));
    CHECK(has(sh.handle("history count by verdict note since x"), "usage: history count by verdict"));
}

TEST_CASE("shares count by expiry by use <principal> limits the recall split to one principal (M2.437)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by expiry by use [<principal>] [since <tick>]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 1 8 until 50"), "shared"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 7 until 60"), "shared"));
    CHECK(sh.handle("shares count by expiry by use 7") ==
          "2 live grants to principal#7: 0 of 1 with an end recalled, 0 of 1 without recalled\n");
    CHECK(sh.handle("shares count by use by expiry 7 since 2") ==
          "1 live grant made since tick 2 to principal#7: 0 of 1 with an end recalled, 0 of 0 without recalled\n");
    CHECK(has(sh.handle("shares count by expiry by use x"), "usage: shares count"));
}

TEST_CASE("retractions count by scope by reason under <scope> counts one subtree per reason (M2.436)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions count by scope by reason [since <tick> | under <scope> [since <tick>]]"));
    REQUIRE(has(sh.handle("scope trips"), "created"));  // tick 0
    REQUIRE(has(sh.handle("scope other"), "created"));
    const auto id = [](const std::string& r) {
        return r.substr(r.find("claim#") + 6, r.find('\n') - r.find("claim#") - 6);
    };
    const auto a = sh.handle("note trips alpha");
    const auto b = sh.handle("note trips beta");
    const auto c = sh.handle("note other gamma");
    REQUIRE(has(sh.handle("retract " + id(a)), "retracted"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("retract " + id(b)), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(c)), "retracted"));
    const auto all = sh.handle("retractions count by scope by reason under trips");
    CHECK(all.starts_with("2 claims are retracted"));
    CHECK(has(all, "\"trips\" 2 by you"));
    CHECK_FALSE(has(all, "\"other\""));
    const auto later = sh.handle("retractions count by reason by scope under trips since 1");
    CHECK(has(later, "since tick 1"));
    CHECK(has(later, "\"trips\" 1 by you"));
    CHECK(has(sh.handle("retractions count by scope by reason under nowhere"), "no knowledge scope is named"));
}

TEST_CASE("shares count by use <principal> since <tick> counts one principal's grants from a tick on (M2.435)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by use <principal> [since <tick>] [unused]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    CHECK(sh.handle("shares count by use 7 since 2") ==
          "1 live grant made since tick 2 to principal#7: 0 recalled, 1 never\n");
    CHECK(has(sh.handle("shares count by use 7 since x"), "usage: shares count"));
}

TEST_CASE("retractions count by scope under <scope> since <tick> counts one subtree from a tick on (M2.434)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "retractions count by scope under <scope> [since <tick>] [retracted]"));
    REQUIRE(has(sh.handle("scope trips"), "created"));  // tick 0
    REQUIRE(has(sh.handle("scope other"), "created"));
    const auto id = [](const std::string& r) {
        return r.substr(r.find("claim#") + 6, r.find('\n') - r.find("claim#") - 6);
    };
    const auto a = sh.handle("note trips alpha");
    const auto b = sh.handle("note trips beta");
    const auto c = sh.handle("note other gamma");
    REQUIRE(has(sh.handle("retract " + id(a)), "retracted"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("retract " + id(b)), "retracted"));
    REQUIRE(has(sh.handle("retract " + id(c)), "retracted"));
    const auto r = sh.handle("retractions count by scope under trips since 1");
    CHECK(r.starts_with("1 claim is retracted"));
    CHECK(has(r, "since tick 1"));
    CHECK(has(r, "\"trips\" 1"));
    CHECK_FALSE(has(r, "\"other\""));
    CHECK(has(sh.handle("retractions count by scope under trips since x"), "usage: retractions count by scope"));
}

TEST_CASE("scopes count by use by notes is the same command in the other order (M2.433)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes count by use by notes [under <scope>] [since <tick>] [unread]"));
    REQUIRE(has(sh.handle("scope trips"), "created"));
    REQUIRE(has(sh.handle("note trips alpha"), "noted"));
    const auto other = sh.handle("scopes count by use by notes");
    CHECK(has(other, "\"trips\""));
    // Counting reads each scope, so compare two calls made after that first read.
    CHECK(sh.handle("scopes count by notes by use") == sh.handle("scopes count by use by notes"));
    CHECK(sh.handle("scopes count by use by notes since 0") == sh.handle("scopes count by notes by use since 0"));
    CHECK(sh.handle("scopes count by use by notes under trips") ==
          sh.handle("scopes count by notes by use under trips"));
}

TEST_CASE("shares count by use by expiry is the same command in the other order (M2.432)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by use by expiry [<principal>] [since <tick>]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 1 8 until 50"), "shared"));
    CHECK(sh.handle("shares count by use by expiry") == sh.handle("shares count by expiry by use"));
    CHECK(sh.handle("shares count by use by expiry since 1") == sh.handle("shares count by expiry by use since 1"));
    CHECK(has(sh.handle("shares count by use by expiry"), "2 live grants"));
}

TEST_CASE("shares count by expiry by use since <tick> counts only grants made from a tick on (M2.429)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 8 until 50"), "shared"));
    CHECK(sh.handle("shares count by expiry by use since 2") ==
          "1 live grant made since tick 2: 0 of 1 with an end recalled, 0 of 0 without recalled\n");
    CHECK(has(sh.handle("shares count by expiry by use since x"), "usage: shares count"));
}

TEST_CASE("shares count by expiry by use prints how many ending and lasting grants were recalled (M2.428)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by expiry by use [<principal>] [since <tick>]"));
    CHECK(sh.handle("shares count by expiry by use") ==
          "0 live grants: 0 of 0 with an end recalled, 0 of 0 without recalled\n");
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 1 8 until 50"), "shared"));
    REQUIRE(has(sh.handle("share 1 9"), "shared"));
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{8}, aios::core::ObjectId{88});
    CHECK(sh.handle("shares count by expiry by use") ==
          "3 live grants: 1 of 1 with an end recalled, 0 of 2 without recalled\n");
}

TEST_CASE("shares count by expiry by principal prints each principal's ending and lasting grants (M2.392)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by expiry by principal [since <tick>] [ending]"));
    CHECK(sh.handle("shares count by expiry by principal") == "0 live grants\n");
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 7 until 50"), "shared"));
    REQUIRE(has(sh.handle("share 2 8 until 60"), "shared"));
    CHECK(sh.handle("shares count by expiry by principal") ==
          "3 live grants: principal#7 1 with an end, 1 without; principal#8 1 with an end, 0 without\n");
}

TEST_CASE("shares count by expiry <principal> since <tick> splits one principal's grants from a tick on (M2.385)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 7 until 50"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    const auto all = sh.handle("shares count by expiry 7");
    CHECK(all == "2 live grants to principal#7: 1 with an end, 1 without\n");
    CHECK(sh.handle("shares count by expiry 7 since 2") ==
          "1 live grant made since tick 2 to principal#7: 1 with an end, 0 without\n");
    CHECK(has(sh.handle("shares count by expiry 7 since x"), "usage: shares count"));
}

TEST_CASE("shares count by expiry <principal> splits one principal's live grants (M2.377)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by expiry <principal> [since <tick>]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 7 until 50"), "shared"));
    REQUIRE(has(sh.handle("share 2 8 until 60"), "shared"));
    CHECK(sh.handle("shares count by expiry 7") == "2 live grants to principal#7: 1 with an end, 1 without\n");
    CHECK(sh.handle("shares count by expiry 9") == "0 live grants to principal#9: 0 with an end, 0 without\n");
    CHECK(has(sh.handle("shares count by expiry x"), "usage: shares count"));
}

TEST_CASE("shares count by expiry since <tick> splits only the grants made from a tick on (M2.365)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 7 until 50"), "shared"));
    CHECK(sh.handle("shares count by expiry since 2") == "1 live grant made since tick 2: 1 with an end, 0 without\n");
    CHECK(sh.handle("shares count by expiry since 0") == "2 live grants: 1 with an end, 1 without\n");
    CHECK(has(sh.handle("shares count by expiry since x"), "usage: shares count"));
}

TEST_CASE("shares count by expiry prints how many live grants end and how many never do (M2.359)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by expiry [since <tick>]"));
    CHECK(sh.handle("shares count by expiry") == "0 live grants: 0 with an end, 0 without\n");
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 7 until 50"), "shared"));
    REQUIRE(has(sh.handle("share 2 8 until 60"), "shared"));
    CHECK(sh.handle("shares count by expiry") == "3 live grants: 2 with an end, 1 without\n");
}

TEST_CASE("shares count by principal since <tick> counts only the grants made from a tick on (M2.354)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));     // granted at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    CHECK(sh.handle("shares count by principal since 2") ==
          "2 live grants made since tick 2: 1 to principal#7, 1 to principal#8\n");
    CHECK(sh.handle("shares count by principal since 0") == "3 live grants: 2 to principal#7, 1 to principal#8\n");
    CHECK(has(sh.handle("shares count by principal since x"), "usage: shares count"));
}

TEST_CASE("shares count by use by principal is the same command in the other order (M2.426)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by use by principal [since <tick>] [unused]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 1 8"), "shared"));
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77});
    CHECK(sh.handle("shares count by use by principal") == sh.handle("shares count by principal by use"));
    CHECK(sh.handle("shares count by use by principal since 1") ==
          sh.handle("shares count by principal by use since 1"));
    CHECK(has(sh.handle("shares count by use by principal"), "1 of 1 to principal#7"));
}

TEST_CASE("shares count by principal by use since <tick> counts only grants made from a tick on (M2.386)") {
    Shell sh;
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{8}, aios::core::ObjectId{88});
    CHECK(sh.handle("shares count by principal by use since 2") ==
          "2 live grants made since tick 2, 1 recalled: 0 of 1 to principal#7, 1 of 1 to principal#8\n");
    CHECK(has(sh.handle("shares count by principal by use since x"), "usage: shares count"));
}

TEST_CASE("shares count by use <principal> splits one principal's live grants by recall (M2.421)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by use <principal> [since <tick>] [unused]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{8}, aios::core::ObjectId{88});
    CHECK(sh.handle("shares count by use 7") == "2 live grants to principal#7: 0 recalled, 2 never\n");
    CHECK(sh.handle("shares count by use 8") == "1 live grant to principal#8: 1 recalled, 0 never\n");
    CHECK(has(sh.handle("shares count by use x"), "usage: shares count"));
}

TEST_CASE("shares count by use since <tick> counts only grants made from a tick on (M2.419)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by use [since <tick>] [unused]"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{8}, aios::core::ObjectId{88});
    CHECK(sh.handle("shares count by use since 2") == "1 live grant made since tick 2: 1 recalled, 0 never\n");
    CHECK(has(sh.handle("shares count by use since x"), "usage: shares count"));
}

TEST_CASE("shares count by use prints how many live grants were recalled and how many never (M2.418)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by use "));
    CHECK(sh.handle("shares count by use") == "0 live grants: 0 recalled, 0 never\n");
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 1 8"), "shared"));
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77});
    CHECK(sh.handle("shares count by use") == "2 live grants: 1 recalled, 1 never\n");
}

TEST_CASE("shares count by principal by use prints how many grants each principal recalled (M2.382)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by principal by use [since <tick>] [unused]"));
    CHECK(sh.handle("shares count by principal by use") == "0 live grants, 0 recalled\n");
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77});
    CHECK(sh.handle("shares count by principal by use") ==
          "3 live grants, 2 recalled: 2 of 2 to principal#7, 0 of 1 to principal#8\n");
}

TEST_CASE("shares count by principal prints the total and each principal's count in one line (M2.346)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count by principal [since <tick>]"));
    CHECK(sh.handle("shares count by principal") == "0 live grants\n");
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    CHECK(sh.handle("shares count by principal") == "3 live grants: 2 to principal#7, 1 to principal#8\n");
    CHECK(has(sh.handle("shares count by kind"), "usage: shares count"));
}

TEST_CASE("shares count <principal> counts the live grants made to one principal (M2.325)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count <principal>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    CHECK(sh.handle("shares count 7") == "2 live grants to principal#7\n");
    CHECK(sh.handle("shares count 8") == "1 live grant to principal#8\n");
    CHECK(sh.handle("shares count 9") == "0 live grants to principal#9\n");
    CHECK(has(sh.handle("shares count x"),
              "usage: shares count [<principal>] [since <tick>] | shares count by principal [since <tick>]"));
}

TEST_CASE("shares count prints only how many live grants you made, and to how many principals (M2.322)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares count"));
    CHECK(sh.handle("shares count") == "0 live grants to 0 principals\n");
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("share 1 7 until 3"), "shared"));
    CHECK(sh.handle("shares count") == "1 live grant to 1 principal\n");
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    CHECK(sh.handle("shares count") == "3 live grants to 2 principals\n");
    REQUIRE(has(sh.handle("do read 3"), "completed"));  // tick 3: the first grant has ended
    CHECK(sh.handle("shares count") == "2 live grants to 2 principals\n");
}

TEST_CASE("shares by principal counts the live grants per principal, with the soonest end (M2.255)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares by principal"));
    CHECK(has(sh.handle("shares by principal"), "nothing shared"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));
    REQUIRE(has(sh.handle("do read 3"), "completed"));
    REQUIRE(has(sh.handle("share 1 7 until 50"), "shared"));
    REQUIRE(has(sh.handle("share 2 7 until 30"), "shared"));
    REQUIRE(has(sh.handle("share 3 8"), "shared"));
    const auto out = sh.handle("shares by principal");
    CHECK(has(out, "  principal#7: 2 grants, the first ends at tick 30\n"));
    CHECK(has(out, "  principal#8: 1 grant, none ends\n"));
}

TEST_CASE("scopes by age lists open scopes oldest first, with their creation tick (M2.256)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes by age"));
    CHECK(has(sh.handle("scopes by age"), "no knowledge scopes"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("scope work"), "created"));   // scope#2001 at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("scope home"), "created"));   // scope#2002 at tick 2
    const auto out = sh.handle("scopes by age");
    CHECK(has(out, "  scope#2001 \"work\", created at tick 1\n"));
    CHECK(has(out, "  scope#2002 \"home\", created at tick 2\n"));
    CHECK(out.find("\"work\"") < out.find("\"home\""));
    CHECK(has(sh.handle("scopes by name"), "usage: scopes"));
}

TEST_CASE("history by command since <tick> counts only the typed commands from a tick on (M2.258)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history by command since <tick>"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));  // tick 0
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("note chores dust"), "noted"));
    const auto out = sh.handle("history by command since 1");
    CHECK(has(out, "  note: 1 command, none refused\n"));
    CHECK_FALSE(has(out, "scope:"));
    CHECK(has(sh.handle("history by command since 9"), "no typed commands reached the Governor since tick 9"));
    CHECK(has(sh.handle("history by command since x"), "usage: history by command [since <tick>]"));
}

TEST_CASE("history by command <command> since <tick> counts one command's entries from a tick on (M2.280)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history by command <command> [since <tick>]"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));  // tick 0
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));                    // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));                        // tick 1
    REQUIRE(has(sh.handle("note chores dust"), "noted"));                     // tick 1
    CHECK(sh.handle("history by command note since 1") == "  note: 1 command, none refused\n");
    CHECK(sh.handle("history by command scope since 1") == "no scope commands reached the Governor\n");
    CHECK(has(sh.handle("history by command note since x"),
              "usage: history by command [<command> | refused] [since <tick>]"));
}

TEST_CASE("count commands reject a repeated since with their usage (M2.416)") {
    Shell sh;
    for (const char* line :
         {"records count since 1 since 2", "records count by use since 1 since 2",
          "records count by kind since 1 since 2", "kinds count since 1 since 2",
          "kinds count by records since 1 since 2", "shares count since 1 since 2",
          "shares count by principal since 1 since 2", "scopes count by notes since 1 since 2",
          "retractions count by scope since 1 since 2", "retractions count by reason since 1 since 2",
          "history count since 1 since 2", "history count by command since 1 since 2", "audit count since 1 since 2",
          "audit count by verdict since 1 since 2", "audit count by contract since 1 since 2"}) {
        CAPTURE(line);
        CHECK(sh.handle(line).starts_with("usage: "));
    }
}

TEST_CASE("help <command> count lists one command's count forms only (M2.415)") {
    Shell sh;
    const auto out = sh.handle("help records count");
    CHECK(has(out, "  records count by kind by use"));
    CHECK_FALSE(has(out, "  audit count"));
    for (std::size_t at = 0; at < out.size(); at = out.find('\n', at) + 1) {
        CHECK((out.compare(at, 16, "  records count ") == 0 || out.compare(at, 3, "  (") == 0));  // note (M2.443)
    }
    CHECK(sh.handle("help ls count") == "no count command for ls; type help count\n");
}

TEST_CASE("help names help count so the count commands can be found (M2.414)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "  help [<command>] count  every count command (or one command's), in one place\n"));
    CHECK_FALSE(has(sh.handle("help count"), "  help count"));
}

TEST_CASE("help count lists every count command in one place (M2.413)") {
    Shell sh;
    const auto out = sh.handle("help count");
    CHECK(has(out, "  records count by kind by use"));
    CHECK(has(out, "  audit count by contract by verdict"));
    CHECK(has(out, "  scopes count by notes by use"));
    CHECK_FALSE(has(out, "  records by kind"));
    CHECK_FALSE(has(out, "  help "));
    for (std::size_t at = 0; at < out.size(); at = out.find('\n', at) + 1) {
        const auto line = out.substr(at, out.find('\n', at) - at);
        CHECK((line.find(" count") == line.find(' ', 2) || line.starts_with("  (")));  // note (M2.443)
    }
}

TEST_CASE("history count by verdict since <tick> counts only commands typed from a tick on (M2.420)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history count by verdict [since <tick>]"));
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));      // tick 1
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(sh.handle("history count by verdict since 1") ==
          "1 typed command in history since tick 1: 0 allowed, 1 refused\n");
    CHECK(has(sh.handle("history count by verdict since x"), "usage: history count by verdict"));
}

TEST_CASE("history count by verdict prints how many typed commands were allowed and refused (M2.417)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history count by verdict "));
    CHECK(sh.handle("history count by verdict") == "0 typed commands in history: 0 allowed, 0 refused\n");
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    const auto by_command = sh.handle("history count by command by verdict");
    const auto out = sh.handle("history count by verdict");
    CHECK(out.substr(0, out.find(':')) == by_command.substr(0, by_command.find(',')));
    CHECK(has(out, "1 refused\n"));
}

TEST_CASE("history count by verdict by command is the same command in the other order (M2.412)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history count by verdict by command [refused] [since <tick>]"));
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(sh.handle("history count by verdict by command") == sh.handle("history count by command by verdict"));
    CHECK(has(sh.handle("history count by verdict by command since 0"), "note 1 of 1 refused"));
}

TEST_CASE("history count by command by verdict since <tick> counts only commands from a tick on (M2.399)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));      // tick 1
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(sh.handle("history count by command by verdict since 1") ==
          "1 typed command in history since tick 1, 1 refused: note 1 of 1 refused\n");
    CHECK(has(sh.handle("history count by command by verdict since x"), "usage: history count by command by verdict"));
}

TEST_CASE("history count by command by verdict prints each command's refused count beside its total (M2.397)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history count by command by verdict [refused] [since <tick>]"));
    CHECK(sh.handle("history count by command by verdict") == "0 typed commands in history, 0 refused\n");
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(has(sh.handle("history count by command by verdict"), "note 1 of 2 refused"));
}

TEST_CASE("history count by command since <tick> refused takes refused after the tick as well (M2.383)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));      // tick 1
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(sh.handle("history count by command since 1 refused") ==
          sh.handle("history count by command refused since 1"));
    CHECK(sh.handle("history count by command since 1 refused") == "1 typed command refused since tick 1: note 1\n");
    CHECK(has(sh.handle("history count by command since x refused"), "usage: history count by command refused"));
}

TEST_CASE("history count by command refused since <tick> counts only the refusals from a tick on (M2.372)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));      // tick 1
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(sh.handle("history count by command refused since 1") == "1 typed command refused since tick 1: note 1\n");
    CHECK(has(sh.handle("history count by command refused since x"), "usage: history count by command refused"));
}

TEST_CASE("history count by command refused prints each command's refused count in one line (M2.356)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history count by command refused [since <tick>]"));
    CHECK(sh.handle("history count by command refused") == "0 typed commands refused\n");
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(sh.handle("history count by command refused") == "2 typed commands refused: note 2\n");
}

TEST_CASE("history count by command since <tick> counts only the commands typed from a tick on (M2.355)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));   // tick 1
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));
    CHECK(sh.handle("history count by command since 1") ==
          "2 typed commands in history since tick 1: note 1, scope 1\n");
    CHECK(sh.handle("history count by command since 0") == "3 typed commands in history: note 1, scope 2\n");
    CHECK(has(sh.handle("history count by command since x"), "usage: history count by command [since <tick>]"));
}

TEST_CASE("history count by command prints the total and each command's count in one line (M2.351)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history count by command [since <tick>]"));
    CHECK(sh.handle("history count by command") == "0 typed commands in history\n");
    REQUIRE(has(sh.handle("scope chores"), "created"));
    REQUIRE(has(sh.handle("scope plans"), "created"));
    REQUIRE(has(sh.handle("note plans alpha"), "noted"));
    CHECK(sh.handle("history count by command") == "3 typed commands in history: note 1, scope 2\n");
}

TEST_CASE("history count since <tick> counts only the typed commands from a tick on (M2.337)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history count [refused] [since <tick>]"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));                        // tick 1
    REQUIRE(has(sh.handle("scope plans"), "created knowledge scope#2002"));   // tick 1
    CHECK(sh.handle("history count since 1") == "1 typed command in history since tick 1\n");
    CHECK(sh.handle("history count refused since 1") == "0 typed commands refused since tick 1\n");
    CHECK(sh.handle("history count since 0") == "2 typed commands in history\n");
    CHECK(has(sh.handle("history count since x"),
              "usage: history count [refused [<command>]] [since <tick>] | history count by command [since <tick>]"));
}

TEST_CASE("history count [refused] prints only how many typed commands (or refused ones) there were (M2.326)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history count [refused]"));
    CHECK(sh.handle("history count") == "0 typed commands in history\n");
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    const auto all = sh.handle("history count");
    CHECK(sh.handle("history count refused") == "1 typed command refused\n");
    CHECK_FALSE(has(all, "0 typed"));
}

TEST_CASE("history by command refused since <tick> counts refusals per command from a tick on (M2.296)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history by command refused [since <tick>]"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));   // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));      // tick 1
    CHECK(has(sh.handle("note chores sweep"), "refused"));  // tick 1
    CHECK(sh.handle("history by command refused since 1") == "  note: 1 command, 1 refused\n");
    CHECK(sh.handle("history by command refused since 9") == "no typed command was refused since tick 9\n");
}

TEST_CASE("history by command refused lists only the command names with refusals, most first (M2.295)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history by command refused ["));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    CHECK(sh.handle("history by command refused") == "no typed command was refused\n");
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(sh.handle("history by command refused") == "  note: 2 commands, 2 refused\n");
}

TEST_CASE("history by command <command> counts one command's entries and refusals only (M2.279)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history by command <command> ["));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(sh.handle("history by command note") == "  note: 2 commands, 1 refused\n");
    CHECK(sh.handle("history by command share") == "no share commands in history; it holds close, note, scope\n");
}

TEST_CASE("history by command counts the typed commands per command name, refused ones apart (M2.257)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history by command"));
    CHECK(has(sh.handle("history by command"), "no typed commands reached the Governor"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    const auto out = sh.handle("history by command");
    CHECK(has(out, "  note: 2 commands, 1 refused\n"));
    CHECK(has(out, "  scope: 1 command, none refused\n"));
}

TEST_CASE("audit refused by contract since <tick> counts only the denials from a tick on (M2.260)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit refused by reason|contract since <tick>"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));      // tick 1
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(has(sh.handle("audit refused by contract since 1"), "  knowledge.assert: 1 decision\n"));
    CHECK(has(sh.handle("audit refused by reason since 0"), "  MissingCapability: 2 decisions\n"));
    CHECK(has(sh.handle("audit refused by contract since 9"), "no decision recorded since tick 9 was Denied"));
    CHECK(has(sh.handle("audit refused by contract since x"),
              "usage: audit refused [since <tick>] [<contract>] | by reason | by contract"));
}

TEST_CASE("scopes by age under <scope> limits the age listing to one subtree (M2.261)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes by age under <scope>"));
    REQUIRE(has(sh.handle("scope home"), "created"));                // scope#2001 at tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));               // tick 1
    REQUIRE(has(sh.handle("scope work"), "created"));                // scope#2002 at tick 1
    REQUIRE(has(sh.handle("scope kitchen under home"), "created"));  // scope#2003 at tick 1
    const auto out = sh.handle("scopes by age under home");
    CHECK(has(out, "  scope#2001 \"home\", created at tick 0\n"));
    CHECK(has(out, "  scope#2003 \"kitchen\", created at tick 1\n"));
    CHECK_FALSE(has(out, "\"work\""));
    CHECK(has(sh.handle("scopes by age under nowhere"), "no knowledge scope is named"));
}

TEST_CASE("shares by principal by use orders grantees by their least recent recall (M2.291)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares by principal by use"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));
    REQUIRE(has(sh.handle("share 1 8"), "shared"));
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77});
    const auto out = sh.handle("shares by principal by use");
    CHECK(has(out, "  principal#8: 1 grant, none ends, never recalled\n"));
    CHECK(has(out, "  principal#7: 1 grant, none ends, last recalled at tick 2\n"));
    CHECK(out.find("principal#8") < out.find("principal#7"));
}

TEST_CASE(
    "shares by principal by use since <tick> counts only grants from a tick on, least recently recalled first "
    "(M2.306)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares by principal by use since <tick>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 6"), "shared"));     // before the tick asked for
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 7"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    aios::shell::ShellTestAccess::recall_as(sh, aios::core::PrincipalId{7}, aios::core::ObjectId{77});
    const auto out = sh.handle("shares by principal by use since 2");
    CHECK(has(out, "  principal#8: 1 grant, none ends, never recalled\n"));
    CHECK(has(out, "  principal#7: 1 grant, none ends, last recalled at tick 2\n"));
    CHECK(out.find("principal#8") < out.find("principal#7"));
    CHECK_FALSE(has(out, "principal#6"));
    CHECK(has(sh.handle("shares by principal by use since x"), "usage: shares by principal [by use] [since <tick>]"));
    CHECK(has(sh.handle("shares by principal by age"), "usage: shares by principal [by use] [since <tick>]"));
}

TEST_CASE("shares by principal since <tick> counts only the grants made from a tick on (M2.262)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "shares by principal since <tick>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("share 1 7"), "shared"));     // granted at tick 1
    REQUIRE(has(sh.handle("do read 2"), "completed"));  // tick 2
    REQUIRE(has(sh.handle("share 2 7 until 30"), "shared"));
    REQUIRE(has(sh.handle("share 2 8"), "shared"));
    const auto out = sh.handle("shares by principal since 2");
    CHECK(has(out, "  principal#7: 1 grant, the first ends at tick 30\n"));
    CHECK(has(out, "  principal#8: 1 grant, none ends\n"));
    CHECK(has(sh.handle("shares by principal since 9"), "nothing shared since tick 9"));
    CHECK(has(sh.handle("shares by principal since x"), "usage: shares by principal [by use] [since <tick>]"));
}

TEST_CASE("scopes by age since <tick> lists only scopes created from a tick on, oldest first (M2.264)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "scopes by age since <tick>"));
    REQUIRE(has(sh.handle("scope home"), "created"));   // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    REQUIRE(has(sh.handle("scope work"), "created"));   // tick 1
    const auto out = sh.handle("scopes by age since 1");
    CHECK(has(out, "  scope#2002 \"work\", created at tick 1\n"));
    CHECK_FALSE(has(out, "\"home\""));
    CHECK(has(sh.handle("scopes by age since 9"), "no knowledge scopes created since tick 9"));
    CHECK(has(sh.handle("scopes by age since x"), "usage: scopes by age [since <tick> | under <scope>]"));
}

TEST_CASE("audit by verdict <contract> since <tick> counts one contract's decisions from a tick on (M2.281)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit by verdict <contract> [since <tick>]"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));  // tick 0
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));                    // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));                        // tick 1
    REQUIRE(has(sh.handle("note chores dust"), "noted"));                     // tick 1
    CHECK(sh.handle("audit by verdict knowledge.assert since 1") == "  Allowed: 1\n");
    CHECK(sh.handle("audit by verdict knowledge.create_scope since 1") ==
          "no decisions recorded for knowledge.create_scope\n");
    CHECK(has(sh.handle("audit by verdict knowledge.assert since x"),
              "usage: audit by verdict [<contract> | denied] [since <tick>]"));
}

TEST_CASE("audit count by contract refused since <tick> counts only the Denied decisions from a tick on (M2.371)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));      // tick 1
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(sh.handle("audit count by contract refused since 1") ==
          "1 Denied decision recorded since tick 1 in the audit log: knowledge.assert 1\n");
    CHECK(has(sh.handle("audit count by contract refused since x"), "usage: audit count"));
}

TEST_CASE("audit count by contract refused prints each contract's Denied count in one line (M2.366)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit count by contract refused [since <tick>]"));
    CHECK(sh.handle("audit count by contract refused") == "0 Denied decisions in the audit log\n");
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(sh.handle("audit count by contract refused") == "2 Denied decisions in the audit log: knowledge.assert 2\n");
}

TEST_CASE("audit count by contract since <tick> counts only the decisions from a tick on (M2.362)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));   // tick 1
    CHECK(sh.handle("audit count by contract since 1") ==
          "3 decisions recorded since tick 1 in the audit log: memory.record 1, object.read 2\n");
    CHECK(sh.handle("audit count by contract since 0") == sh.handle("audit count by contract"));
    CHECK(has(sh.handle("audit count by contract since x"), "usage: audit count"));
}

TEST_CASE("audit count by contract prints the total and each contract's count in one line (M2.361)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit count by contract [since <tick>]"));
    CHECK(sh.handle("audit count by contract") == "0 decisions in the audit log\n");
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    const auto line = sh.handle("audit count by contract");
    CHECK(line.find('\n') == line.size() - 1);
    CHECK(has(line, "memory.record 1"));
    CHECK(has(line, "object.read "));
}

TEST_CASE("audit count by verdict <contract> since <tick> counts one contract's decisions from a tick on (M2.379)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));  // tick 0
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(sh.handle("audit count by verdict knowledge.assert since 1") ==
          "1 decision for knowledge.assert recorded since tick 1 in the audit log: 1 Denied\n");
    CHECK(has(sh.handle("audit count by verdict knowledge.assert since x"), "usage: audit count"));
}

TEST_CASE("audit count by verdict by contract since <tick> counts only decisions from a tick on (M2.394)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));  // tick 0
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    const auto out = sh.handle("audit count by verdict by contract since 1");
    CHECK(has(out, "recorded since tick 1 in the audit log"));
    CHECK(has(out, "knowledge.assert 1 of 1 Denied"));
    CHECK(has(sh.handle("audit count by verdict by contract since x"), "usage: audit count"));
}

TEST_CASE("audit count by verdict by contract and by contract by verdict agree on every contract (M2.410)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));
    const auto denied = sh.handle("audit count by verdict by contract");
    const auto verdicts = sh.handle("audit count by contract by verdict");
    CHECK(denied.substr(0, denied.find(':')) == verdicts.substr(0, verdicts.find(':')));
    CHECK(has(denied, "knowledge.assert 1 of 2 Denied"));
    CHECK(has(verdicts, "knowledge.assert (1 Allowed, 1 Denied)"));
}

TEST_CASE("audit count by contract by verdict since <tick> counts only decisions from a tick on (M2.404)") {
    Shell sh;
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));  // tick 0
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    const auto out = sh.handle("audit count by contract by verdict since 1");
    CHECK(has(out, "recorded since tick 1 in the audit log"));
    CHECK(has(out, "knowledge.assert (1 Denied)"));
    CHECK(has(sh.handle("audit count by contract by verdict since x"), "usage: audit count"));
}

TEST_CASE("audit count by contract by verdict prints each contract's verdict counts in one line (M2.403)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit count by contract by verdict [<prefix>] [since <tick>] [denied]"));
    CHECK(sh.handle("audit count by contract by verdict") == "0 decisions in the audit log\n");
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(has(sh.handle("audit count by contract by verdict"), "knowledge.assert (1 Allowed, 1 Denied)"));
}

TEST_CASE("audit count by verdict by contract prints each contract's Denied count beside its total (M2.393)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit count by verdict by contract [<prefix>] [since <tick>] [denied]"));
    CHECK(sh.handle("audit count by verdict by contract") == "0 decisions in the audit log\n");
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(has(sh.handle("audit count by verdict by contract"), "knowledge.assert 1 of 2 Denied"));
}

TEST_CASE("audit count by verdict <contract> prints one contract's verdict counts in one line (M2.378)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit count by verdict <contract> [since <tick>]"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(sh.handle("audit count by verdict knowledge.assert") ==
          "2 decisions for knowledge.assert in the audit log: 1 Allowed, 1 Denied\n");
    CHECK(has(sh.handle("audit count by verdict no.such"), "no contract named no.such"));
}

TEST_CASE("audit count by verdict since <tick> counts only the decisions from a tick on (M2.344)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit count by verdict [since <tick>]"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));  // tick 0
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    const auto line = sh.handle("audit count by verdict since 1");
    CHECK(line == "4 decisions recorded since tick 1 in the audit log: 3 Allowed, 1 Denied\n");
    CHECK(has(line, "1 Denied"));
    CHECK(sh.handle("audit count by verdict since 0") == sh.handle("audit count by verdict"));
    CHECK(has(sh.handle("audit count by verdict since x"), "usage: audit count"));
}

TEST_CASE("audit count by verdict prints the total and each verdict's count in one line (M2.343)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit count by verdict"));
    CHECK(sh.handle("audit count by verdict") == "0 decisions in the audit log\n");
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    const auto line = sh.handle("audit count by verdict");
    CHECK(line.find('\n') == line.size() - 1);
    CHECK(has(line, "1 Denied"));
    CHECK(has(line, " decisions in the audit log: "));
    CHECK(has(sh.handle("audit count by"), "usage: audit count"));
}

TEST_CASE("audit count refused [<contract>] counts only the Denied decisions (M2.330)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit count [refused]"));
    CHECK(sh.handle("audit count refused") == "0 Denied decisions in the audit log\n");
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(sh.handle("audit count refused knowledge.assert") ==
          "2 Denied decisions for knowledge.assert in the audit log\n");
    CHECK(sh.handle("audit count knowledge.assert refused") ==
          "2 Denied decisions for knowledge.assert in the audit log\n");
    CHECK(sh.handle("audit count refused memory.forget") == "0 Denied decisions for memory.forget in the audit log\n");
    CHECK(has(sh.handle("audit count refused refused"), "usage: audit count [refused]"));
}

TEST_CASE("audit count since <tick> counts only the decisions recorded from a tick on (M2.329)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "[<contract>] [since <tick>]  only how many decisions"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));                        // tick 1
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));
    CHECK(sh.handle("audit count since 9") == "0 decisions recorded since tick 9 in the audit log\n");
    const auto recent = sh.handle("audit count knowledge.assert since 1");
    CHECK(has(recent, " for knowledge.assert recorded since tick 1 in the audit log\n"));
    CHECK_FALSE(has(recent, "0 decisions"));
    CHECK(sh.handle("audit count since 1 knowledge.assert") == recent);  // either order
    CHECK(has(
        sh.handle("audit count since x"),
        "usage: audit count [refused] [<contract>] [since <tick>] | audit count by verdict|contract [since <tick>]"));
    CHECK(has(
        sh.handle("audit count oops"),
        "usage: audit count [refused] [<contract>] [since <tick>] | audit count by verdict|contract [since <tick>]"));
}

TEST_CASE("audit count [<contract>] prints only how many decisions the audit log holds (M2.328)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit count [refused] [<contract>]"));
    CHECK(sh.handle("audit count") == "0 decisions in the audit log\n");
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));
    REQUIRE(has(sh.handle("note chores dust"), "noted"));
    const auto asserts = sh.handle("audit count knowledge.assert");
    CHECK(has(asserts, " for knowledge.assert in the audit log\n"));
    CHECK_FALSE(has(asserts, "0 decisions"));
    CHECK_FALSE(has(sh.handle("audit count"), "0 decisions"));
    CHECK(sh.handle("audit count memory.forget") == "0 decisions for memory.forget in the audit log\n");
    CHECK(sh.handle("audit count no.such") == "no contract named no.such\n");
}

TEST_CASE("audit <contract> since <tick> lists one contract's decisions from a tick on (M2.316)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit <contract|prefix.> since <tick>"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));  // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));                        // tick 1
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));                    // tick 1
    const auto all = sh.handle("audit knowledge.assert");
    const auto recent = sh.handle("audit knowledge.assert since 1");
    CHECK(has(recent, "knowledge.assert"));
    CHECK(std::ranges::count(recent, '\n') < std::ranges::count(all, '\n'));
    CHECK(sh.handle("audit knowledge.assert since 9") == "no knowledge.assert decisions recorded since tick 9\n");
    CHECK(sh.handle("audit memory. since 9") == "no decisions recorded for contracts under memory. since tick 9\n");
    CHECK(has(sh.handle("audit memory. since 1"), "memory.record"));
    CHECK(has(sh.handle("audit knowledge.assert since x"), "usage: audit [<contract> | <prefix>.] [since <tick>]"));
    CHECK(has(sh.handle("audit knowledge.assert extra"), "usage: audit [<contract> | <prefix>.] [since <tick>]"));
}

TEST_CASE("audit by verdict denied since <tick> lists the contracts with denials from a tick on (M2.301)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit by verdict denied [since <tick>]"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));   // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));      // tick 1
    CHECK(has(sh.handle("note chores sweep"), "refused"));  // tick 1
    CHECK(sh.handle("audit by verdict denied since 1") == "  knowledge.assert: 1 of 1 Denied\n");
    CHECK(sh.handle("audit by verdict denied since 9") == "no decision was Denied since tick 9\n");
}

TEST_CASE("audit by verdict denied lists only the contracts with Denied decisions, most first (M2.297)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit by verdict denied ["));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    CHECK(sh.handle("audit by verdict denied") == "no decision was Denied\n");
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(sh.handle("audit by verdict denied") == "  knowledge.assert: 1 of 3 Denied\n");
}

TEST_CASE("audit by verdict <contract> counts one contract's decisions per verdict (M2.276)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit by verdict <contract> ["));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(sh.handle("audit by verdict knowledge.assert") == "  Allowed: 2\n  Denied: 1\n");
    CHECK(sh.handle("audit by verdict knowledge.create_scope") == "  Allowed: 1\n");
    CHECK(sh.handle("audit by verdict memory.forget") == "no decisions recorded for memory.forget\n");
}

TEST_CASE("audit by verdict counts every decision per verdict, optionally from a tick on (M2.273)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit by verdict [since <tick>]"));
    CHECK(sh.handle("audit by verdict") == "no decisions recorded\n");
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));  // tick 0
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    const auto all = sh.handle("audit by verdict");
    // The close Plan has two Steps (retract the name, then close), each prechecked and approved.
    CHECK(all == "  Allowed: 2\n  Denied: 1\n  Approved: 2\n  Prechecked: 2\n");
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // tick 1
    const auto later = sh.handle("audit by verdict since 1");
    CHECK(has(later, "  Allowed: "));
    CHECK_FALSE(has(later, "Denied"));
    CHECK(has(sh.handle("audit by verdict since x"), "usage: audit by verdict [since <tick>]"));
}

TEST_CASE("audit by contract since <tick> counts only decisions from a tick on (M2.269)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit by contract [since <tick>]"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));  // tick 0
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));                    // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));                        // tick 1
    REQUIRE(has(sh.handle("note chores dust"), "noted"));                     // tick 1
    CHECK(has(sh.handle("audit by contract since 0"), "  knowledge.create_scope: 1 Allowed\n"));
    const auto out = sh.handle("audit by contract since 1");
    CHECK(has(out, "  knowledge.assert: 1 Allowed\n"));
    CHECK_FALSE(has(out, "knowledge.create_scope"));
    CHECK(sh.handle("audit by contract since 9") == "no decisions recorded\n");
    CHECK(has(sh.handle("audit by contract since x"), "usage: audit by contract [since <tick>]"));
}

TEST_CASE("audit by contract counts every decision per contract, by verdict (M2.266)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit by contract"));
    CHECK(has(sh.handle("audit by contract"), "no decisions recorded"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("note chores sweep"), "noted"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    const auto out = sh.handle("audit by contract");
    CHECK(has(out, "  knowledge.assert: 2 Allowed, 1 Denied\n"));
    CHECK(has(out, "  knowledge.create_scope: 1 Allowed\n"));
    CHECK(has(out, "  knowledge.close_scope: 1 Approved, 1 Prechecked\n"));
}

TEST_CASE("history refused <n> shows only the last n refused entries (M2.247)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "history refused <n>"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(has(sh.handle("note chores dust"), "refused"));
    CHECK(has(sh.handle("note chores mop"), "refused"));
    const auto out = sh.handle("history refused 2");
    CHECK(has(out, "(1 earlier refused command not shown; history refused lists it)"));
    const auto denials = [](const std::string& text) {
        std::size_t n = 0;
        for (auto at = text.find(" Denied "); at != std::string::npos; at = text.find(" Denied ", at + 1)) {
            ++n;
        }
        return n;
    };
    CHECK(denials(out) == 2);
    CHECK_FALSE(has(out, "close"));  // allowed, so never listed as refused
    const auto all = sh.handle("history refused 5");
    CHECK_FALSE(has(all, "not shown"));
    CHECK(denials(all) == 3);
}

TEST_CASE("audit refused <contract> since <tick> combines the contract and tick filters (M2.243)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "audit refused [since <tick>] [<contract>]"));
    REQUIRE(has(sh.handle("scope chores"), "created knowledge scope#2001"));
    REQUIRE(has(sh.handle("close chores"), "approve"));
    REQUIRE(has(sh.handle("approve"), "closed"));
    CHECK(has(sh.handle("note chores sweep"), "refused"));
    CHECK(has(sh.handle("audit refused knowledge.assert since 0"), " Denied (MissingCapability) knowledge.assert"));
    CHECK(has(sh.handle("audit refused knowledge.assert since 100000"),
              "no knowledge.assert decision recorded since tick 100000 was Denied"));
    CHECK(has(sh.handle("audit refused no.such since 0"), "no contract named no.such"));
    CHECK(has(sh.handle("audit refused knowledge.assert since x"),
              "usage: audit refused [since <tick>] [<contract>] | by reason | by contract"));
}

TEST_CASE("find <word> in memory as <kind> searches one kind of memory record (M2.237)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "find <word> in memory as <kind>"));
    REQUIRE(has(sh.handle("do read 1"), "completed"));  // an intent record "read 1"
    REQUIRE(has(sh.handle("remember read the lease"), "remembered"));
    const auto notes = sh.handle("find read in memory as note");
    CHECK(has(notes, "read the lease"));
    CHECK_FALSE(has(notes, "intent"));
    CHECK_FALSE(has(sh.handle("find read in memory as intent"), "read the lease"));
    CHECK(has(sh.handle("find lease in memory as intent"), "no intent memory record mentions \"lease\""));
}

TEST_CASE("kinds since <tick> by size combines the tick filter with size ordering (M2.238)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "kinds since <tick> by size"));
    REQUIRE(has(sh.handle("remember a"), "remembered"));                           // tick 0
    REQUIRE(has(sh.handle("do read 1"), "completed"));                             // intent at tick 1
    REQUIRE(has(sh.handle("remember a much longer note to keep"), "remembered"));  // tick 1
    REQUIRE(has(sh.handle("remember and another long note here"), "remembered"));  // tick 1
    const auto out = sh.handle("kinds since 1 by size");
    const auto note = out.find("note: 2 records");
    const auto intent = out.find("intent: 1 record");
    REQUIRE(note != std::string::npos);
    REQUIRE(intent != std::string::npos);
    CHECK(note < intent);  // the notes take more bytes since tick 1
    CHECK(has(
        sh.handle("kinds since 1 by name"),
        "usage: kinds [by size | by use | by age | empty [count | by age] [since <tick>] | since <tick> [by size]]"));
}

TEST_CASE("records expiring before <tick> as <kind> keeps only one kind (M2.239)") {
    Shell sh;
    CHECK(has(sh.handle("help"), "records expiring before <tick> as <kind>"));
    REQUIRE(has(sh.handle("declare chore"), "declared"));
    REQUIRE(has(sh.handle("declare note"), "declared"));
    REQUIRE(has(sh.handle("remember pay rent until 5"), "remembered"));
    REQUIRE(has(sh.handle("remember sweep floor as chore until 6"), "remembered"));
    const auto chores = sh.handle("records expiring before 10 as chore");
    CHECK(has(chores, " chore, "));
    CHECK(has(chores, "expires at tick 6"));
    CHECK_FALSE(has(chores, "expires at tick 5"));
    CHECK(has(sh.handle("records expiring before 10 as plan"),
              "no memory records of kind \"plan\" expire before tick 10"));
    CHECK(has(sh.handle("records expiring before 10 as"), "usage: records expiring before <tick> [as <kind>]"));
}
