#include "aios/kernel/ipc/ipc.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

#include <doctest/doctest.h>

using namespace aios::kernel::ipc;

namespace {

using Engine = Ipc<8, 4>;  // 8 threads, 4 endpoints
constexpr ThreadId kClient = 1;
constexpr ThreadId kServer = 2;
constexpr ThreadId kOther = 3;
constexpr EndpointId kEp = 0;

struct Add {
    std::int64_t a;
    std::int64_t b;
};
struct Sum {
    std::int64_t value;
};
constexpr std::uint64_t kAddTag = 0xadd;
constexpr std::uint64_t kSumTag = 0x5a;

// The engine owns a lock, so it can't be moved: tests start their threads in place.
void start_all(Engine& e, std::initializer_list<ThreadId> threads) {
    for (ThreadId t : threads) {
        REQUIRE(e.start(t).has_value());
    }
}

}  // namespace

TEST_CASE("typed messages round-trip and refuse the wrong tag or type size") {
    const Message m = Message::of(kAddTag, Add{.a = 40, .b = 2});
    CHECK(m.tag == kAddTag);
    CHECK(m.length == sizeof(Add));
    CHECK(m.as<Add>(kAddTag).value().b == 2);
    CHECK_FALSE(m.as<Add>(kSumTag).has_value());
    CHECK_FALSE(m.as<Sum>(kAddTag).has_value());
}

TEST_CASE("started threads run in FIFO order") {
    Engine e;
    start_all(e, {kClient, kServer, kOther});
    CHECK(e.pick_next() == kClient);
    CHECK(e.pick_next() == kServer);
    CHECK(e.pick_next() == kOther);
    CHECK(e.pick_next() == kNoThread);
}

TEST_CASE("a receiver waiting first gets the message; the sender does not block") {
    Engine e;
    start_all(e, {kClient, kServer});
    CHECK(e.recv(kServer, kEp).value() == Outcome::Blocked);
    CHECK(e.state(kServer) == ThreadState::RecvBlocked);
    CHECK(e.send(kClient, kEp, Message::of(kAddTag, Add{1, 2})).value() == Outcome::Continue);
    CHECK(e.state(kServer) == ThreadState::Ready);
    CHECK(e.inbox(kServer).as<Add>(kAddTag).value().a == 1);
    CHECK(e.inbox(kServer).sender == kClient);
}

TEST_CASE("a sender waiting first blocks until a receiver takes the message") {
    Engine e;
    start_all(e, {kClient, kServer});
    (void)e.pick_next();
    (void)e.pick_next();
    CHECK(e.send(kClient, kEp, Message::of(kAddTag, Add{5, 6})).value() == Outcome::Blocked);
    CHECK(e.state(kClient) == ThreadState::SendBlocked);
    CHECK(e.recv(kServer, kEp).value() == Outcome::Continue);
    CHECK(e.inbox(kServer).as<Add>(kAddTag).value().b == 6);
    CHECK(e.state(kClient) == ThreadState::Ready);
    CHECK(e.pick_next() == kClient);
}

TEST_CASE("call blocks for the reply, and reply wakes exactly the caller") {
    Engine e;
    start_all(e, {kClient, kServer});
    (void)e.pick_next();
    (void)e.pick_next();
    CHECK(e.recv(kServer, kEp).value() == Outcome::Blocked);
    CHECK(e.call(kClient, kEp, Message::of(kAddTag, Add{40, 2})).value() == Outcome::Blocked);
    CHECK(e.state(kClient) == ThreadState::ReplyBlocked);
    CHECK(e.pick_next() == kServer);
    const Add req = e.inbox(kServer).as<Add>(kAddTag).value();
    CHECK(e.reply(kServer, Message::of(kSumTag, Sum{req.a + req.b})).has_value());
    CHECK(e.state(kClient) == ThreadState::Ready);
    CHECK(e.inbox(kClient).as<Sum>(kSumTag).value().value == 42);
    CHECK(e.reply(kServer, Message::of(kSumTag, Sum{0})).error() == IpcError::NoCaller);
}

TEST_CASE("a call that finds no receiver queues, then waits for the reply") {
    Engine e;
    start_all(e, {kClient, kServer});
    (void)e.pick_next();
    (void)e.pick_next();
    CHECK(e.call(kClient, kEp, Message::of(kAddTag, Add{1, 1})).value() == Outcome::Blocked);
    CHECK(e.state(kClient) == ThreadState::SendBlocked);
    CHECK(e.recv(kServer, kEp).value() == Outcome::Continue);
    CHECK(e.state(kClient) == ThreadState::ReplyBlocked);
    CHECK(e.reply(kServer, Message::of(kSumTag, Sum{2})).has_value());
    CHECK(e.inbox(kClient).as<Sum>(kSumTag).value().value == 2);
}

TEST_CASE("queued senders are served in arrival order") {
    Engine e;
    start_all(e, {kClient, kServer, kOther});
    for (int i = 0; i < 3; ++i) {
        (void)e.pick_next();
    }
    (void)e.send(kClient, kEp, Message::of(kAddTag, Add{1, 0}));
    (void)e.send(kOther, kEp, Message::of(kAddTag, Add{2, 0}));
    (void)e.recv(kServer, kEp);
    CHECK(e.inbox(kServer).sender == kClient);
    (void)e.recv(kServer, kEp);
    CHECK(e.inbox(kServer).sender == kOther);
}

TEST_CASE("blocked or unknown threads cannot issue IPC, and bad endpoints are refused") {
    Engine e;
    start_all(e, {kClient, kServer});
    (void)e.recv(kServer, kEp);
    CHECK(e.send(kServer, kEp, Message{}).error() == IpcError::NotRunnable);
    CHECK(e.send(7, kEp, Message{}).error() == IpcError::NotRunnable);
    CHECK(e.send(kClient, 9, Message{}).error() == IpcError::InvalidEndpoint);
    CHECK(e.send(99, kEp, Message{}).error() == IpcError::InvalidThread);
}

TEST_CASE("when a server dies, its caller wakes with PeerDied and its queues are cleaned") {
    Engine e;
    start_all(e, {kClient, kServer, kOther});
    for (int i = 0; i < 3; ++i) {
        (void)e.pick_next();
    }
    (void)e.recv(kServer, kEp);
    (void)e.call(kClient, kEp, Message::of(kAddTag, Add{1, 1}));
    (void)e.pick_next();  // server runs
    e.exit(kServer);
    CHECK(e.state(kServer) == ThreadState::Dead);
    CHECK(e.state(kClient) == ThreadState::Ready);
    CHECK(e.result(kClient) == IpcError::PeerDied);

    (void)e.send(kOther, kEp, Message{});  // other queues on the endpoint, then dies
    e.exit(kOther);
    CHECK(e.recv(kClient, kEp).value() == Outcome::Blocked);  // nobody left to receive from
}

TEST_CASE("messages are copied: changing the original after send does not change the delivery") {
    Engine e;
    start_all(e, {kClient, kServer});
    (void)e.recv(kServer, kEp);
    Message m = Message::of(kAddTag, Add{7, 7});
    (void)e.send(kClient, kEp, m);
    m = Message::of(kAddTag, Add{0, 0});
    CHECK(e.inbox(kServer).as<Add>(kAddTag).value().a == 7);
}

TEST_CASE("a server must reply before it receives again") {
    Engine e;
    start_all(e, {kClient, kServer});
    (void)e.recv(kServer, kEp);
    (void)e.call(kClient, kEp, Message::of(kAddTag, Add{1, 1}));
    CHECK(e.recv(kServer, kEp).error() == IpcError::ReplyPending);
    CHECK(e.reply(kServer, Message{}).has_value());
    CHECK(e.recv(kServer, kEp).value() == Outcome::Blocked);
}

namespace {
struct RecordingQueue {
    static inline std::vector<int> shared;  // +t on push, -t-1 on remove
    void push(ThreadId t) { shared.push_back(static_cast<int>(t)); }
    void remove(ThreadId t) { shared.push_back(-static_cast<int>(t) - 1); }
    [[nodiscard]] bool empty() const { return true; }
    ThreadId pop() { return kNoThread; }
};
}  // namespace

TEST_CASE("a pluggable ready queue sees every wake-up and block") {
    RecordingQueue::shared.clear();
    Ipc<4, 1, RecordingQueue> e;
    REQUIRE(e.start(1).has_value());
    REQUIRE(e.start(2).has_value());
    (void)e.recv(2, 0);
    (void)e.send(1, 0, Message{});
    // start pushes; recv removes 2; send wakes 2.
    CHECK(std::find(RecordingQueue::shared.begin(), RecordingQueue::shared.end(), -3) != RecordingQueue::shared.end());
    CHECK(RecordingQueue::shared.back() == 2);
}

namespace {
/// Records whether this CPU's interrupts were off each time the engine called the ready queue.
struct InterruptCheckingQueue {
    static inline std::vector<bool> interrupts_on;
    void push(ThreadId /*t*/) { interrupts_on.push_back(aios::kernel::sync::InterruptFlag::enabled()); }
    void remove(ThreadId /*t*/) { interrupts_on.push_back(aios::kernel::sync::InterruptFlag::enabled()); }
    [[nodiscard]] bool empty() const { return true; }
    ThreadId pop() { return kNoThread; }
};
}  // namespace

TEST_CASE("the engine keeps interrupts off while it holds its lock, and restores them after") {
    using aios::kernel::sync::InterruptFlag;
    InterruptCheckingQueue::interrupts_on.clear();
    InterruptFlag::set_for_test(true);
    Ipc<4, 1, InterruptCheckingQueue> e;
    REQUIRE(e.start(1).has_value());
    REQUIRE(e.start(2).has_value());
    (void)e.recv(2, 0);
    CHECK(InterruptFlag::enabled());
    e.notify(0, 1);  // as an interrupt handler would
    CHECK(InterruptFlag::enabled());
    REQUIRE(InterruptCheckingQueue::interrupts_on.size() >= 4);  // two starts, a block, a wake
    CHECK(std::ranges::none_of(InterruptCheckingQueue::interrupts_on, [](bool on) { return on; }));
}

TEST_CASE("a notification wakes a waiting receiver with its bits and no sender") {
    Engine e;
    start_all(e, {kServer});
    REQUIRE(e.recv(kServer, kEp).value() == Outcome::Blocked);
    e.notify(kEp, 0b101);
    CHECK(e.state(kServer) == ThreadState::Ready);
    const Message& m = e.inbox(kServer);
    CHECK(m.tag == kNotificationTag);
    CHECK(m.sender == kNoThread);
    CHECK(m.as<std::uint64_t>(kNotificationTag).value() == 0b101);
}

TEST_CASE("has_receivers tells whether a thread waits on an endpoint") {
    Engine e;
    start_all(e, {kServer});
    CHECK_FALSE(e.has_receivers(kEp));
    REQUIRE(e.recv(kServer, kEp).value() == Outcome::Blocked);
    CHECK(e.has_receivers(kEp));
    e.notify(kEp, 1);
    CHECK_FALSE(e.has_receivers(kEp));
    CHECK_FALSE(e.has_receivers(99));
}

TEST_CASE("a server that owes a reply can wait for a notification, and still reply after it") {
    constexpr EndpointId kIrq = 1;
    Engine e;
    start_all(e, {kClient, kServer});
    REQUIRE(e.call(kClient, kEp, Message::of(kAddTag, Add{1, 2})).value() == Outcome::Blocked);
    REQUIRE(e.recv(kServer, kEp).value() == Outcome::Continue);
    CHECK_FALSE(e.recv(kServer, kIrq).has_value());  // a plain receive is refused while a reply is owed
    REQUIRE(e.wait(kServer, kIrq).value() == Outcome::Blocked);
    CHECK(e.has_receivers(kIrq));
    (void)e.send(kClient, kIrq, Message{});  // refused: the client is blocked in its call
    e.notify(kIrq, 0b10);
    CHECK(e.state(kServer) == ThreadState::Ready);
    CHECK(e.inbox(kServer).as<std::uint64_t>(kNotificationTag).value() == 0b10);
    CHECK(e.reply(kServer, Message::of(kAddTag, 3)).has_value());
    CHECK(e.state(kClient) == ThreadState::Ready);
}

TEST_CASE("wait takes pending bits at once, and senders never satisfy it") {
    Engine e;
    start_all(e, {kClient, kServer});
    e.notify(kEp, 1);
    CHECK(e.wait(kServer, kEp).value() == Outcome::Continue);
    CHECK(e.inbox(kServer).tag == kNotificationTag);
    REQUIRE(e.wait(kServer, kEp).value() == Outcome::Blocked);
    CHECK(e.send(kClient, kEp, Message::of(kAddTag, Add{1, 1})).value() == Outcome::Blocked);
    CHECK(e.state(kServer) == ThreadState::RecvBlocked);
    e.exit(kServer);
    CHECK_FALSE(e.has_receivers(kEp));
    CHECK_FALSE(e.wait(99, kEp).has_value());
}

TEST_CASE("notifications with nobody waiting accumulate and are taken by the next receive") {
    Engine e;
    start_all(e, {kServer});
    e.notify(kEp, 0b001);
    e.notify(kEp, 0b100);
    CHECK(e.recv(kServer, kEp).value() == Outcome::Continue);
    CHECK(e.inbox(kServer).as<std::uint64_t>(kNotificationTag).value() == 0b101);
    CHECK(e.recv(kServer, kEp).value() == Outcome::Blocked);  // consumed
}

TEST_CASE("pending notifications come before queued senders, and never block anyone") {
    Engine e;
    start_all(e, {kClient, kServer});
    REQUIRE(e.send(kClient, kEp, Message::of(kAddTag, Add{.a = 1, .b = 2})).value() == Outcome::Blocked);
    e.notify(kEp, 1);
    CHECK(e.recv(kServer, kEp).value() == Outcome::Continue);
    CHECK(e.inbox(kServer).tag == kNotificationTag);
    CHECK(e.recv(kServer, kEp).value() == Outcome::Continue);
    CHECK(e.inbox(kServer).tag == kAddTag);
    e.notify(99, 1);   // an unknown endpoint is ignored
    e.notify(kEp, 0);  // no bits, nothing to deliver
    CHECK(e.recv(kServer, kEp).value() == Outcome::Blocked);
}

TEST_CASE("only a dead thread can be reclaimed, and then started again") {
    Engine e;
    start_all(e, {kClient});
    CHECK(e.reclaim(kClient).error() == IpcError::NotRunnable);  // still live
    CHECK(e.reclaim(kServer).error() == IpcError::NotRunnable);  // never started
    CHECK(e.reclaim(8).error() == IpcError::InvalidThread);
    e.exit(kClient);
    CHECK(e.state(kClient) == ThreadState::Dead);
    CHECK(e.start(kClient).error() == IpcError::NotRunnable);  // dead slots stay dead until reclaimed
    CHECK(e.reclaim(kClient).has_value());
    CHECK(e.state(kClient) == ThreadState::Inactive);
    CHECK(e.start(kClient).has_value());
    CHECK(e.pick_next() == kClient);
}
