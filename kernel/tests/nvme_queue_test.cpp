#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include <doctest/doctest.h>

#include "aios/kernel/nvme/queue.hpp"

using namespace aios::kernel::nvme;

TEST_CASE("CAP decodes queue size, doorbell stride, timeout and page sizes") {
    // MQES 1023, CQR, TO 40 (20 s), DSTRD 2 (16-byte stride), NVM command set, MPSMIN 0, MPSMAX 4.
    const std::uint64_t cap = 1023ULL | (1ULL << 16) | (40ULL << 24) | (2ULL << 32) | (1ULL << 37) | (4ULL << 52);
    const auto c = decode_capabilities(cap);
    CHECK(c.max_queue_entries == 1024);
    CHECK(c.contiguous_queues);
    CHECK(c.ready_timeout_ms == 20000);
    CHECK(c.doorbell_stride == 16);
    CHECK(c.nvm_command_set);
    CHECK(c.min_page_size == 4096);
    CHECK(c.max_page_size == 65536);
    CHECK(submission_doorbell(c, 0) == 0x1000);
    CHECK(completion_doorbell(c, 0) == 0x1010);
    CHECK(submission_doorbell(c, 1) == 0x1020);
    CHECK(completion_doorbell(c, 1) == 0x1030);
}

TEST_CASE("the controller configuration enables NVM with 4 KiB pages and 64/16-byte entries") {
    CHECK(controller_configuration() == (1U | (6U << 16) | (4U << 20)));
    CHECK(admin_queue_attributes(32, 16) == ((15U << 16) | 31U));
}

TEST_CASE("commands are 64 bytes and put each field in its dword") {
    static_assert(sizeof(Command) == 64);
    static_assert(sizeof(Completion) == 16);
    const Command id = identify(7, kIdentifyController, 0, 0x5000);
    CHECK(id.cdw0 == (0x06U | (7U << 16)));
    CHECK(id.nsid == 0);
    CHECK(id.prp1 == 0x5000);
    CHECK(id.cdw10 == 1);

    const Command cq = create_io_completion_queue(8, 1, 64, 0x6000);
    CHECK(cq.cdw0 == (0x05U | (8U << 16)));
    CHECK(cq.prp1 == 0x6000);
    CHECK(cq.cdw10 == ((63U << 16) | 1U));
    CHECK(cq.cdw11 == 1U);  // physically contiguous, interrupts off

    const Command irq_cq = create_io_completion_queue(8, 1, 64, 0x6000, InterruptVector{3});
    CHECK(irq_cq.cdw10 == ((63U << 16) | 1U));
    CHECK(irq_cq.cdw11 == ((3U << 16) | 2U | 1U));  // vector 3, interrupts on, contiguous

    const Command sq = create_io_submission_queue(9, 1, 64, 0x7000, 1);
    CHECK(sq.cdw0 == (0x01U | (9U << 16)));
    CHECK(sq.cdw10 == ((63U << 16) | 1U));
    CHECK(sq.cdw11 == ((1U << 16) | 1U));

    const Command rd = read(10, 1, 0x1'2345'6789ULL, 8, 0x8000);
    CHECK(rd.cdw0 == (0x02U | (10U << 16)));
    CHECK(rd.nsid == 1);
    CHECK(rd.prp1 == 0x8000);
    CHECK(rd.cdw10 == 0x2345'6789U);
    CHECK(rd.cdw11 == 0x1U);
    CHECK(rd.cdw12 == 7U);  // zero-based block count
}

TEST_CASE("the submission ring refuses to overrun the head the controller reported") {
    std::array<Command, 4> slots{};
    auto made = SubmissionRing::over(slots);
    REQUIRE(made.has_value());
    SubmissionRing& ring = *made;
    CHECK(ring.push(identify(1, kIdentifyController, 0, 0)) == 1);
    CHECK(ring.push(identify(2, kIdentifyController, 0, 0)) == 2);
    CHECK(ring.push(identify(3, kIdentifyController, 0, 0)) == 3);
    CHECK_FALSE(ring.push(identify(4, kIdentifyController, 0, 0)).has_value());  // one slot stays empty
    CHECK((slots[2].cdw0 >> 16) == 3);
    CHECK(ring.consumed(2));
    CHECK(ring.push(identify(4, kIdentifyController, 0, 0)) == 0);  // wrapped
    CHECK((slots[3].cdw0 >> 16) == 4);
    CHECK_FALSE(ring.consumed(4));  // a head past the ring is refused
    CHECK_FALSE(ring.consumed(1));  // a head outside [head, tail] is refused
}

TEST_CASE("the completion ring takes entries while the phase tag matches and flips it on wrap") {
    std::array<Completion, 2> slots{};
    auto made = CompletionRing::over(slots);
    REQUIRE(made.has_value());
    CompletionRing& ring = *made;
    CHECK_FALSE(ring.next().has_value());  // zeroed memory has phase 0: nothing posted
    slots[0] = Completion{.dw0 = 0, .dw1 = 0, .sq_head = 1, .sq_id = 0, .cid = 5, .status = 1};
    const auto first = ring.next();
    REQUIRE(first.has_value());
    CHECK(first->cid == 5);
    CHECK(succeeded(*first));
    CHECK(ring.head() == 1);
    CHECK_FALSE(ring.next().has_value());
    slots[1] = Completion{.dw0 = 0, .dw1 = 0, .sq_head = 2, .sq_id = 0, .cid = 6, .status = 1 | (0x2U << 1)};
    const auto second = ring.next();
    REQUIRE(second.has_value());
    CHECK_FALSE(succeeded(*second));
    CHECK(status_code(*second) == 0x2);
    CHECK(ring.head() == 0);
    CHECK_FALSE(ring.next().has_value());  // slot 0 still has the old phase 1; we now expect 0
    slots[0].status = 0;                   // the controller's second lap writes phase 0
    CHECK(ring.next().has_value());
}

TEST_CASE("rings refuse storage outside 2..65536 entries") {
    CHECK_FALSE(SubmissionRing::over(std::span<Command>{}).has_value());
    CHECK_FALSE(CompletionRing::over(std::span<const Completion>{}).has_value());
    std::array<Command, 1> one{};
    CHECK_FALSE(SubmissionRing::over(one).has_value());
    std::vector<Completion> too_many(kMaxQueueEntries + 1);
    CHECK_FALSE(CompletionRing::over(too_many).has_value());
    std::vector<Command> most(kMaxQueueEntries);
    auto ring = SubmissionRing::over(most);
    REQUIRE(ring.has_value());
    // Fill to the last usable slot: the tail reaches 65535 and one slot stays empty.
    std::size_t pushed = 0;
    while (ring->push(Command{})) {
        ++pushed;
    }
    CHECK(pushed == kMaxQueueEntries - 1);
    CHECK(ring->tail() == 65535);
    CHECK(ring->consumed(65535));
    CHECK(ring->push(Command{}) == 0);  // wraps to slot 0
}
