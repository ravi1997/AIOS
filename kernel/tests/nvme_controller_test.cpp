// Roadmap M14.4b: NVMe controller bring-up (reset, admin queue, enable, Identify) against a fake
// controller that lives in host memory.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

#include <doctest/doctest.h>

#include "aios/kernel/nvme/controller.hpp"

namespace nvme = aios::kernel::nvme;

namespace {

constexpr std::uint64_t kSubmissionPhys = 0x10000;
constexpr std::uint64_t kCompletionPhys = 0x11000;
constexpr std::uint64_t kIdentifyPhys = 0x12000;
constexpr std::uint64_t kIoSubmissionPhys = 0x13000;
constexpr std::uint64_t kIoCompletionPhys = 0x14000;

/// A controller that becomes ready `latency` ticks after CC.EN changes and runs admin commands
/// as soon as the submission doorbell is written.
struct FakeController {
    std::uint64_t cap = 0x0020'0020'0F01'003FULL;  // MQES 63, CQR, TO 15 s, DSTRD 0, CSS NVM, MPS 4K
    std::uint32_t cc = 0;
    bool ready = false;
    bool fatal_on_enable = false;
    bool never_ready = false;
    bool answer = true;
    std::uint16_t fail_status = 0;
    int cid_offset = 0;
    int latency = 3;
    int countdown = -1;
    int ticks = 0;
    std::uint32_t aqa = 0;
    std::uint64_t asq = 0;
    std::uint64_t acq = 0;
    std::span<nvme::Command> sq;
    std::span<nvme::Completion> cq;
    std::array<std::byte, 4096>* identify_page = nullptr;
    std::uint16_t sq_head = 0;
    std::uint16_t cq_tail = 0;
    std::uint16_t phase = 1;
    std::uint16_t cq_head_doorbell = 0;
    std::map<std::size_t, int> writes;
    // I/O queue 1, once created.
    std::span<nvme::Command> io_sq;
    std::span<nvme::Completion> io_cq;
    bool io_cq_made = false;
    bool io_sq_made = false;
    bool refuse_io_sq = false;
    bool refuse_delete_cq = false;
    int deleted_cq = 0;
    std::uint16_t io_sq_head = 0;
    std::uint16_t io_cq_tail = 0;
    std::uint16_t io_phase = 1;
    std::uint64_t io_reads = 0;
    std::uint64_t last_read_lba = 0;
    std::uint8_t lbads = 9;
    std::uint32_t io_cq_cdw11 = 0;
    bool io_deferred = false;  // I/O completions wait for deliver_io(), as if behind an interrupt
    std::uint16_t io_doorbell = 0;

    std::uint32_t read32(std::size_t off) const {
        if (off == nvme::kRegStatus) {
            return (ready ? 1U : 0U) | (fatal_on_enable && (cc & 1U) != 0 ? 2U : 0U);
        }
        if (off == nvme::kRegConfiguration) {
            return cc;
        }
        FAIL("unexpected read32 at " << off);
        return 0;
    }
    std::uint64_t read64(std::size_t off) const {
        REQUIRE(off == nvme::kRegCapabilities);
        return cap;
    }
    void write32(std::size_t off, std::uint32_t v) {
        ++writes[off];
        if (off == nvme::kRegConfiguration) {
            if (((cc ^ v) & 1U) != 0) {
                countdown = latency;
            }
            cc = v;
        } else if (off == nvme::kRegAdminQueueAttrs) {
            CHECK_FALSE(ready);
            aqa = v;
        } else if (off == nvme::kDoorbellBase) {
            CHECK(ready);
            run_until(static_cast<std::uint16_t>(v));
        } else if (off == nvme::kDoorbellBase + 4) {
            cq_head_doorbell = static_cast<std::uint16_t>(v);
        } else if (off == nvme::kDoorbellBase + 8) {
            CHECK(io_sq_made);
            io_doorbell = static_cast<std::uint16_t>(v);
            if (!io_deferred) {
                run_io_until(io_doorbell);
            }
        } else if (off == nvme::kDoorbellBase + 12) {
            CHECK(io_cq_made);
        } else {
            FAIL("unexpected write32 at " << off);
        }
    }
    void write64(std::size_t off, std::uint64_t v) {
        ++writes[off];
        CHECK_FALSE(ready);
        if (off == nvme::kRegAdminSubmission) {
            asq = v;
        } else if (off == nvme::kRegAdminCompletion) {
            acq = v;
        } else {
            FAIL("unexpected write64 at " << off);
        }
    }
    void wait_ms() {
        ++ticks;
        if (countdown > 0 && --countdown == 0) {
            countdown = -1;
            if (!never_ready && !fatal_on_enable) {
                ready = (cc & 1U) != 0;
            } else if ((cc & 1U) == 0) {
                ready = false;
            }
        }
    }

    void run_until(std::uint16_t tail) {
        REQUIRE(asq == kSubmissionPhys);
        REQUIRE(acq == kCompletionPhys);
        while (sq_head != tail) {
            const nvme::Command c = sq[sq_head];
            sq_head = static_cast<std::uint16_t>((sq_head + 1U) % sq.size());
            std::uint16_t status = fail_status;
            const std::uint32_t opcode = c.cdw0 & 0xFFU;
            if (opcode == nvme::kIdentify && c.prp1 == kIdentifyPhys && identify_page != nullptr) {
                identify_page->fill(std::byte{' '});
                if (c.cdw10 == nvme::kIdentifyController) {
                    const char* model = "QEMU NVMe Ctrl";
                    std::memcpy(identify_page->data() + 24, model, std::strlen(model));
                } else {
                    identify_page->fill(std::byte{0});
                    const std::uint64_t blocks = 2048;
                    std::memcpy(identify_page->data(), &blocks, sizeof blocks);
                    (*identify_page)[25] = std::byte{1};               // two formats
                    (*identify_page)[26] = std::byte{1};               // the second is in use
                    (*identify_page)[128 + 4 + 2] = std::byte{lbads};  // LBAF1.LBADS
                    (*identify_page)[128 + 2] = std::byte{12};         // LBAF0: 4 KiB, unused
                }
            } else if (opcode == nvme::kCreateIoCompletionQueue) {
                CHECK(c.prp1 == kIoCompletionPhys);
                CHECK((c.cdw10 & 0xFFFFU) == 1);
                CHECK(((c.cdw10 >> 16) + 1U) == io_cq.size());
                if (io_cq_made && status == 0) {
                    status = 0x101;  // command specific: invalid queue identifier (already in use)
                }
                if (status == 0) {
                    io_cq_cdw11 = c.cdw11;
                    io_cq_made = true;
                }
            } else if (opcode == nvme::kCreateIoSubmissionQueue) {
                CHECK(io_cq_made);
                CHECK(c.prp1 == kIoSubmissionPhys);
                CHECK((c.cdw11 >> 16) == 1);
                if (refuse_io_sq && status == 0) {
                    status = 0x01;  // invalid opcode, as good as any refusal
                }
                if (status == 0) {
                    io_sq_made = true;
                }
            } else if (opcode == nvme::kDeleteIoCompletionQueue) {
                CHECK((c.cdw10 & 0xFFFFU) == 1);
                if (refuse_delete_cq && status == 0) {
                    status = 0x01;
                }
                if (status == 0) {
                    io_cq_made = false;
                    ++deleted_cq;
                }
            }
            if (!answer) {
                continue;
            }
            nvme::Completion& done = cq[cq_tail];
            done.dw0 = 0;
            done.sq_head = sq_head;
            done.sq_id = 0;
            done.cid = static_cast<std::uint16_t>((c.cdw0 >> 16) + static_cast<std::uint32_t>(cid_offset));
            done.status = static_cast<std::uint16_t>((status << 1) | phase);
            cq_tail = static_cast<std::uint16_t>((cq_tail + 1U) % cq.size());
            if (cq_tail == 0) {
                phase ^= 1U;
            }
        }
    }

    void deliver_io() { run_io_until(io_doorbell); }

    void run_io_until(std::uint16_t tail) {
        while (io_sq_head != tail) {
            const nvme::Command c = io_sq[io_sq_head];
            io_sq_head = static_cast<std::uint16_t>((io_sq_head + 1U) % io_sq.size());
            REQUIRE((c.cdw0 & 0xFFU) == nvme::kRead);
            REQUIRE(c.prp1 == kIdentifyPhys);
            last_read_lba = c.cdw10 | (std::uint64_t{c.cdw11} << 32);
            ++io_reads;
            identify_page->fill(std::byte{static_cast<std::uint8_t>(last_read_lba)});
            nvme::Completion& done = io_cq[io_cq_tail];
            done.sq_head = io_sq_head;
            done.sq_id = 1;
            done.cid = static_cast<std::uint16_t>(c.cdw0 >> 16);
            done.status = io_phase;
            io_cq_tail = static_cast<std::uint16_t>((io_cq_tail + 1U) % io_cq.size());
            if (io_cq_tail == 0) {
                io_phase ^= 1U;
            }
        }
    }
};

struct Fixture {
    std::array<nvme::Command, 8> sq{};
    std::array<nvme::Completion, 8> cq{};
    std::array<std::byte, 4096> page{};
    std::array<nvme::Command, 4> io_sq{};
    std::array<nvme::Completion, 4> io_cq{};
    FakeController fake;

    Fixture() {
        fake.sq = sq;
        fake.cq = cq;
        fake.io_sq = io_sq;
        fake.io_cq = io_cq;
        fake.identify_page = &page;
    }
    nvme::QueueMemory io_memory() {
        return {.submission = io_sq,
                .completion = io_cq,
                .submission_phys = kIoSubmissionPhys,
                .completion_phys = kIoCompletionPhys};
    }
    nvme::AdminMemory memory() {
        return {
            .submission = sq, .completion = cq, .submission_phys = kSubmissionPhys, .completion_phys = kCompletionPhys};
    }
};

}  // namespace

TEST_CASE("bring-up programs the admin queue while disabled, then enables and waits for ready") {
    Fixture f;
    auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
    REQUIRE(admin.has_value());
    CHECK(f.fake.ready);
    CHECK(f.fake.cc == nvme::controller_configuration());
    CHECK(f.fake.aqa == nvme::admin_queue_attributes(8, 8));
    CHECK(admin->capabilities().max_queue_entries == 64);
}

TEST_CASE("bring-up first disables a controller the firmware left enabled") {
    Fixture f;
    f.fake.cc = 1;
    f.fake.ready = true;
    auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
    REQUIRE(admin.has_value());
    CHECK(f.fake.writes[nvme::kRegConfiguration] == 2);  // disable, then enable
    CHECK(f.fake.ready);
}

TEST_CASE("bring-up gives up after the controller's own ready timeout") {
    Fixture f;
    f.fake.never_ready = true;
    f.fake.cap = (f.fake.cap & ~(0xFFULL << 24)) | (2ULL << 24);  // TO = 1 s
    auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
    REQUIRE_FALSE(admin.has_value());
    CHECK(admin.error() == nvme::BringUpError::EnableTimeout);
    CHECK(f.fake.ticks == 1000);
}

TEST_CASE("a controller fatal status during enable is reported, not waited out") {
    Fixture f;
    f.fake.fatal_on_enable = true;
    auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
    REQUIRE_FALSE(admin.has_value());
    CHECK(admin.error() == nvme::BringUpError::ControllerFatal);
    CHECK(f.fake.ticks < 10);
}

TEST_CASE("bring-up refuses controllers and queues it cannot drive, before touching CC") {
    SUBCASE("no NVM command set") {
        Fixture f;
        f.fake.cap &= ~(1ULL << 37);
        auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
        CHECK(admin.error() == nvme::BringUpError::NoNvmCommandSet);
        CHECK(f.fake.writes.empty());
    }
    SUBCASE("4 KiB pages unsupported") {
        Fixture f;
        f.fake.cap |= 1ULL << 48;  // MPSMIN 8 KiB
        auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
        CHECK(admin.error() == nvme::BringUpError::PageSizeUnsupported);
        CHECK(f.fake.writes.empty());
    }
    SUBCASE("admin queue larger than MQES allows") {
        Fixture f;
        f.fake.cap = (f.fake.cap & ~0xFFFFULL) | 3U;  // 4 entries
        auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
        CHECK(admin.error() == nvme::BringUpError::QueueTooLarge);
        CHECK(f.fake.writes.empty());
    }
    SUBCASE("rings of different sizes") {
        Fixture f;
        nvme::AdminMemory m = f.memory();
        m.completion = m.completion.first(4);
        auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, m);
        CHECK(admin.error() == nvme::BringUpError::QueueTooLarge);
    }
}

TEST_CASE("identify runs through the admin queue and its model number reads back trimmed") {
    Fixture f;
    auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
    REQUIRE(admin.has_value());
    for (int i = 0; i < 20; ++i) {  // more than the ring holds: heads and phases wrap
        auto done = admin->run(nvme::identify(0, nvme::kIdentifyController, 0, kIdentifyPhys));
        REQUIRE(done.has_value());
    }
    CHECK(f.fake.cq_head_doorbell == 20 % 8);
    const nvme::ModelNumber model = nvme::model_number(f.page);
    CHECK(std::string_view(model.text.data()) == "QEMU NVMe Ctrl");
}

TEST_CASE("admin command failures: error status, unanswered, and mismatched command id") {
    SUBCASE("error status") {
        Fixture f;
        auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
        f.fake.fail_status = 0x02;  // invalid field
        auto done = admin->run(nvme::identify(0, nvme::kIdentifyController, 0, kIdentifyPhys));
        CHECK(done.error() == nvme::BringUpError::CommandFailed);
    }
    SUBCASE("never answered") {
        Fixture f;
        auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
        f.fake.answer = false;
        const int before = f.fake.ticks;
        auto done = admin->run(nvme::identify(0, nvme::kIdentifyController, 0, kIdentifyPhys));
        CHECK(done.error() == nvme::BringUpError::CommandTimeout);
        CHECK(f.fake.ticks - before == static_cast<int>(nvme::kAdminCommandTimeoutMs));
        f.fake.answer = true;  // a late answer cannot be matched to anything: the queue stays shut
        auto again = admin->run(nvme::identify(0, nvme::kIdentifyController, 0, kIdentifyPhys));
        CHECK(again.error() == nvme::BringUpError::ControllerFatal);
    }
    SUBCASE("completion for another command") {
        Fixture f;
        auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
        f.fake.cid_offset = 1;
        auto done = admin->run(nvme::identify(0, nvme::kIdentifyController, 0, kIdentifyPhys));
        CHECK(done.error() == nvme::BringUpError::BadCompletion);
    }
}

TEST_CASE("disable clears CC.EN and waits until the controller is no longer ready") {
    Fixture f;
    auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
    REQUIRE(admin.has_value());
    CHECK(nvme::disable(f.fake, admin->capabilities()).has_value());
    CHECK_FALSE(f.fake.ready);
    CHECK((f.fake.cc & 1U) == 0);
}

TEST_CASE("an I/O queue pair is created through the admin queue and polled reads go through it") {
    Fixture f;
    auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
    REQUIRE(admin.has_value());
    auto io = admin->create_io_queue(1, f.io_memory());
    REQUIRE(io.has_value());
    CHECK(f.fake.io_sq_made);
    for (std::uint64_t lba = 0; lba < 10; ++lba) {  // more than the 4-slot ring holds
        auto done = io->run(nvme::read(0, 1, lba, 1, kIdentifyPhys));
        REQUIRE(done.has_value());
        CHECK(f.page[0] == std::byte{static_cast<std::uint8_t>(lba)});
    }
    CHECK(f.fake.io_reads == 10);
}

TEST_CASE("an interrupt-driven I/O queue waits through the caller's waiter, not the clock") {
    Fixture f;
    auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
    REQUIRE(admin.has_value());
    auto io = admin->create_io_queue(1, f.io_memory(), nvme::InterruptVector{0});
    REQUIRE(io.has_value());
    CHECK(f.fake.io_cq_cdw11 == 3U);  // vector 0, interrupts on, contiguous
    f.fake.io_deferred = true;
    const int ticks = f.fake.ticks;
    int waits = 0;
    for (std::uint64_t lba = 0; lba < 6; ++lba) {
        auto done = io->run(nvme::read(0, 1, lba, 1, kIdentifyPhys), [&] {
            ++waits;
            f.fake.deliver_io();
            return true;
        });
        REQUIRE(done.has_value());
        CHECK(f.page[0] == std::byte{static_cast<std::uint8_t>(lba)});
    }
    CHECK(waits == 6);
    CHECK(f.fake.ticks == ticks);  // never fell back to the millisecond clock
}

TEST_CASE("a waiter that gives up ends the command as timed out and the queue stays broken") {
    Fixture f;
    auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
    REQUIRE(admin.has_value());
    auto io = admin->create_io_queue(1, f.io_memory(), nvme::InterruptVector{0});
    REQUIRE(io.has_value());
    f.fake.io_deferred = true;
    CHECK(io->run(nvme::read(0, 1, 0, 1, kIdentifyPhys), [] { return false; }).error() ==
          nvme::BringUpError::CommandTimeout);
    // The late completion must not be taken for a later command's.
    f.fake.deliver_io();
    CHECK(io->run(nvme::read(0, 1, 1, 1, kIdentifyPhys), [] { return true; }).error() ==
          nvme::BringUpError::ControllerFatal);
}

TEST_CASE("a waiter that never sees the completion stops after the command timeout") {
    Fixture f;
    auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
    REQUIRE(admin.has_value());
    auto io = admin->create_io_queue(1, f.io_memory(), nvme::InterruptVector{0});
    REQUIRE(io.has_value());
    f.fake.io_deferred = true;
    std::uint32_t waits = 0;
    CHECK(io->run(nvme::read(0, 1, 0, 1, kIdentifyPhys), [&] { return ++waits > 0; }).error() ==
          nvme::BringUpError::CommandTimeout);
    CHECK(waits == nvme::kAdminCommandTimeoutMs);
}

TEST_CASE("I/O queue creation refuses bad ids and rings, and undoes the completion queue on failure") {
    SUBCASE("queue 0 is the admin queue") {
        Fixture f;
        auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
        CHECK(admin->create_io_queue(0, f.io_memory()).error() == nvme::BringUpError::QueueTooLarge);
        CHECK_FALSE(f.fake.io_cq_made);
    }
    SUBCASE("rings of different sizes") {
        Fixture f;
        auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
        nvme::QueueMemory m = f.io_memory();
        m.completion = m.completion.first(2);
        CHECK(admin->create_io_queue(1, m).error() == nvme::BringUpError::QueueTooLarge);
        CHECK_FALSE(f.fake.io_cq_made);
    }
    SUBCASE("submission queue refused") {
        Fixture f;
        auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
        f.fake.refuse_io_sq = true;
        CHECK(admin->create_io_queue(1, f.io_memory()).error() == nvme::BringUpError::CommandFailed);
        CHECK(f.fake.deleted_cq == 1);
        CHECK_FALSE(f.fake.io_cq_made);
        f.fake.refuse_io_sq = false;  // the id is free again
        CHECK(admin->create_io_queue(1, f.io_memory()).has_value());
    }
    SUBCASE("submission queue refused and the completion queue cannot be deleted") {
        Fixture f;
        auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
        f.fake.refuse_io_sq = true;
        f.fake.refuse_delete_cq = true;
        CHECK(admin->create_io_queue(1, f.io_memory()).error() == nvme::BringUpError::QueueCleanupFailed);
        CHECK(f.fake.io_cq_made);  // still there: the caller must disable the controller
    }
    SUBCASE("an id already in use is refused at the completion queue") {
        Fixture f;
        auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
        REQUIRE(admin->create_io_queue(1, f.io_memory()).has_value());
        CHECK(admin->create_io_queue(1, f.io_memory()).error() == nvme::BringUpError::CommandFailed);
    }
}

TEST_CASE("an I/O queue pair moves, never copies, and a moved-from handle runs nothing") {
    static_assert(!std::is_copy_constructible_v<nvme::QueuePair<FakeController>>);
    static_assert(!std::is_copy_assignable_v<nvme::QueuePair<FakeController>>);
    static_assert(std::is_nothrow_move_constructible_v<nvme::QueuePair<FakeController>>);
    Fixture f;
    auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
    REQUIRE(admin.has_value());
    auto io = admin->create_io_queue(1, f.io_memory());
    REQUIRE(io.has_value());
    nvme::QueuePair<FakeController> moved = std::move(*io);
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move): the point of the test
    CHECK(io->run(nvme::read(0, 1, 3, 1, kIdentifyPhys)).error() == nvme::BringUpError::ControllerFatal);
    CHECK(f.fake.io_reads == 0);
    REQUIRE(moved.run(nvme::read(0, 1, 4, 1, kIdentifyPhys)).has_value());
    CHECK(f.page[0] == std::byte{4});
}

TEST_CASE("Identify Namespace gives the size and the block size of the format in use") {
    Fixture f;
    auto admin = nvme::AdminQueue<FakeController>::enable(f.fake, f.memory());
    REQUIRE(admin->run(nvme::identify(0, nvme::kIdentifyNamespace, 1, kIdentifyPhys)).has_value());
    auto ns = nvme::namespace_info(f.page);
    REQUIRE(ns.has_value());
    CHECK(ns->blocks == 2048);
    CHECK(ns->block_size == 512);

    SUBCASE("a format index past NLBAF is refused") {
        f.page[26] = std::byte{2};
        CHECK_FALSE(nvme::namespace_info(f.page).has_value());
    }
    SUBCASE("blocks larger than a page are refused") {
        f.page[128 + 4 + 2] = std::byte{13};
        CHECK_FALSE(nvme::namespace_info(f.page).has_value());
    }
    SUBCASE("4 KiB blocks with 8 bytes of extended metadata are refused") {
        f.page[128 + 4 + 2] = std::byte{12};
        f.page[128 + 4] = std::byte{8};  // LBAF1.MS
        f.page[26] = std::byte{0x11};    // format 1, metadata at the end of each block
        CHECK_FALSE(nvme::namespace_info(f.page).has_value());
    }
    SUBCASE("separate metadata is refused too") {
        f.page[128 + 4 + 1] = std::byte{1};  // LBAF1.MS = 256
        CHECK_FALSE(nvme::namespace_info(f.page).has_value());
    }
    SUBCASE("an inactive namespace (size 0) is refused") {
        std::fill_n(f.page.begin(), 8, std::byte{0});
        CHECK_FALSE(nvme::namespace_info(f.page).has_value());
    }
}
