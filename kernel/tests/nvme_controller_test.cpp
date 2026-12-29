// Roadmap M14.4b: NVMe controller bring-up (reset, admin queue, enable, Identify) against a fake
// controller that lives in host memory.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <span>
#include <string_view>

#include <doctest/doctest.h>

#include "aios/kernel/nvme/controller.hpp"

namespace nvme = aios::kernel::nvme;

namespace {

constexpr std::uint64_t kSubmissionPhys = 0x10000;
constexpr std::uint64_t kCompletionPhys = 0x11000;
constexpr std::uint64_t kIdentifyPhys = 0x12000;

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
            if ((c.cdw0 & 0xFFU) == nvme::kIdentify && c.prp1 == kIdentifyPhys && identify_page != nullptr) {
                identify_page->fill(std::byte{' '});
                const char* model = "QEMU NVMe Ctrl";
                std::memcpy(identify_page->data() + 24, model, std::strlen(model));
            }
            if (!answer) {
                continue;
            }
            nvme::Completion& done = cq[cq_tail];
            done.dw0 = 0;
            done.sq_head = sq_head;
            done.sq_id = 0;
            done.cid = static_cast<std::uint16_t>((c.cdw0 >> 16) + static_cast<std::uint32_t>(cid_offset));
            done.status = static_cast<std::uint16_t>((fail_status << 1) | phase);
            cq_tail = static_cast<std::uint16_t>((cq_tail + 1U) % cq.size());
            if (cq_tail == 0) {
                phase ^= 1U;
            }
        }
    }
};

struct Fixture {
    std::array<nvme::Command, 8> sq{};
    std::array<nvme::Completion, 8> cq{};
    std::array<std::byte, 4096> page{};
    FakeController fake;

    Fixture() {
        fake.sq = sq;
        fake.cq = cq;
        fake.identify_page = &page;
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
