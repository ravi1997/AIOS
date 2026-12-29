// A client of the NVMe driver's block service (roadmap M14.4c3a), domain 55. rdi is the console,
// rsi the driver's service endpoint (Send). Reads sector 1 and checks the FNV-1a hash of all 512
// bytes against the image boot/kernel-tests.sh made, checks that a sector past the end and a write
// are refused, then stops the server. Exits 0, or the step that failed. The kernel runs it only
// with the `nvme-test` boot flag, since it expects the test image.

#include <cstddef>
#include <cstdint>

#include "aios/user/block.hpp"
#include "aios/user/sys.hpp"

namespace user = aios::user;
namespace block = aios::user::block;

namespace {

/// Sector 1 of the test image: this line, then zeros to 512 bytes.
constexpr char kSector1[] = "AIOS nvme: sector 1 served over IPC\n";

std::uint64_t expected_checksum() noexcept {
    char sector[512] = {};
    for (std::size_t i = 0; i + 1 < sizeof kSector1; ++i) {
        sector[i] = kSector1[i];
    }
    return block::checksum(sector, sizeof sector);
}

}  // namespace

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t service) noexcept {
    user::Message answer;
    if (user::call(service, user::Message::of(block::kReadTag, block::ReadRequest{.sector = 1}), answer) !=
        user::SysError::Ok) {
        return 1;
    }
    auto read = answer.as<block::ReadReply>(block::kReadTag);
    if (!read || read->status != block::kOk) {
        return 2;
    }
    if (read->checksum != expected_checksum()) {
        return 3;
    }
    std::uint64_t len = 0;
    while (len < sizeof read->head && read->head[len] != '\n' && read->head[len] != '\0') {
        ++len;
    }
    (void)user::print(console, "AIOS user: NVMe client got sector 1: ");
    (void)user::debug_write(console, read->head, len);
    (void)user::print(console, "\n");

    if (user::call(service, user::Message::of(block::kReadTag, block::ReadRequest{.sector = 1ULL << 40}), answer) !=
            user::SysError::Ok ||
        !answer.as<block::ReadReply>(block::kReadTag) ||
        answer.as<block::ReadReply>(block::kReadTag)->status != block::kOutOfRange) {
        return 4;
    }
    if (user::call(service, user::Message::of(block::kWriteTag, block::WriteRequest{.sector = 1}), answer) !=
            user::SysError::Ok ||
        !answer.as<block::Status>(block::kWriteTag) ||
        answer.as<block::Status>(block::kWriteTag)->status != block::kReadOnly) {
        return 5;
    }
    (void)user::print(console, "AIOS user: NVMe client: a sector past the end and a write were refused\n");
    if (user::call(service, user::Message::of(block::kStopTag, std::uint64_t{0}), answer) != user::SysError::Ok) {
        return 6;
    }
    return 0;
}
