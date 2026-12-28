// A client of the virtio-blk driver's block protocol (roadmap M7.3d). rdi is the console, rsi the
// driver's service endpoint (Send). Reads sector 1 and prints its first line, checks that a sector
// past the end is refused, writes sector 2, flushes it and reads it back (boot/kernel-tests.sh then
// finds it in the disk image), then stops the server. On a read-only disk it checks that the write
// is refused instead. Exits 0, or the step that failed.

#include <cstddef>
#include <cstdint>

#include "aios/user/block.hpp"
#include "aios/user/sys.hpp"

namespace user = aios::user;
namespace block = aios::user::block;

namespace {

std::uint64_t read(std::uint64_t service, std::uint64_t sector, block::ReadReply& out) noexcept {
    user::Message answer;
    if (user::call(service, user::Message::of(block::kReadTag, block::ReadRequest{.sector = sector}), answer) !=
        user::SysError::Ok) {
        return 1;
    }
    auto r = answer.as<block::ReadReply>(block::kReadTag);
    if (!r) {
        return 2;
    }
    out = *r;
    return 0;
}

std::uint64_t status_of(std::uint64_t service, std::uint64_t tag, const auto& request) noexcept {
    user::Message answer;
    if (user::call(service, user::Message::of(tag, request), answer) != user::SysError::Ok) {
        return ~std::uint64_t{0};
    }
    auto r = answer.as<block::Status>(tag);
    return r ? r->status : ~std::uint64_t{0};
}

constexpr char kWritten[] = "AIOS disk: sector 2 written over IPC\n";

}  // namespace

extern "C" std::uint64_t aios_main(std::uint64_t console, std::uint64_t service) noexcept {
    // An unknown one-way request has no caller waiting; the next Call must still succeed.
    if (user::send(service, user::Message::of(0, std::uint64_t{0})) != user::SysError::Ok) {
        return 13;
    }
    block::ReadReply reply;
    if (read(service, 1, reply) != 0 || reply.status != block::kOk) {
        return 10;
    }
    std::uint64_t len = 0;
    while (len < sizeof reply.head && reply.head[len] != '\n' && reply.head[len] != '\0') {
        ++len;
    }
    (void)user::print(console, "AIOS user: block client got sector 1: ");
    (void)user::debug_write(console, reply.head, len);
    (void)user::print(console, "\n");
    constexpr char kHex[] = "0123456789abcdef";
    char hash[16]{};
    for (std::size_t i = 0; i < sizeof hash; ++i) {
        hash[i] = kHex[(reply.checksum >> (4 * (sizeof hash - 1 - i))) & 0xFU];
    }
    (void)user::print(console, "AIOS user: block client checksum: ");
    (void)user::debug_write(console, hash, sizeof hash);
    (void)user::print(console, "\n");

    if (read(service, std::uint64_t{1} << 40, reply) != 0 || reply.status != block::kOutOfRange) {
        return 11;
    }
    (void)user::print(console, "AIOS user: block client: a sector past the end was refused\n");

    block::StageRequest stage{.offset = 500, .length = 13};
    if (status_of(service, block::kStageTag, stage) != block::kBadRequest) {
        return 14;  // past the end of the sector
    }
    stage = block::StageRequest{.offset = 0, .length = sizeof kWritten - 1};
    for (std::size_t i = 0; i < stage.length; ++i) {
        stage.bytes[i] = kWritten[i];
    }
    if (status_of(service, block::kStageTag, stage) != block::kOk) {
        return 15;
    }
    const std::uint64_t written = status_of(service, block::kWriteTag, block::WriteRequest{.sector = 2});
    if (written == block::kReadOnly) {
        // qemu-run.sh attaches a disk writable only when asked to (AIOS_DISK_WRITABLE=1).
        (void)user::print(console, "AIOS user: block client: the disk is read-only, so its write was refused\n");
        user::Message stopped;
        return user::call(service, user::Message::of(block::kStopTag, std::uint64_t{0}), stopped) == user::SysError::Ok
                   ? 0
                   : 12;
    }
    if (written != block::kOk || status_of(service, block::kFlushTag, std::uint64_t{0}) != block::kOk) {
        return 15;
    }
    if (read(service, 2, reply) != 0 || reply.status != block::kOk) {
        return 16;
    }
    for (std::size_t i = 0; i < sizeof reply.head; ++i) {
        const char want = i < sizeof kWritten - 1 ? kWritten[i] : '\0';
        if (reply.head[i] != want) {
            return 17;  // the staged sector is cleared after a write, so the rest reads back as zero
        }
    }
    (void)user::print(console, "AIOS user: block client wrote sector 2, flushed it and read it back\n");

    user::Message done;
    if (user::call(service, user::Message::of(block::kStopTag, std::uint64_t{0}), done) != user::SysError::Ok) {
        return 12;
    }
    return 0;
}
