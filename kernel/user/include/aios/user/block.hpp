#pragma once

// The block protocol the virtio-blk driver domain serves over IPC (roadmap M7.3d, M13.2). A client
// calls with kReadTag and a ReadRequest; the reply carries a ReadReply. A sector does not fit in one
// message, so a write is staged: kStageTag calls copy bytes into the driver's one staged sector,
// then kWriteTag writes it to a sector and clears it, also when the write is refused or fails.
// kFlushTag asks the device to make every completed write durable. Stage, write and flush reply
// with a Status. kStopTag ends the server.

#include <cstdint>

namespace aios::user::block {

inline constexpr std::uint64_t kReadTag = 0xB10C'0001;
inline constexpr std::uint64_t kStopTag = 0xB10C'0002;
inline constexpr std::uint64_t kStageTag = 0xB10C'0003;
inline constexpr std::uint64_t kWriteTag = 0xB10C'0004;
inline constexpr std::uint64_t kFlushTag = 0xB10C'0005;

inline constexpr std::uint64_t kOk = 0;
inline constexpr std::uint64_t kOutOfRange = 1;  ///< the sector is past the end of the disk
inline constexpr std::uint64_t kDeviceError = 2;
inline constexpr std::uint64_t kBadRequest = 3;
inline constexpr std::uint64_t kReadOnly = 4;     ///< the device refuses writes
inline constexpr std::uint64_t kUnsupported = 5;  ///< the device offers no flush

/// The FNV-1a hash used in a successful ReadReply.
constexpr std::uint64_t checksum(const char* s, std::uint64_t n) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::uint64_t i = 0; i < n; ++i) {
        h = (h ^ static_cast<std::uint8_t>(s[i])) * 1099511628211ULL;
    }
    return h;
}

struct ReadRequest {
    std::uint64_t sector = 0;
};

/// The first 64 bytes of the sector, and the FNV-1a hash of all 512.
struct ReadReply {
    std::uint64_t status = kBadRequest;
    std::uint64_t checksum = 0;
    char head[64] = {};
};

/// Copies `length` bytes into the staged sector at `offset`; refused unless offset + length <= 512.
struct StageRequest {
    std::uint32_t offset = 0;
    std::uint32_t length = 0;
    char bytes[96] = {};
};

/// The driver's side of kStageTag: copies the request into `sector` (512 bytes). `device_idle` is
/// false while an abandoned or unfinished request may still let the device read the staged sector;
/// staging is then refused and the sector left as it is.
constexpr std::uint64_t stage(char* sector, const StageRequest& r, bool device_idle) noexcept {
    if (r.length > sizeof r.bytes || r.offset > 512 - r.length) {
        return kBadRequest;
    }
    if (!device_idle) {
        return kDeviceError;
    }
    for (std::uint32_t i = 0; i < r.length; ++i) {
        sector[r.offset + i] = r.bytes[i];
    }
    return kOk;
}

/// The driver's side after kWriteTag, whatever its status: once the device no longer owns the staged
/// sector (`device_idle`), it is cleared, so a refused or failed write never leaves bytes behind for
/// the next one. While the device may still read it, it is left alone.
constexpr void end_write(char* sector, bool device_idle) noexcept {
    if (!device_idle) {
        return;
    }
    for (std::uint32_t i = 0; i < 512; ++i) {
        sector[i] = 0;
    }
}

struct WriteRequest {
    std::uint64_t sector = 0;
};

struct Status {
    std::uint64_t status = kBadRequest;
};

}  // namespace aios::user::block
