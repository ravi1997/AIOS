#pragma once

// The block protocol the virtio-blk driver domain serves over IPC (roadmap M7.3d). A client calls
// with kReadTag and a ReadRequest; the reply carries a ReadReply. kStopTag ends the server.

#include <cstdint>

namespace aios::user::block {

inline constexpr std::uint64_t kReadTag = 0xB10C'0001;
inline constexpr std::uint64_t kStopTag = 0xB10C'0002;

inline constexpr std::uint64_t kOk = 0;
inline constexpr std::uint64_t kOutOfRange = 1;  ///< the sector is past the end of the disk
inline constexpr std::uint64_t kDeviceError = 2;
inline constexpr std::uint64_t kBadRequest = 3;

struct ReadRequest {
    std::uint64_t sector = 0;
};

/// The first 64 bytes of the sector, and the FNV-1a hash of all 512.
struct ReadReply {
    std::uint64_t status = kBadRequest;
    std::uint64_t checksum = 0;
    char head[64] = {};
};

}  // namespace aios::user::block
