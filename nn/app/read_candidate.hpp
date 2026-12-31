#pragma once

// Reads a candidate model file for the command-line tools (aios-nn-bench --eval, M5.77;
// aios-nn-export-intent completer-q8 <file>, M5.78).
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace aios::nn::app {

/// The largest candidate file --eval reads (M5.77 review): far above any completer that fits
/// CommandCompleter::kCost, so only a wrong or hostile input reaches it.
inline constexpr std::uintmax_t kMaxCandidateBytes = std::uintmax_t{64} << 20;

/// Reads a candidate completer file: a regular file of at most kMaxCandidateBytes, read in full.
/// Anything else (missing, a directory, a FIFO or device, too big, a short or failed read) is nullopt,
/// so the caller reports it as exit 2 and never as a low score. The path is opened once, non-blocking
/// (so a FIFO swapped in for the file cannot hang the open), and the type and size checks fstat that
/// same descriptor, so the object that is checked is the object that is read (M5.77 review).
inline std::optional<std::vector<std::uint8_t>> read_candidate(const char* path) noexcept {
    try {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg,hicpp-vararg): POSIX open
        const int fd = ::open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
        if (fd < 0) {
            return std::nullopt;
        }
        const class Closer {
        public:
            explicit Closer(int owned) noexcept : fd_(owned) {}
            Closer(const Closer&) = delete;
            Closer& operator=(const Closer&) = delete;
            Closer(Closer&&) = delete;
            Closer& operator=(Closer&&) = delete;
            ~Closer() { ::close(fd_); }

        private:
            int fd_;
        } closer(fd);
        struct stat info{};
        if (::fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size < 0 ||
            static_cast<std::uintmax_t>(info.st_size) > kMaxCandidateBytes) {
            return std::nullopt;
        }
        const auto size = static_cast<std::size_t>(info.st_size);
        // One byte more than fstat reported, so a file that grew after the check is refused, not cut short.
        std::vector<std::uint8_t> bytes(size + 1);
        std::size_t got = 0;
        while (got < bytes.size()) {
            const ::ssize_t n = ::read(fd, bytes.data() + got, bytes.size() - got);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n < 0) {
                return std::nullopt;
            }
            if (n == 0) {
                break;
            }
            got += static_cast<std::size_t>(n);
        }
        if (got != size) {
            return std::nullopt;
        }
        bytes.resize(size);
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

}  // namespace aios::nn::app
