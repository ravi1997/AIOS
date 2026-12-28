// aios-nn-bench: prints one JSON report of inference tokens per second (roadmap M5.22c).
// Usage: aios-nn-bench [--quick | --judges | --completer [prefix] | --eval [file]]. Exits 1 if the backends' outputs
// differ, with
// --judges (roadmap M5.27) if any judge's worst observed judgment exceeds its declared kCost.cpu_ns, or with --eval
// (M5.39) if a default model scores below its pinned held-out floor. --completer (M5.59) prints the model
// steps and time of complete and complete_k (k = 1..3) for the baked completer on `prefix` (default "hist",
// M5.65), for the F32 and the Q8_0 weights (M5.71), and exits 1 if complete_k(k) ever takes more steps than k
// separate completions. --eval <file> (M5.77) scores a candidate completer file, native or GGUF, on the held-out
// lines as `model use` would, and exits 1 below the floor or 2 if the file is missing, not a regular file, over
// 64 MiB, unreadable or not a completer.
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <iostream>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "aios/nn/bench.hpp"
#include "aios/nn/eval.hpp"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

/// The largest candidate file --eval reads (M5.77 review): far above any completer that fits
/// CommandCompleter::kCost, so only a wrong or hostile input reaches it.
constexpr std::uintmax_t kMaxCandidateBytes = std::uintmax_t{64} << 20;

/// Reads a candidate completer file: a regular file of at most kMaxCandidateBytes, read in full.
/// Anything else (missing, a directory, a FIFO or device, too big, a short or failed read) is nullopt,
/// so the caller reports it as exit 2 and never as a low score. The path is opened once, non-blocking
/// (so a FIFO swapped in for the file cannot hang the open), and the type and size checks fstat that
/// same descriptor, so the object that is checked is the object that is read (M5.77 review).
std::optional<std::vector<std::uint8_t>> read_candidate(const char* path) noexcept {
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

}  // namespace

int main(int argc, char** argv) {
    try {
        aios::nn::BenchConfig config{};
        const auto args = std::span(argv, static_cast<std::size_t>(argc)).subspan(1);
        if (!args.empty() && std::string_view(args[0]) == "--completer" && args.size() <= 2) {
            const std::string_view prefix = args.size() == 2 ? std::string_view(args[1]) : std::string_view("hist");
            auto costs = aios::nn::measure_completion_steps(prefix, 20);
            const auto q8 = aios::nn::measure_completion_steps(prefix, 20, aios::nn::CompleterWeights::Q8_0);
            costs.insert(costs.end(), q8.begin(), q8.end());  // M5.71: the Q8_0 completer the kernel serves
            std::cout << aios::nn::to_json(costs) << '\n';
            return aios::nn::all_save(costs) ? 0 : 1;
        }
        if (args.size() == 2 && std::string_view(args[0]) == "--eval") {
            // Loading or scoring that throws (say bad_alloc on a hostile file) is a load failure, exit 2,
            // never the below-floor exit 1 (M5.77 review).
            using Score = std::expected<aios::nn::EvalScore, aios::nn::ModelFileRegistration>;
            const auto file = read_candidate(args[1]);
            const Score score = [&]() noexcept -> Score {
                try {
                    if (file) {
                        return aios::nn::evaluate_completer_file(*file);
                    }
                } catch (...) {  // NOLINT(bugprone-empty-catch): reported as Malformed below
                }
                return std::unexpected(aios::nn::ModelFileRegistration::Malformed);
            }();
            if (!score) {
                std::cerr << "aios-nn-bench: " << args[1] << " is not a readable completer model file\n";
                return 2;
            }
            std::cout << aios::nn::to_json(std::vector{*score}) << '\n';
            return score->passes() ? 0 : 1;
        }
        for (const char* arg : args) {
            if (std::string_view(arg) == "--quick") {
                config.model = {.vocab = 32, .d_model = 32, .n_heads = 2, .d_ff = 32, .n_layers = 1, .max_seq = 16};
                config.prompt_tokens = 4;
                config.decode_tokens = 8;
                config.repeats = 1;
            } else if (std::string_view(arg) == "--judges") {
                const auto costs = aios::nn::measure_judge_costs(20);
                std::cout << aios::nn::to_json(costs) << '\n';
                return std::ranges::all_of(costs, [](const auto& c) { return c.within_budget(); }) ? 0 : 1;
            } else if (std::string_view(arg) == "--eval") {
                const auto scores = aios::nn::evaluate_default_models();
                std::cout << aios::nn::to_json(scores) << '\n';
                return std::ranges::all_of(scores, [](const auto& s) { return s.passes(); }) ? 0 : 1;
            } else {
                std::cerr << "usage: aios-nn-bench [--quick | --judges | --completer [prefix] | --eval [file]]\n";
                return 2;
            }
        }
        const aios::nn::BenchReport report = aios::nn::run_bench(config);
        std::cout << aios::nn::to_json(report) << '\n';
        return report.outputs_match ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "aios-nn-bench: " << e.what() << '\n';
        return 1;
    }
}
