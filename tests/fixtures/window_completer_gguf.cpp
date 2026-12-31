// M5.87: writes the default completer's GGUF Q8_0 file to stdout with its window grown to argv[1] positions.
// The new position-embedding rows copy the last trained one; the held-out lines never reach them (they end
// before the window's last position, M5.86), so the file still passes the floor.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <span>
#include <vector>

#include "aios/nn/command_completer.hpp"
#include "aios/nn/gguf.hpp"
#include "aios/nn/model_file.hpp"
#include "aios/nn/transformer.hpp"

namespace {

std::uint64_t read_u64(const std::vector<std::uint8_t>& b, std::size_t at) {
    std::uint64_t v = 0;
    std::memcpy(&v, b.data() + at, sizeof v);  // little-endian host, as the file
    return v;
}

void write_u64(std::vector<std::uint8_t>& b, std::size_t at, std::uint64_t v) {
    std::memcpy(b.data() + at, &v, sizeof v);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::span<char*> args(argv, static_cast<std::size_t>(argc));
        if (args.size() != 2) {
            std::cerr << "usage: window_completer_gguf <max_seq>\n";
            return 2;
        }
        const auto window = static_cast<std::uint64_t>(std::strtoull(args[1], nullptr, 10));
        const auto c = aios::nn::CommandCompleter::train_default();
        std::vector<std::uint8_t> file = aios::nn::save_model(c.model());
        // Native file (model_file.hpp): magic 8 | version 4 | kind 4 | vocab, d_model, n_heads, d_ff,
        // n_layers, max_seq (u64) | u32 count | tensors (u32 rank, u64 dims, floats) | u64 hash.
        constexpr std::size_t kConfig = 16;
        const std::uint64_t vocab = read_u64(file, kConfig);
        const std::uint64_t d_model = read_u64(file, kConfig + 8);
        const std::uint64_t old_window = read_u64(file, kConfig + 40);
        if (window <= old_window) {
            std::cerr << "window_completer_gguf: the window only grows\n";
            return 2;
        }
        write_u64(file, kConfig + 40, window);
        const std::size_t tok = kConfig + 48 + 4;                      // the token embedding [vocab, d_model]
        const std::size_t pos = tok + 4 + 16 + (vocab * d_model * 4);  // the position embedding [max_seq, d_model]
        write_u64(file, pos + 4, window);
        const std::size_t rows_end = pos + 4 + 16 + (old_window * d_model * 4);
        const std::vector<std::uint8_t> last(file.begin() + static_cast<std::ptrdiff_t>(rows_end - (d_model * 4)),
                                             file.begin() + static_cast<std::ptrdiff_t>(rows_end));
        for (std::uint64_t r = old_window; r < window; ++r) {
            file.insert(file.begin() + static_cast<std::ptrdiff_t>(rows_end), last.begin(), last.end());
        }
        file.resize(file.size() - 8);
        const std::uint64_t hash = aios::nn::fnv1a64(file);
        file.resize(file.size() + 8);
        write_u64(file, file.size() - 8, hash);
        const auto grown = aios::nn::load_model(file);
        if (!grown || grown->config().max_seq != window) {
            std::cerr << "window_completer_gguf: the grown model does not load\n";
            return 2;
        }
        const std::vector<std::uint8_t> gguf = aios::nn::save_gguf(*grown, aios::nn::GgufWeights::Q8_0);
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): ostream writes chars
        std::cout.write(reinterpret_cast<const char*>(gguf.data()), static_cast<std::streamsize>(gguf.size()));
        std::cout.flush();
        return std::cout ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "window_completer_gguf: " << e.what() << "\n";
        return 2;
    }
}
