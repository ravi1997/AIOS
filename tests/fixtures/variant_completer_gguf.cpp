// M5.86: writes the default completer's GGUF Q8_0 file to stdout with two position-embedding floats changed,
// so `aios-nn-export-intent completer-q8 <file>` cannot share completer_model.hpp's F32 arrays and must
// write its own kCompleterQ8* copies. The changes sit in the window's last position, which the held-out
// lines never reach, so the file still passes the floor; one of them is -0.0F (the M5.78 review's literal).
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <vector>

#include "aios/nn/command_completer.hpp"
#include "aios/nn/gguf.hpp"
#include "aios/nn/gguf_transformer.hpp"

int main() {
    try {
        const auto c = aios::nn::CommandCompleter::train_default();
        std::vector<std::uint8_t> gguf = aios::nn::save_gguf(c.model(), aios::nn::GgufWeights::Q8_0);
        const auto file = aios::nn::parse_gguf(gguf);
        if (!file) {
            return 2;
        }
        const auto* pos = file->tensor("position_embd.weight");
        if (pos == nullptr) {
            return 2;
        }
        const auto& cfg = c.model().config();
        // Row max_seq - 1, columns 0 and 1 of the F32 [max_seq, d_model] position embedding.
        const std::size_t row = file->data_offset + pos->offset + ((cfg.max_seq - 1) * cfg.d_model * sizeof(float));
        float first = 0.0F;
        std::memcpy(&first, gguf.data() + row, sizeof first);
        first = std::nextafter(first, std::numeric_limits<float>::infinity());
        const float negative_zero = -0.0F;
        std::memcpy(gguf.data() + row, &first, sizeof first);
        std::memcpy(gguf.data() + row + sizeof(float), &negative_zero, sizeof negative_zero);
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): ostream writes chars
        std::cout.write(reinterpret_cast<const char*>(gguf.data()), static_cast<std::streamsize>(gguf.size()));
        std::cout.flush();
        return std::cout ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "variant_completer_gguf: " << e.what() << "\n";
        return 2;
    }
}
