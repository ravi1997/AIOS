// M5.92 review: prints fnv1a64 (model_file.hpp) of stdin as the exporter writes hashes, 0x%016xULL, so a
// ctest can check the exact kCompleterQ8SourceHash of a non-canonical file, not only that it differs.
#include <cstdint>
#include <exception>
#include <format>
#include <iostream>
#include <iterator>
#include <vector>

#include "aios/nn/model_file.hpp"

int main() {
    try {
        const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(std::cin),
                                              std::istreambuf_iterator<char>()};
        std::cout << std::format("0x{:016x}ULL\n", aios::nn::fnv1a64(bytes));
        return std::cout ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "fnv1a64_file: " << e.what() << "\n";
        return 2;
    }
}
