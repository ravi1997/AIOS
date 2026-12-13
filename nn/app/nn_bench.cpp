// aios-nn-bench: prints one JSON report of inference tokens per second (roadmap M5.22c).
// Usage: aios-nn-bench [--quick | --judges]. Exits 1 if the backends' outputs differ, or with --judges
// (roadmap M5.27) if any judge's worst observed judgment exceeds its declared kCost.cpu_ns.
#include <algorithm>
#include <exception>
#include <iostream>
#include <span>
#include <string_view>

#include "aios/nn/bench.hpp"

int main(int argc, char** argv) {
    try {
        aios::nn::BenchConfig config{};
        for (const char* arg : std::span(argv, static_cast<std::size_t>(argc)).subspan(1)) {
            if (std::string_view(arg) == "--quick") {
                config.model = {.vocab = 32, .d_model = 32, .n_heads = 2, .d_ff = 32, .n_layers = 1, .max_seq = 16};
                config.prompt_tokens = 4;
                config.decode_tokens = 8;
                config.repeats = 1;
            } else if (std::string_view(arg) == "--judges") {
                const auto costs = aios::nn::measure_judge_costs(20);
                std::cout << aios::nn::to_json(costs) << '\n';
                return std::ranges::all_of(costs, [](const auto& c) { return c.within_budget(); }) ? 0 : 1;
            } else {
                std::cerr << "usage: aios-nn-bench [--quick | --judges]\n";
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
