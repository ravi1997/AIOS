// aios-nn-bench: prints one JSON report of inference tokens per second (roadmap M5.22c).
// Usage: aios-nn-bench [--quick | --judges | --intent | --completer [prefix] | --eval [file] | --all]. Exits 1 if the
// backends' outputs differ, with
// --judges (roadmap M5.27) if any judge's worst observed judgment exceeds its declared kCost.cpu_ns, or with --eval
// (M5.39) if a default model scores below its pinned held-out floor. --completer (M5.59) prints the model
// steps and time of complete and complete_k (k = 1..3) for the baked completer on `prefix` (default "hist",
// M5.65), for the F32 and the Q8_0 weights (M5.71), beside the hosted completer's time (engine "hosted", M5.84),
// with each engine's working memory in bytes (memory_bytes, M5.88); the hosted rows run on the reference backend
// and, when the CPU has it, on AVX2 (backend, M5.93), exiting 1 if the two answer differently,
// and exits 1 if complete_k(k) ever takes more steps than k separate completions. A second JSON line
// (M5.111) scores and times the hosted completer and the kernel completer service on the held-out lines,
// exiting 1 if either is below the completer floor.
// --intent (M5.96) prints the intent classifier's and slot tagger's held-out scores beside the time of each
// held-out input (worst and total, fastest of 20), and exits 1 if either is below its floor.
// --eval <file> (M5.77) scores a candidate completer file, native or GGUF, on the held-out
// lines as `model use` would, and exits 1 below the floor or 2 if the file is missing, not a regular file, over
// 64 MiB, unreadable or not a completer. A second JSON line (M5.91) times the candidate on the --completer
// workloads for "hist" beside the hosted default (engine "candidate" vs "hosted"), so a slower replacement
// is visible; it is {"completions":[]} when the candidate refuses that prefix. Timing never changes the exit code.
// --all (M5.115) prints the --eval, --intent and --completer lines in one run and exits 1 if any of them would.
// Every JSON line ends with a "cpu" member naming the CPUID brand string it was measured on (M5.114).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "aios/nn/bench.hpp"
#include "aios/nn/eval.hpp"
#include "read_candidate.hpp"
namespace {

using aios::nn::app::read_candidate;

/// The CPU every report line names (M5.114).
const std::string& cpu() {
    static const std::string brand = aios::nn::cpu_brand();
    return brand;
}

/// Prints one JSON report line naming the CPU it was measured on (M5.114).
void emit(const std::string& json) {
    std::cout << aios::nn::with_cpu(json, cpu()) << '\n';
}

/// --eval (M5.39): the default judges' held-out scores; 1 if any is below its floor.
int default_eval() {
    const auto scores = aios::nn::evaluate_default_models();
    emit(aios::nn::to_json(scores));
    return std::ranges::all_of(scores, [](const auto& s) { return s.passes(); }) ? 0 : 1;
}

/// --intent (M5.96): held-out scores and per-input times; 1 if any is below its floor.
int intent() {
    const auto costs = aios::nn::measure_intent_eval(20);
    emit(aios::nn::to_json(costs));
    return std::ranges::all_of(costs, [](const auto& c) { return c.score.passes(); }) ? 0 : 1;
}

/// --completer [prefix] (M5.59): step counts and times, then the held-out scores (M5.111).
int completer(std::string_view prefix) {
    auto costs = aios::nn::measure_completion_steps(prefix, 20);
    const auto q8 = aios::nn::measure_completion_steps(prefix, 20, aios::nn::CompleterWeights::Q8_0);
    costs.insert(costs.end(), q8.begin(), q8.end());  // M5.71: the Q8_0 completer the kernel serves
    for (const auto w : {aios::nn::CompleterWeights::F32, aios::nn::CompleterWeights::Q8_0}) {
        const auto hosted = aios::nn::measure_hosted_backends(prefix, 20, w);  // M5.84, both backends M5.93
        costs.insert(costs.end(), hosted.begin(), hosted.end());
    }
    emit(aios::nn::to_json(costs));
    const auto eval = aios::nn::measure_completer_eval(5);
    emit(aios::nn::to_json(eval, "completer_eval"));
    const bool passes = std::ranges::all_of(eval, [](const auto& c) { return c.score.passes(); });
    return aios::nn::all_save(costs) && passes ? 0 : 1;
}

/// Runs one --all report (M5.115 review): a report that throws prints its error and counts as a failure (1),
/// and the reports after it still run.
template <typename Report>
int guarded(std::string_view flag, Report report) {
    try {
        return report();
    } catch (const std::exception& e) {
        std::cerr << "aios-nn-bench: " << flag << ": " << e.what() << '\n';
    }
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        aios::nn::BenchConfig config{};
        const auto args = std::span(argv, static_cast<std::size_t>(argc)).subspan(1);
        if (!args.empty() && std::string_view(args[0]) == "--completer" && args.size() <= 2) {
            return completer(args.size() == 2 ? std::string_view(args[1]) : std::string_view("hist"));
        }
        if (args.size() == 1 && std::string_view(args[0]) == "--all") {
            // M5.115: every scored report in one run; each still runs when an earlier one fails.
            const int eval = guarded("--eval", default_eval);
            const int intent_rc = guarded("--intent", intent);
            const int completer_rc = guarded("--completer", [] { return completer("hist"); });
            return std::max({eval, intent_rc, completer_rc});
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
            emit(aios::nn::to_json(std::vector{*score}));
            // Optional timing never changes the score's verdict (M5.91 review): it cannot throw.
            const std::string timing = file ? aios::nn::candidate_timing_json(*file, "hist", 20) : std::string{};
            if (timing.empty()) {
                std::cerr << "aios-nn-bench: candidate timing unavailable\n";
            } else {
                // Optional, like the timing itself (M5.114 review): a line that cannot name the CPU is
                // printed plain, never turned into an error exit.
                const std::string line = aios::nn::try_with_cpu(timing, cpu());
                std::cout << (line.empty() ? timing : line) << '\n';
            }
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
                emit(aios::nn::to_json(costs));
                return std::ranges::all_of(costs, [](const auto& c) { return c.within_budget(); }) ? 0 : 1;
            } else if (std::string_view(arg) == "--intent") {
                return intent();
            } else if (std::string_view(arg) == "--eval") {
                return default_eval();
            } else {
                std::cerr << "usage: aios-nn-bench [--quick | --judges | --intent | --completer [prefix] | --eval "
                             "[file] | --all]\n";
                return 2;
            }
        }
        const aios::nn::BenchReport report = aios::nn::run_bench(config);
        emit(aios::nn::to_json(report));
        return report.outputs_match ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "aios-nn-bench: " << e.what() << '\n';
        return 1;
    }
}
