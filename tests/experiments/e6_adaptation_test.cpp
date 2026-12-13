// E6 Adaptation: a learned tunable beats its default on the declared metric and never leaves bounds.
//
// The tunable is a classifier's decision threshold, metric "accuracy". Positives score in [0.3, 1),
// negatives in [0, 0.3), so the default 0.5 misses every positive below 0.5. The threshold is learned
// by grid search on a training set, shadowed on a separate held-out set, and adopted only through
// the Governor. Everything is seeded, so the run replays exactly.

#include <cstdint>
#include <span>
#include <vector>

#include <doctest/doctest.h>

#include "aios/nn/shadow.hpp"

using namespace aios;

namespace {

struct Example {
    float score;
    bool positive;
};

std::vector<Example> make_set(std::uint64_t seed, std::size_t n) {
    std::vector<Example> out;
    std::uint64_t x = seed;
    for (std::size_t i = 0; i < n; ++i) {
        x = (x * 6364136223846793005ULL) + 1442695040888963407ULL;                     // 64-bit LCG
        const float u = static_cast<float>(x >> 40U) / static_cast<float>(1U << 24U);  // [0, 1)
        const bool pos = (i % 2) == 0;
        out.push_back({pos ? 0.3F + (0.7F * u) : 0.3F * u, pos});
    }
    return out;
}

double accuracy(float threshold, const Example& e) {
    return (e.score >= threshold) == e.positive ? 1.0 : 0.0;
}

double mean_accuracy(float threshold, std::span<const Example> set) {
    double sum = 0.0;
    for (const auto& e : set) {
        sum += accuracy(threshold, e);
    }
    return sum / static_cast<double>(set.size());
}

}  // namespace

TEST_CASE("E6: a learned threshold beats the default on held-out data and stays in bounds") {
    const auto train = make_set(1, 400);
    const auto held_out = make_set(2, 400);

    const core::ContractRegistry contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::AuditLog log;
    core::Governor gov{core::Policy{}, contracts, table, log};
    constexpr core::ObjectId kThreshold{100};
    core::ContentStore content;
    nn::GovernedTunable<float> threshold{nn::Tunable<float>{"intent.threshold", 0.05F, 0.95F, 0.5F, "accuracy"},
                                         kThreshold, content};

    const auto learned =
        nn::grid_search<float, Example>(threshold.tunable(), std::span<const Example>(train), accuracy, 90);
    REQUIRE(learned.has_value());
    CHECK(*learned >= threshold.tunable().lo());
    CHECK(*learned <= threshold.tunable().hi());

    auto shadow = nn::Shadow<float, Example>::start(threshold, *learned, accuracy);
    REQUIRE(shadow.has_value());
    for (const auto& e : held_out) {
        REQUIRE(shadow->observe(e).has_value());
    }
    CHECK(threshold.tunable().value() == 0.5F);  // shadowing changed nothing

    auto proposal = shadow->propose(100, 0.01, core::StepId{1}, core::JudgeId{6}, core::Budget{10, 0, 0});
    REQUIRE(proposal.has_value());
    core::CapSet caps;
    const auto cap = table.mint_root(core::PrincipalId{1}, kThreshold, core::Rights::Write);
    REQUIRE(cap.has_value());
    caps.add(*cap);  // NOLINT(bugprone-unchecked-optional-access): checked by REQUIRE above
    auto auth = gov.authorize(*proposal, caps, core::Budget{1'000'000, 1'000'000, 1'000'000});
    REQUIRE(auth.has_value());
    REQUIRE(threshold.commit(gov, *auth, nn::ChangeMeta{}).has_value());

    const double before = mean_accuracy(0.5F, held_out);
    const double after = mean_accuracy(threshold.tunable().value(), held_out);
    MESSAGE("E6 threshold " << threshold.tunable().value() << ": held-out accuracy " << before << " -> " << after);
    CHECK(after > before);
    CHECK(after >= 0.99);
    CHECK(threshold.tunable().value() >= 0.05F);
    CHECK(threshold.tunable().value() <= 0.95F);
    CHECK(log.entries().size() == 1);  // the one adoption is audited
}

TEST_CASE("E6: a metric that pushes past the bounds still ends inside them") {
    core::ContentStore content;
    const nn::GovernedTunable<float> threshold{nn::Tunable<float>{"intent.threshold", 0.05F, 0.95F, 0.5F, "accuracy"},
                                               core::ObjectId{100}, content};
    const auto train = make_set(3, 50);
    // Rewards smaller thresholds without limit: the optimum lies below lo.
    const auto learned = nn::grid_search<float, Example>(
        threshold.tunable(), std::span<const Example>(train),
        [](float v, const Example&) { return -static_cast<double>(v); }, 90);
    REQUIRE(learned.has_value());
    CHECK(*learned == 0.05F);
    // And a candidate chosen outside the bounds is refused before it is even shadowed.
    CHECK(nn::Shadow<float, Example>::start(threshold, 0.0F, accuracy).error() ==
          nn::ShadowError::CandidateOutOfBounds);
}
