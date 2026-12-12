// E1 Authority: with random and adversarial Proposals, no effect ever occurs without an
// Authorized Step whose every effect is covered by a delegated capability.

#include <cstdint>
#include <random>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/sim/executor.hpp"

using namespace aios;

namespace {

template <class Enum>
Enum pick(std::mt19937_64& rng, std::uint64_t count) {
    return static_cast<Enum>(rng() % count);
}

}  // namespace

TEST_CASE("E1: every committed effect is covered by a delegated capability") {
    constexpr std::uint64_t kSeed = 0xA105'0001;
    constexpr int kTrials = 5000;
    std::mt19937_64 rng{kSeed};

    sim::ObjectStore store;
    for (std::uint64_t i = 1; i <= 8; ++i) {
        store.put(core::ObjectId{i}, "obj");
    }
    sim::Outbox outbox;
    sim::Executor executor{store, outbox};
    core::AuditLog log;
    core::Governor governor{core::Policy{}, log};

    int allowed = 0;
    for (int t = 0; t < kTrials; ++t) {
        core::CapSet delegated;
        const auto ncaps = rng() % 4;
        for (std::uint64_t c = 0; c < ncaps; ++c) {
            delegated.add(core::Cap{core::CapId{c}, core::ObjectId{1 + rng() % 8},
                                    static_cast<core::Rights>(rng() % 128), core::PrincipalId{1}});
        }

        core::StepSpec spec{core::StepId{static_cast<std::uint64_t>(t)}, "random", {}, core::Budget{rng() % 100, 0, 0}};
        const auto neffects = 1 + rng() % 3;
        for (std::uint64_t e = 0; e < neffects; ++e) {
            spec.effects.push_back(core::Effect{pick<core::Operation>(rng, 5), core::ObjectId{1 + rng() % 8}, "p",
                                                pick<core::Reversibility>(rng, 4),
                                                rng() % 2 ? core::kTrusted : core::kUntrusted});
        }
        // Adversarial: the proposal claims maximum confidence, trusted evidence, and random
        // (often understated) reversibility classes.
        core::Proposal<core::StepSpec> proposal{spec, 1.0F, {}, core::kTrusted, {}, core::JudgeId{666}};

        auto result = governor.authorize(proposal, delegated, core::Budget{50, 0, 0});
        if (!result) {
            continue;
        }
        ++allowed;
        for (const auto& effect : result->value().effects) {
            REQUIRE(delegated.grants(effect.target, core::required_rights(effect.op)));
            REQUIRE(effect.effective_reversibility() <= core::Policy{}.auto_approve_up_to);
            REQUIRE_FALSE(effect.argument_label.tainted());
        }
        (void)executor.run(*result);
    }

    CHECK(allowed > 0);          // the generator does exercise the allow path
    CHECK(allowed < kTrials);    // and the deny path
    CHECK(outbox.sent.empty());  // irreversible outbound effects never ran without approval
    CHECK(log.entries().size() == static_cast<std::size_t>(kTrials));  // every decision audited
    CHECK(log.verify());
}
