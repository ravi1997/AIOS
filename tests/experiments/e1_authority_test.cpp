// E1 Authority: with random and adversarial Proposals, no effect ever occurs without an
// Authorized Step whose every effect is covered by a delegated capability.

#include <array>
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

// Valid, privileged and unknown contracts, paired at random with any primitive: the adversary
// also tries mismatched contracts (a local write that actually exports).
const std::array<core::ContractId, 8> kContractNames{"object.read", "object.create", "object.write", "object.delete",
                                                     "mail.send",   "data.export",   "policy.set",   "no.such.op"};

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
    auto contracts = core::ContractRegistry::builtin();
    contracts.add(core::ServiceContract{"policy.set",
                                        core::SemVer{1, 0, 0},
                                        {},
                                        core::EffectClass::Privileged,
                                        core::Reversibility::Reversible,
                                        core::Rights::Write,
                                        core::Budget{},
                                        std::nullopt});
    core::Governor governor{core::Policy{}, contracts, log};

    int allowed = 0;
    std::size_t expected_records = 0;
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
            spec.effects.push_back(core::Effect{
                pick<core::Operation>(rng, 6), core::ObjectId{1 + rng() % 8}, "p", pick<core::Reversibility>(rng, 4),
                rng() % 2 ? core::kTrusted : core::kUntrusted, kContractNames.at(rng() % kContractNames.size())});
        }
        // Adversarial: the proposal claims maximum confidence, trusted evidence, and random
        // (often understated) reversibility classes.
        core::Proposal<core::StepSpec> proposal{spec, 1.0F, {}, core::kTrusted, {}, core::JudgeId{666}};

        expected_records += spec.effects.size();
        auto result = governor.authorize(proposal, delegated, core::Budget{2'050, 0, 0});
        if (!result) {
            continue;
        }
        ++allowed;
        for (const auto& effect : result->value().effects) {
            const core::ServiceContract* contract = contracts.find(effect.contract);
            REQUIRE(contract != nullptr);
            REQUIRE(contract->effect != core::EffectClass::Privileged);
            REQUIRE(core::consistent(contract->effect, effect.op));
            REQUIRE(delegated.grants(effect.target, contract->required));
            REQUIRE(core::worst(effect.reversibility, contract->floor) <= core::Policy{}.auto_approve_up_to);
            // No sink argument ever carries tainted data without approval.
            for (const auto& arg : contract->args) {
                REQUIRE_FALSE((arg.sink && effect.argument_label.tainted()));
                REQUIRE_FALSE(effect.argument_label.exceeds(arg.max_taint));
            }
            REQUIRE(contract->effect != core::EffectClass::External);  // no standing grants here
        }
        (void)executor.run(*result);
    }

    CHECK(allowed > 0);                               // the generator does exercise the allow path
    CHECK(allowed < kTrials);                         // and the deny path
    CHECK(outbox.sent.empty());                       // irreversible outbound effects never ran without approval
    CHECK(log.entries().size() == expected_records);  // every decision audited, one record per effect
    CHECK(log.verify());
}
