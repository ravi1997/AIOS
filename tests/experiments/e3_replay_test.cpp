// E3 Replay: a recorded run replays to an identical audit-log hash.
// TODO(open-question-6): stochastic judges (model inference) must record seed + model hash;
// whether bit-exact floating point is required across backends is undecided.

#include <cstdint>
#include <random>

#include <doctest/doctest.h>

#include "aios/core/governor.hpp"
#include "aios/sim/event_queue.hpp"

using namespace aios;

namespace {

core::Digest run_scenario(std::uint64_t seed) {
    std::mt19937_64 rng{seed};
    sim::EventQueue events;
    core::AuditLog log;
    log.set_clock([&events] { return events.now(); });
    const auto contracts = core::ContractRegistry::builtin();
    core::CapTable table;
    core::Governor governor{core::Policy{}, contracts, table, log};
    core::CapSet caps;
    caps.add(*table.mint_root(core::PrincipalId{1}, core::ObjectId{1}, core::Rights::Write));

    for (std::uint64_t i = 0; i < 200; ++i) {
        events.schedule_at(rng() % 1000, [&, i] {
            core::StepSpec spec{core::StepId{i},
                                "s",
                                {core::Effect{core::Operation::Write,
                                              core::ObjectId{1 + i % 2},
                                              {},
                                              core::Reversibility::Reversible,
                                              core::kTrusted,
                                              "object.write"}},
                                {}};
            (void)governor.authorize(core::Proposal<core::StepSpec>{spec, {}, {}, {}, {}, {}}, caps,
                                     core::Budget{1'000'000, 0, 0});
        });
    }
    events.run();
    return log.head();
}

}  // namespace

TEST_CASE("E3: same seed, same audit hash") {
    CHECK(run_scenario(42) == run_scenario(42));
    CHECK(run_scenario(42) != run_scenario(43));
}

TEST_CASE("E3: records carry the virtual time of the decision") {
    sim::EventQueue events;
    core::AuditLog log;
    log.set_clock([&events] { return events.now(); });
    events.schedule_at(42, [&] {
        core::AuditRecord r;
        (void)log.append(r);
    });
    events.run();
    REQUIRE(log.entries().size() == 1);
    CHECK(log.entries()[0].at == 42);
}
