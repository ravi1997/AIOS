// E4 Rollback: reorganise 500 objects, abort, and the store hash equals the original.

#include <string>

#include <doctest/doctest.h>

#include "aios/sim/object_store.hpp"

using namespace aios;

TEST_CASE("E4: aborting a 500-object reorganisation restores the store exactly") {
    sim::ObjectStore store;
    for (std::uint64_t i = 1; i <= 500; ++i) {
        store.put(core::ObjectId{i}, "doc-" + std::to_string(i));
    }
    const auto before = store.digest();

    auto txn = store.begin();
    for (std::uint64_t i = 1; i <= 500; ++i) {
        REQUIRE(txn.apply(core::Effect{core::Operation::Write, core::ObjectId{i},
                                       store.content().put("/archive/doc-" + std::to_string(i)),
                                       core::Reversibility::Reversible, core::kTrusted, "object.write"})
                    .has_value());
    }
    REQUIRE(txn.apply(core::Effect{core::Operation::Delete,
                                   core::ObjectId{1},
                                   {},
                                   core::Reversibility::Reversible,
                                   core::kTrusted,
                                   "object.delete"})
                .has_value());
    txn.rollback();

    CHECK(store.digest() == before);
    CHECK(store.size() == 500);
}
