#include "aios/sim/object_store.hpp"

#include <doctest/doctest.h>

using namespace aios;

TEST_CASE("transaction changes are invisible until commit") {
    sim::ObjectStore store;
    store.put(core::ObjectId{1}, "a");
    auto txn = store.begin();
    REQUIRE(txn.apply(core::Effect{core::Operation::Write, core::ObjectId{1}, "b", core::Reversibility::Reversible,
                                   core::kTrusted, "object.write"})
                .has_value());
    CHECK(store.get(core::ObjectId{1}) == "a");
    txn.commit();
    CHECK(store.get(core::ObjectId{1}) == "b");
}

TEST_CASE("invalid effects are rejected") {
    sim::ObjectStore store;
    store.put(core::ObjectId{1}, "a");
    auto txn = store.begin();
    CHECK(txn.apply(core::Effect{core::Operation::Create, core::ObjectId{1}, "x", core::Reversibility::Reversible,
                                 core::kTrusted, "object.create"})
              .error() == sim::ObjectStore::Txn::Error::AlreadyExists);
    CHECK(txn.apply(core::Effect{core::Operation::Delete, core::ObjectId{2}, "", core::Reversibility::Reversible,
                                 core::kTrusted, "object.delete"})
              .error() == sim::ObjectStore::Txn::Error::NoSuchObject);
    CHECK(txn.apply(core::Effect{core::Operation::Export, core::ObjectId{1}, "", core::Reversibility::Reversible,
                                 core::kTrusted, "data.export"})
              .error() == sim::ObjectStore::Txn::Error::NotLocal);
}

TEST_CASE("digest depends on content") {
    sim::ObjectStore a;
    sim::ObjectStore b;
    a.put(core::ObjectId{1}, "x");
    b.put(core::ObjectId{1}, "y");
    CHECK(a.digest() != b.digest());
}

TEST_CASE("a rolled-back transaction rejects further effects") {
    sim::ObjectStore store;
    auto txn = store.begin();
    txn.rollback();
    CHECK_FALSE(txn.open());
    CHECK(txn.apply(core::Effect{core::Operation::Create, core::ObjectId{1}, "x", core::Reversibility::Reversible,
                                 core::kTrusted, "object.create"})
              .error() == sim::ObjectStore::Txn::Error::Closed);
}
