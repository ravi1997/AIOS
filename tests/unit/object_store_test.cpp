#include "aios/sim/object_store.hpp"

#include <string>
#include <string_view>

#include <doctest/doctest.h>

#include "aios/core/sha256.hpp"

using namespace aios;

TEST_CASE("transaction changes are invisible until commit") {
    sim::ObjectStore store;
    store.put(core::ObjectId{1}, "a");
    auto txn = store.begin();
    REQUIRE(txn.apply(core::Effect{core::Operation::Write, core::ObjectId{1}, store.content().put("b"),
                                   core::Reversibility::Reversible, core::kTrusted, "object.write"})
                .has_value());
    CHECK(store.get(core::ObjectId{1}) == "a");
    txn.commit();
    CHECK(store.get(core::ObjectId{1}) == "b");
}

TEST_CASE("invalid effects are rejected") {
    sim::ObjectStore store;
    store.put(core::ObjectId{1}, "a");
    auto txn = store.begin();
    CHECK(txn.apply(core::Effect{core::Operation::Create, core::ObjectId{1}, core::ContentRef::of("x"),
                                 core::Reversibility::Reversible, core::kTrusted, "object.create"})
              .error() == sim::ObjectStore::Txn::Error::AlreadyExists);
    CHECK(txn.apply(core::Effect{core::Operation::Delete,
                                 core::ObjectId{2},
                                 {},
                                 core::Reversibility::Reversible,
                                 core::kTrusted,
                                 "object.delete"})
              .error() == sim::ObjectStore::Txn::Error::NoSuchObject);
    CHECK(txn.apply(core::Effect{core::Operation::Export,
                                 core::ObjectId{1},
                                 {},
                                 core::Reversibility::Reversible,
                                 core::kTrusted,
                                 "data.export"})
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
    CHECK(txn.apply(core::Effect{core::Operation::Create, core::ObjectId{1}, core::ContentRef::of("x"),
                                 core::Reversibility::Reversible, core::kTrusted, "object.create"})
              .error() == sim::ObjectStore::Txn::Error::Closed);
}

namespace {
core::Effect write(sim::ObjectStore& store, std::uint64_t id, std::string_view content) {
    return core::Effect{core::Operation::Write,          core::ObjectId{id}, store.content().put(content),
                        core::Reversibility::Reversible, core::kTrusted,     "object.write"};
}
}  // namespace

TEST_CASE("M3.1a: an object's version is the SHA-256 of its content") {
    sim::ObjectStore store;
    store.put(core::ObjectId{1}, "hello");
    REQUIRE(store.version(core::ObjectId{1}).has_value());
    CHECK(*store.version(core::ObjectId{1}) == core::Sha256::hash("hello"));
    CHECK_FALSE(store.version(core::ObjectId{2}).has_value());
}

TEST_CASE("M3.1a: identical content is stored once") {
    sim::ObjectStore store;
    store.put(core::ObjectId{1}, "same");
    store.put(core::ObjectId{2}, "same");
    store.put(core::ObjectId{3}, "other");
    CHECK(store.blob_count() == 2);
    CHECK(store.version(core::ObjectId{1}) == store.version(core::ObjectId{2}));
}

TEST_CASE("M3.1a: a write makes a new version and never changes the old one") {
    sim::ObjectStore store;
    store.put(core::ObjectId{1}, "v1");
    const auto old = *store.version(core::ObjectId{1});
    auto txn = store.begin();
    REQUIRE(txn.apply(write(store, 1, "v2")).has_value());
    txn.commit();
    CHECK(store.get(core::ObjectId{1}) == "v2");
    CHECK(store.blob(old) == "v1");  // the old content is still addressable by its digest
    CHECK(store.blob(*store.version(core::ObjectId{1})) == "v2");
}

TEST_CASE("M3.1a: a rolled-back write leaves the object's version alone") {
    sim::ObjectStore store;
    store.put(core::ObjectId{1}, "v1");
    const auto before = store.version(core::ObjectId{1});
    const auto digest = store.digest();
    auto txn = store.begin();
    REQUIRE(txn.apply(write(store, 1, "v2")).has_value());
    txn.rollback();
    CHECK(store.version(core::ObjectId{1}) == before);
    CHECK(store.digest() == digest);
}

TEST_CASE("M3.1a: an unknown digest finds no blob") {
    const sim::ObjectStore store;
    CHECK_FALSE(store.blob(core::Sha256::hash("never stored")).has_value());
}

TEST_CASE("M3.1a: content written in a transaction is not stored until commit") {
    sim::ObjectStore store;
    store.put(core::ObjectId{1}, "v1");
    const auto staged = core::Sha256::hash("staged");
    {
        auto txn = store.begin();
        REQUIRE(txn.apply(write(store, 1, "staged")).has_value());
        CHECK_FALSE(store.blob(staged).has_value());  // private until commit
        CHECK(store.blob_count() == 1);
        txn.rollback();
    }
    CHECK_FALSE(store.blob(staged).has_value());  // discarded on rollback
    CHECK(store.blob_count() == 1);

    auto txn = store.begin();
    REQUIRE(txn.apply(write(store, 1, "staged")).has_value());
    txn.commit();
    CHECK(store.blob(staged) == "staged");
    CHECK(store.blob_count() == 2);
}

TEST_CASE("M1.5c2b2: a write whose content reference resolves nowhere is refused") {
    sim::ObjectStore store;
    store.put(core::ObjectId{1}, "v1");
    auto txn = store.begin();
    CHECK(txn.apply(core::Effect{core::Operation::Write, core::ObjectId{1}, core::ContentRef::of("absent"),
                                 core::Reversibility::Reversible, core::kTrusted, "object.write"})
              .error() == sim::ObjectStore::Txn::Error::MissingContent);
}

TEST_CASE("M3.2b1a: version preconditions reject stale and unexpectedly existing objects") {
    sim::ObjectStore store;
    store.put(core::ObjectId{1}, "current");
    const auto current = store.version(core::ObjectId{1});
    const auto replacement = store.content().put("replacement");

    auto stale = store.begin();
    const core::Effect stale_write{core::Operation::Write,
                                   core::ObjectId{1},
                                   replacement,
                                   core::Reversibility::Reversible,
                                   core::kTrusted,
                                   "object.write",
                                   core::VersionPrecondition::matching(core::Sha256::hash("old"))};
    CHECK(stale.apply(stale_write).error() == sim::ObjectStore::Txn::Error::VersionConflict);
    stale.rollback();
    CHECK(store.version(core::ObjectId{1}) == current);

    auto malformed = store.begin();
    auto malformed_write = stale_write;
    malformed_write.expected_version.required = false;
    CHECK(malformed.apply(malformed_write).error() == sim::ObjectStore::Txn::Error::VersionConflict);
    malformed.rollback();
    CHECK(store.version(core::ObjectId{1}) == current);

    auto occupied = store.begin();
    const core::Effect create{core::Operation::Create,
                              core::ObjectId{1},
                              replacement,
                              core::Reversibility::Reversible,
                              core::kTrusted,
                              "object.create",
                              core::VersionPrecondition::missing()};
    CHECK(occupied.apply(create).error() == sim::ObjectStore::Txn::Error::VersionConflict);
    occupied.rollback();
    CHECK(store.version(core::ObjectId{1}) == current);
}
