#include "aios/core/cap_table.hpp"

#include <optional>
#include <type_traits>

#include <doctest/doctest.h>

using namespace aios::core;

namespace {
constexpr PrincipalId kAlice{1};
constexpr ObjectId kDoc{10};
}  // namespace

TEST_CASE("minted roots are live and trace to their principal") {
    CapTable t;
    auto cap = t.mint_root(kAlice, kDoc, Rights::Read | Rights::Write);
    REQUIRE(cap.has_value());
    CHECK(cap->id.v != 0);
    CHECK(t.live(*cap));
    CHECK(t.root_of(*cap) == kAlice);
}

TEST_CASE("forged or altered capabilities are not live") {
    CapTable t;
    auto cap = *t.mint_root(kAlice, kDoc, Rights::Read);
    Cap widened = cap;
    widened.rights = Rights::Read | Rights::Write;
    CHECK_FALSE(t.live(widened));

    Cap retargeted = cap;
    retargeted.target = ObjectId{11};
    CHECK_FALSE(t.live(retargeted));

    CHECK_FALSE(t.live(Cap{CapId{77}, kDoc, Rights::Read, kAlice}));  // never minted
    CHECK_FALSE(t.live(Cap{CapId{0}, kDoc, Rights::Read, kAlice}));
}

TEST_CASE("derivation attenuates and needs the Delegate right") {
    CapTable t;
    auto no_delegate = *t.mint_root(kAlice, kDoc, Rights::Read | Rights::Write);
    CHECK_FALSE(t.derive(no_delegate, Rights::Read).has_value());

    auto parent = *t.mint_root(kAlice, kDoc, Rights::Read | Rights::Write | Rights::Delegate);
    auto child = t.derive(parent, Rights::Read);
    REQUIRE(child.has_value());
    CHECK(child->rights == Rights::Read);
    CHECK(child->target == kDoc);
    CHECK(t.root_of(*child) == kAlice);
    CHECK_FALSE(t.derive(parent, Rights::Read | Rights::Send).has_value());  // cannot amplify
}

TEST_CASE("revoking a capability revokes everything derived from it") {
    CapTable t;
    const Rights all = Rights::Read | Rights::Write | Rights::Delegate;
    auto root = *t.mint_root(kAlice, kDoc, all);
    auto mid = *t.derive(root, all);
    auto leaf = *t.derive(mid, Rights::Read);
    auto sibling = *t.derive(root, Rights::Read);

    t.revoke(mid.id);
    CHECK(t.live(root));
    CHECK_FALSE(t.live(mid));
    CHECK_FALSE(t.live(leaf));
    CHECK(t.live(sibling));
    CHECK_FALSE(t.derive(mid, Rights::Read).has_value());

    t.revoke(root.id);
    CHECK_FALSE(t.live(sibling));
}

TEST_CASE("the table has a fixed capacity") {
    CapTable t;
    for (std::size_t i = 0; i < CapTable::kCapacity; ++i) {
        REQUIRE(t.mint_root(kAlice, kDoc, Rights::Read).has_value());
    }
    CHECK_FALSE(t.mint_root(kAlice, kDoc, Rights::Read).has_value());
}

TEST_CASE("a counterfeit copying an occupied entry's fields is not live") {
    CapTable t;
    const auto cap = *t.mint_root(kAlice, kDoc, Rights::Read);
    // Same id, target, rights and root as the minted entry, but not issued by the table.
    CHECK_FALSE(t.live(Cap{cap.id, cap.target, cap.rights, cap.delegated_by}));
}

TEST_CASE("a capability minted by one table is not live in another") {
    CapTable a;
    CapTable b;
    const auto in_a = *a.mint_root(kAlice, kDoc, Rights::Read);
    (void)b.mint_root(kAlice, kDoc, Rights::Read);  // same slot, same fields
    CHECK(a.live(in_a));
    CHECK_FALSE(b.live(in_a));
}

TEST_CASE("M1.8: a revoked slot is reused and its stale handle stays dead") {
    CapTable t;
    std::optional<Cap> first;
    for (std::size_t i = 0; i < CapTable::kCapacity; ++i) {
        const auto c = t.mint_root(kAlice, kDoc, Rights::Read);
        REQUIRE(c.has_value());
        if (i == 0) {
            first = c;
        }
    }
    CHECK(t.available() == 0);
    CHECK_FALSE(t.mint_root(kAlice, kDoc, Rights::Read).has_value());
    t.revoke(first->id);
    CHECK(t.available() == 1);
    const auto reused = t.mint_root(kAlice, kDoc, Rights::Read);
    REQUIRE(reused.has_value());
    CHECK(reused->id != first->id);  // same slot, new generation
    CHECK(t.live(*reused));
    CHECK_FALSE(t.live(*first));
    CHECK_FALSE(t.holder_of(*first).has_value());
    t.revoke(first->id);  // a stale handle cannot revoke the slot's new occupant
    CHECK(t.live(*reused));
}

TEST_CASE("M1.8: reusing an ancestor's slot never revives its descendants") {
    CapTable t;
    const Rights all = Rights::Read | Rights::Delegate;
    const auto root = *t.mint_root(kAlice, kDoc, all);
    const auto child = *t.derive(root, all);
    const auto grandchild = *t.derive(child, Rights::Read);
    t.revoke(root.id);
    CHECK(t.available() == CapTable::kCapacity);  // the whole subtree is free again
    // Refill every slot, so the old root's and child's slots are certainly reused.
    for (std::size_t i = 0; i < CapTable::kCapacity; ++i) {
        REQUIRE(t.mint_root(kAlice, kDoc, all).has_value());
    }
    CHECK_FALSE(t.live(child));
    CHECK_FALSE(t.live(grandchild));
    CHECK_FALSE(t.derive(child, Rights::Read).has_value());
}

TEST_CASE("M1.8: revoking twice frees a slot once") {
    CapTable t;
    const auto a = *t.mint_root(kAlice, kDoc, Rights::Read);
    t.revoke(a.id);
    t.revoke(a.id);
    CHECK(t.available() == CapTable::kCapacity);
    const auto b = *t.mint_root(kAlice, kDoc, Rights::Read);
    const auto c = *t.mint_root(kAlice, kDoc, Rights::Read);
    CHECK(b.id != c.id);
    CHECK(t.live(b));
    CHECK(t.live(c));
}

// Copying or moving the table would let a saved copy undo a revocation.
static_assert(!std::is_copy_constructible_v<CapTable>);
static_assert(!std::is_copy_assignable_v<CapTable>);
static_assert(!std::is_move_constructible_v<CapTable>);
static_assert(!std::is_move_assignable_v<CapTable>);

TEST_CASE("M8.1c: a root is held by its principal; a child is held by whoever it was derived for") {
    CapTable t;
    const auto root = *t.mint_root(kAlice, kDoc, Rights::Read | Rights::Delegate);
    CHECK(root.holder == kAlice);
    const auto same = *t.derive(root, Rights::Read);
    CHECK(same.holder == kAlice);  // by default the holder does not change
    const PrincipalId agent{1ULL << 32U};
    const auto given = *t.derive(root, Rights::Read, agent);
    CHECK(given.holder == agent);
    CHECK(given.delegated_by == kAlice);  // authority still traces to the root
    CHECK(t.live(given));
    Cap forged = given;
    forged.holder = kAlice;  // changing the holder makes it a counterfeit
    CHECK_FALSE(t.live(forged));
}

TEST_CASE("M8.1c: the table, not the presented Cap, vouches for who holds it") {
    CapTable t;
    const auto root = *t.mint_root(kAlice, kDoc, Rights::Read | Rights::Delegate);
    const PrincipalId agent{1ULL << 32U};
    const auto given = *t.derive(root, Rights::Read, agent);
    CHECK(t.holder_of(given) == agent);
    Cap forged = given;
    forged.holder = kAlice;
    CHECK_FALSE(t.holder_of(forged).has_value());  // a counterfeit names no one
    t.revoke(root.id);
    CHECK(t.holder_of(given) == agent);  // revocation ends authority, not attribution
    CapTable other;
    CHECK_FALSE(other.holder_of(given).has_value());
}
