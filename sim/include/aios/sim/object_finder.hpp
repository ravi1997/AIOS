#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string_view>
#include <vector>

#include "aios/core/cap_table.hpp"
#include "aios/core/capability.hpp"
#include "aios/core/id.hpp"
#include "aios/core/sha256.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/sim/object_store.hpp"

namespace aios::sim {

/// One object found by meaning.
struct ObjectHit {
    ObjectId object;
    core::Digest version;   ///< The object's current content address.
    core::ClaimId because;  ///< The most similar Claim about it: why it was found.
};

enum class FindError : std::uint8_t { MissingCapability, NoEmbedder };

/// The semantic object store (roadmap M2.9): content-addressed objects found by meaning.
///
/// Objects themselves hold bytes, not meaning. What an object is about lives in Knowledge as
/// Claims whose subject is the object; `find` runs a semantic knowledge.query over one scope and
/// maps the Claims back to objects. So finding is as-of (a retracted description stops finding
/// the object), provenance-carrying (`because`), and needs Read on the scope. A Claim never
/// leaks an object: the caller also needs a live Read capability on the object itself, and an
/// object that no longer exists is skipped.
/// TODO(roadmap M3.3): Claims about new objects come from observing their content (events).
class ObjectFinder {
public:
    /// Initial Claims looked at per requested object; the window doubles until `k` objects are
    /// found or the scope's matching Claims are exhausted.
    static constexpr std::size_t kClaimsPerObject = 4;

    ObjectFinder(const services::KnowledgeService& knowledge, const ObjectStore& store, const core::CapTable& table)
        : knowledge_(&knowledge), store_(&store), table_(&table) {}

    /// Up to `k` objects, most similar first (by their best Claim), each once.
    [[nodiscard]] std::expected<std::vector<ObjectHit>, FindError> find(const core::CapSet& caps, ObjectId scope,
                                                                        std::string_view text, std::size_t k,
                                                                        services::AsOf t) const;

private:
    const services::KnowledgeService* knowledge_;
    const ObjectStore* store_;
    const core::CapTable* table_;
};

}  // namespace aios::sim
