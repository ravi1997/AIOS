#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "aios/core/claim.hpp"
#include "aios/core/sha256.hpp"
#include "aios/services/claim_log.hpp"

namespace aios::services {

using Embedding = std::vector<float>;

/// Turns text into a fixed-size vector. Implementations must be deterministic and identify
/// themselves by a model hash, so an index records which model built it.
///
/// TokenTableEmbedder (token_embedder.hpp) is backed by the native engine; HashingEmbedder needs no
/// training and stays for tests and bootstrapping.
class Embedder {
public:
    Embedder() = default;
    Embedder(const Embedder&) = default;
    Embedder& operator=(const Embedder&) = default;
    Embedder(Embedder&&) = default;
    Embedder& operator=(Embedder&&) = default;
    virtual ~Embedder() = default;

    [[nodiscard]] virtual std::size_t dim() const noexcept = 0;
    [[nodiscard]] virtual Embedding embed(std::string_view text) const = 0;
    [[nodiscard]] virtual core::Digest model_hash() const = 0;
};

/// Feature hashing of lower-cased ASCII words into `dim` signed buckets. No training, no
/// floating-point arithmetic beyond adding +1 or -1, so it is bit-exact everywhere.
class HashingEmbedder final : public Embedder {
public:
    explicit HashingEmbedder(std::size_t dim) : dim_(dim == 0 ? 1 : dim) {}

    [[nodiscard]] std::size_t dim() const noexcept override { return dim_; }
    [[nodiscard]] Embedding embed(std::string_view text) const override;
    [[nodiscard]] core::Digest model_hash() const override;

private:
    std::size_t dim_;
};

/// Cosine similarity with fixed-order sums; 0 when either vector is zero.
[[nodiscard]] float cosine(const Embedding& a, const Embedding& b);

/// The text of a Claim that gets embedded.
[[nodiscard]] std::string claim_text(const Claim& claim);

struct VectorHit {
    ClaimId id;
    float score{0.0F};  ///< Cosine similarity in [-1, 1].
};

/// Exact (brute-force) cosine-similarity index over Claims.
///
/// Embeddings are an index, not knowledge (design doc, Q2): the index holds no Claim content,
/// only vectors keyed by ClaimId, and `sync` rebuilds it from a ClaimLog at any time. Changing the
/// embedding model therefore never loses knowledge. Ranking is deterministic: score descending,
/// then ClaimId ascending, with every dot product summed in index order.
/// TODO(roadmap M10.4): an approximate index (HNSW or IVF) once exact search is too slow.
class VectorIndex {
public:
    using Filter = std::function<bool(ClaimId)>;

    explicit VectorIndex(const Embedder& embedder) : embedder_(&embedder) {}

    /// Embeds and indexes one Claim; re-adding an id replaces its vector.
    void add(const Claim& claim);
    void remove(ClaimId id) { vectors_.erase(id); }

    /// Indexes every Claim of `log` not indexed yet. Idempotent.
    void sync(const ClaimLog& log);

    /// The `k` most similar Claims that pass `filter`.
    [[nodiscard]] std::vector<VectorHit> search(std::string_view text, std::size_t k, const Filter& filter = {}) const;

    [[nodiscard]] std::size_t size() const noexcept { return vectors_.size(); }
    [[nodiscard]] const Embedder& embedder() const noexcept { return *embedder_; }

private:
    struct Entry {
        Embedding v;
        float norm{0.0F};
    };

    const Embedder* embedder_;
    std::map<ClaimId, Entry> vectors_;
};

}  // namespace aios::services
