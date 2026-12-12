#include "aios/services/vector_index.hpp"

#include <algorithm>
#include <cmath>

namespace aios::services {

namespace {

std::uint64_t fnv1a(std::string_view bytes) {
    std::uint64_t h = 14695981039346656037ULL;
    for (const char c : bytes) {
        h ^= static_cast<std::uint8_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

char lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}
bool word_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

/// Fixed-order dot product, accumulated in double: the same sum on every machine and backend,
/// and no overflow or underflow for any finite float input (float squares fit double's range).
double dot(const Embedding& a, const Embedding& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return s;
}

// sqrt is correctly rounded by IEEE 754, so it is bit-exact across conforming backends.
double norm(const Embedding& v) {
    return std::sqrt(dot(v, v));
}

/// A score in [-1, 1], or 0 when either side is zero or not finite, so ranking always has a
/// strict weak order (no NaN reaches a comparator).
float similarity(double d, double na, double nb) {
    if (!(na > 0.0) || !(nb > 0.0) || !std::isfinite(na) || !std::isfinite(nb) || !std::isfinite(d)) {
        return 0.0F;
    }
    const double c = d / (na * nb);
    if (!std::isfinite(c)) {
        return 0.0F;
    }
    return static_cast<float>(std::clamp(c, -1.0, 1.0));
}

}  // namespace

Embedding HashingEmbedder::embed(std::string_view text) const {
    Embedding v(dim_, 0.0F);
    std::string word;
    auto flush = [&] {
        if (!word.empty()) {
            const std::uint64_t h = fnv1a(word);
            v[h % dim_] += (h >> 63U) != 0 ? -1.0F : 1.0F;
            word.clear();
        }
    };
    for (const char c : text) {
        if (word_char(c)) {
            word.push_back(lower(c));
        } else {
            flush();
        }
    }
    flush();
    return v;
}

core::Digest HashingEmbedder::model_hash() const {
    return core::Sha256::hash("aios.hashing-embedder.v1/dim=" + std::to_string(dim_));
}

float cosine(const Embedding& a, const Embedding& b) {
    return similarity(dot(a, b), norm(a), norm(b));
}

std::string claim_text(const Claim& claim) {
    return claim.predicate + " " + claim.object;
}

void VectorIndex::add(const Claim& claim) {
    Embedding v = embedder_->embed(claim_text(claim));
    const double n = norm(v);
    vectors_.insert_or_assign(claim.id, Entry{std::move(v), n});
}

void VectorIndex::sync(const ClaimLog& log) {
    for (const Claim& c : log.claims()) {
        if (!vectors_.contains(c.id)) {
            add(c);
        }
    }
}

std::vector<VectorHit> VectorIndex::search(std::string_view text, std::size_t k, const Filter& filter) const {
    std::vector<VectorHit> hits;
    if (k == 0) {
        return hits;
    }
    const Embedding q = embedder_->embed(text);
    const double qn = norm(q);
    if (!(qn > 0.0) || !std::isfinite(qn)) {
        return hits;
    }
    for (const auto& [id, e] : vectors_) {
        if (!(e.norm > 0.0) || (filter && !filter(id))) {
            continue;
        }
        hits.push_back(VectorHit{id, similarity(dot(q, e.v), qn, e.norm)});
    }
    const auto better = [](const VectorHit& a, const VectorHit& b) {
        return a.score != b.score ? a.score > b.score : a.id < b.id;
    };
    const std::size_t keep = std::min(k, hits.size());
    std::ranges::partial_sort(hits, hits.begin() + static_cast<std::ptrdiff_t>(keep), better);
    hits.resize(keep);
    return hits;
}

}  // namespace aios::services
