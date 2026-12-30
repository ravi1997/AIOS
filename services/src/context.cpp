#include "aios/services/context.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace aios::services {

namespace {

core::ServiceContract contract(const char* id, core::EffectClass effect, core::Rights required) {
    core::ServiceContract c;
    c.id = id;
    c.version = core::SemVer{0, 1, 0};
    c.args = {core::ArgSpec{"query", false, core::kUntrusted}};
    c.effect = effect;
    c.floor = core::Reversibility::Pure;
    c.required = required;
    c.cost_bound = core::Budget{1, 0, 0};
    return c;
}

constexpr std::uint64_t kClaimOverheadBytes = 32;  // ids, times, status, label
constexpr std::uint64_t kBytesPerToken = 4;

/// Keeps the `k` Claims most similar to `text` (when there is an Embedder and text), then newest,
/// then lowest id.
void keep_top_k(std::vector<Claim>& claims, const Embedder* embedder, const std::optional<std::string>& text,
                std::size_t k) {
    std::vector<std::pair<float, Claim>> scored;
    scored.reserve(claims.size());
    const bool semantic = embedder != nullptr && text.has_value();
    const Embedding q = semantic ? embedder->embed(*text) : Embedding{};
    for (Claim& c : claims) {
        const float sim = semantic ? cosine(q, embedder->embed(claim_text(c))) : 0.0F;
        scored.emplace_back(sim, std::move(c));
    }
    std::ranges::sort(scored, [](const auto& a, const auto& b) {
        return std::tuple{b.first, b.second.recorded_at, a.second.id} <
               std::tuple{a.first, a.second.recorded_at, b.second.id};
    });
    scored.resize(k);
    claims.clear();
    for (auto& [sim, c] : scored) {
        claims.push_back(std::move(c));
    }
}

}  // namespace

bool ContextService::register_contracts(core::ContractRegistry& registry) {
    if (registry.find("context.assemble") != nullptr || registry.find("context.release") != nullptr) {
        return false;
    }
    registry.add(contract("context.assemble", core::EffectClass::ReadLocal, core::Rights::Read));
    registry.add(contract("context.release", core::EffectClass::ControlLocal, core::Rights::None));
    return true;
}

ContextCost ContextService::cost(const Claim& claim) {
    const std::uint64_t text = claim.predicate.size() + claim.object.size();
    return ContextCost{kClaimOverheadBytes + text, 1 + ((text + kBytesPerToken - 1) / kBytesPerToken)};
}

ContextCost ContextService::charge(const Claim& claim) const {
    ContextCost c = cost(claim);
    if (tokenizer_ != nullptr) {
        c.tokens = 1 + tokenizer_->encode(claim_text(claim)).size();
    }
    return c;
}

std::expected<ContextService::Selection, ContextError> ContextService::select(const core::CapSet& caps,
                                                                              const ContextQuery& query) const {
    std::vector<Claim> pool;
    std::map<ClaimId, std::size_t> hop_of;
    for (const ObjectId scope : query.knowledge_scopes) {
        const AsOf now{.valid_at = query.now, .known_at = query.now};
        if (!query.path) {
            auto got = knowledge_->query(caps, scope, query.pattern, now);
            if (!got) {
                return std::unexpected(ContextError::MissingCapability);
            }
            std::ranges::move(*got, std::back_inserter(pool));
            continue;
        }
        auto hops = knowledge_->path_hops(caps, scope, query.path->start, query.path->predicates, now);
        if (!hops) {
            return std::unexpected(ContextError::MissingCapability);
        }
        for (std::size_t hop = 0; hop < hops->size(); ++hop) {
            for (Claim& c : (*hops)[hop]) {
                if (query.pattern.matches(c)) {
                    hop_of.emplace(c.id, hop);
                    pool.push_back(std::move(c));
                }
            }
        }
    }
    for (const ObjectId space : query.memory_spaces) {
        auto got = memory_->recall(caps, space, query.pattern, query.now, query.only, query.memory_kinds);
        if (!got) {
            return std::unexpected(got.error().code == MemoryError::Code::UnknownSpace
                                       ? ContextError::UnknownSource
                                       : ContextError::MissingCapability);
        }
        if (query.memory_top_k && got->size() > *query.memory_top_k) {
            keep_top_k(*got, embedder_, query.semantic_text, *query.memory_top_k);
        }
        std::ranges::move(*got, std::back_inserter(pool));
    }

    if (!query.only.empty()) {  // Memory already filtered before copying; this narrows Knowledge
        std::erase_if(pool, [&](const Claim& c) { return !std::ranges::contains(query.only, c.id); });
    }

    struct Ranked {
        bool relevant;
        std::size_t hop;
        float similarity;
        Claim claim;
    };
    std::vector<Ranked> ranked;
    ranked.reserve(pool.size());
    const bool semantic = embedder_ != nullptr && query.semantic_text.has_value();
    const Embedding q = semantic ? embedder_->embed(*query.semantic_text) : Embedding{};
    for (Claim& c : pool) {
        const bool relevant = std::ranges::contains(query.relevant_predicates, c.predicate);
        const float sim = semantic ? cosine(q, embedder_->embed(claim_text(c))) : 0.0F;
        const auto hop = hop_of.find(c.id);
        ranked.push_back(Ranked{relevant, hop == hop_of.end() ? 0 : hop->second, sim, std::move(c)});
    }
    std::ranges::sort(ranked, [](const Ranked& a, const Ranked& b) {
        // Relevant first, then nearest hop, then most similar, then newest, then lowest id: a
        // total, deterministic order.
        return std::tuple{!a.relevant, a.hop, b.similarity, b.claim.recorded_at, a.claim.id} <
               std::tuple{!b.relevant, b.hop, a.similarity, a.claim.recorded_at, b.claim.id};
    });

    std::vector<Claim> chosen;
    std::vector<ContextCost> chosen_costs;
    std::vector<ContextReason> reasons;
    reasons.reserve(ranked.size());
    ContextCost used;
    for (Ranked& r : ranked) {
        Claim& c = r.claim;
        const ContextCost k = charge(c);
        const bool fits =
            used.bytes + k.bytes <= query.budget.memory_bytes && used.tokens + k.tokens <= query.budget.tokens;
        reasons.push_back(ContextReason{c.id, reasons.size(), r.relevant, r.hop, r.similarity, c.recorded_at, k, fits});
        if (fits) {
            used.bytes += k.bytes;
            used.tokens += k.tokens;
            chosen.push_back(std::move(c));
            chosen_costs.push_back(k);
        }
    }

    return Selection{std::move(chosen), std::move(chosen_costs), std::move(reasons), used};
}

std::expected<bool, ContextError> ContextService::verify(const core::CapSet& caps, const core::AuditRecord& record,
                                                         const ContextQuery& query) const {
    if (record.contract.view() != "context.assemble" || record.verdict != core::Verdict::Committed) {
        return std::unexpected(ContextError::NotAViewRecord);
    }
    auto selection = select(caps, query);
    if (!selection) {
        return std::unexpected(selection.error());
    }
    return digest_of(selection->chosen, selection->costs) == record.args;
}

std::expected<ViewId, ContextError> ContextService::assemble(const core::CapSet& caps, GoalId goal, core::StepId step,
                                                             const ContextQuery& query) {
    auto selection = select(caps, query);
    if (!selection) {
        return std::unexpected(selection.error());
    }
    auto& [chosen, chosen_costs, reasons, used] = *selection;
    const core::Digest digest = digest_of(chosen, chosen_costs);
    if (audit_ != nullptr) {
        core::AuditRecord record;
        record.goal = goal;
        record.step = step;
        record.contract = "context.assemble";
        record.contract_version = core::SemVer{0, 1, 0};
        record.args = digest;
        record.verdict = core::Verdict::Committed;
        record.effective = core::Reversibility::Pure;
        if (!audit_->append(record)) {
            return std::unexpected(ContextError::AuditUnavailable);
        }
    }

    ContextCost& total = charged_[goal];
    total.bytes += used.bytes;
    total.tokens += used.tokens;

    const auto once = [](std::vector<ObjectId> ids) {
        std::ranges::sort(ids);
        const auto dup = std::ranges::unique(ids);
        ids.erase(dup.begin(), dup.end());
        return ids;
    };
    ViewSources sources{goal, step, once(query.knowledge_scopes), once(query.memory_spaces)};

    const ViewId id{next_view_++};
    views_.emplace(id, Entry{goal, step,
                             core::ContextView{std::move(chosen), core::Budget{0, used.bytes, used.tokens},
                                               core::AssemblyKey{}, id},
                             std::move(reasons), digest, std::move(sources)});
    return id;
}

std::optional<ViewSources> ContextService::sources(ViewId id) const {
    const auto it = views_.find(id);
    return it == views_.end() ? std::nullopt : std::optional<ViewSources>{it->second.sources};
}

std::vector<ViewId> ContextService::readers(ObjectId source) const {
    std::vector<ViewId> out;
    for (const auto& [id, e] : views_) {
        if (std::ranges::binary_search(e.sources.knowledge_scopes, source) ||
            std::ranges::binary_search(e.sources.memory_spaces, source)) {
            out.push_back(id);
        }
    }
    return out;
}

core::Digest ContextService::digest_of(std::span<const Claim> claims, std::span<const ContextCost> costs) {
    core::Sha256 h;
    const auto put = [&h](std::uint64_t v) {
        std::array<std::uint8_t, 8> le{};
        for (std::size_t i = 0; i < le.size(); ++i) {
            le.at(i) = static_cast<std::uint8_t>(v >> (8U * i));
        }
        h.update(std::span<const std::uint8_t>{le});
    };
    put(claims.size());
    for (std::size_t i = 0; i < claims.size(); ++i) {
        put(claims[i].id.v);
        put(claims[i].recorded_at);
        put(i < costs.size() ? costs[i].bytes : 0);
        put(i < costs.size() ? costs[i].tokens : 0);
    }
    return h.finish();
}

std::optional<core::Digest> ContextService::digest(ViewId id) const {
    const auto it = views_.find(id);
    if (it == views_.end()) {
        return std::nullopt;
    }
    return it->second.digest;
}

const core::ContextView* ContextService::view(ViewId id) const {
    const auto it = views_.find(id);
    return it == views_.end() ? nullptr : &it->second.view;
}

std::optional<std::vector<StaleSource>> ContextService::stale_sources(const core::CapSet& caps, ViewId id) const {
    const core::ContextView* live = view(id);
    if (live == nullptr) {
        return std::nullopt;
    }
    std::vector<StaleSource> out;
    for (const Claim& c : live->claims()) {
        // A Memory record is stale once erased; any other source is a Knowledge Claim.
        if (memory_->erased(c.id)) {
            out.push_back(StaleSource{c.id, StaleSource::Why::Forgotten, std::nullopt, memory_->tombstone_of(c.id)});
        } else if (!memory_->owner_of(c.id) && !knowledge_->believed(caps, c.id)) {
            const auto note = knowledge_->retraction(caps, c.id);
            out.push_back(note ? StaleSource{c.id, StaleSource::Why::Retracted, note->reason, note->audit}
                               : StaleSource{c.id, StaleSource::Why::Unavailable});
        }
    }
    std::ranges::sort(out, {}, &StaleSource::id);
    return out;
}

std::optional<std::vector<ClaimId>> ContextService::stale(const core::CapSet& caps, ViewId id) const {
    const auto sources = stale_sources(caps, id);
    if (!sources) {
        return std::nullopt;
    }
    std::vector<ClaimId> out;
    out.reserve(sources->size());
    for (const StaleSource& s : *sources) {
        out.push_back(s.id);
    }
    return out;
}

std::expected<ViewId, ContextError> ContextService::refresh(const core::CapSet& caps, ViewId id,
                                                            const ContextQuery& query) {
    const auto it = views_.find(id);
    if (it == views_.end()) {
        return std::unexpected(ContextError::UnknownView);
    }
    if (const auto gone = stale(caps, id); !gone || gone->empty()) {
        return id;
    }
    const GoalId goal = it->second.goal;
    const core::StepId step = it->second.step;
    auto fresh = assemble(caps, goal, step, query);
    if (fresh) {
        release(id);
    }
    return fresh;
}

std::vector<ViewRefresh> ContextService::refresh_goal(const core::CapSet& caps, GoalId goal,
                                                      const ContextQuery& query) {
    // Collect first: refresh adds and releases views while this walks them.
    std::vector<ViewId> ids;
    for (const auto& [id, entry] : views_) {
        if (entry.goal == goal) {
            ids.push_back(id);
        }
    }
    std::vector<ViewRefresh> out;
    out.reserve(ids.size());
    for (const ViewId id : ids) {
        out.push_back(ViewRefresh{id, refresh(caps, id, query)});
    }
    return out;
}

const std::vector<ContextReason>* ContextService::explain(ViewId id) const {
    const auto it = views_.find(id);
    return it == views_.end() ? nullptr : &it->second.reasons;
}

bool ContextService::release(ViewId id) {
    return views_.erase(id) == 1;
}

void ContextService::end_step(core::StepId step) {
    std::erase_if(views_, [&](const auto& entry) { return entry.second.step == step; });
}

std::size_t ContextService::end_goal(GoalId goal) {
    return std::erase_if(views_, [&](const auto& entry) { return entry.second.goal == goal; });
}

ContextCost ContextService::charged(GoalId goal) const {
    const auto it = charged_.find(goal);
    return it == charged_.end() ? ContextCost{} : it->second;
}

}  // namespace aios::services
