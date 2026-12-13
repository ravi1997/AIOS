#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "aios/core/content.hpp"
#include "aios/core/effect.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/proposal.hpp"
#include "aios/nn/model_registry.hpp"
#include "aios/nn/tunable.hpp"

/// Governed model swaps (roadmap M5.28b, agreed with the core track 2026-12-13). A
/// GovernedModelRegistry gives a ModelRegistry an ObjectId and changes which version of a name is
/// active only through the ordinary Step path: one Operation::Write on that object, contract
/// "model.activate", payload = "<name>\n<version>\n<model hash>" (the JudgeId, which for a model
/// file is its file hash, M5.28a), optionally followed by "\n<evidence>": why the swap was proposed,
/// such as an eval score (M5.47b), which the Claim records after the version and hash. The Governor authorises and
/// audits it; commit() checks the payload against the registry, rechecks the capability, consumes the authorisation and
/// records a Claim. Undoing a swap is the same contract activating the previous version. Registering a model (add) is
/// not an activation, except that a name's first version starts active.
/// TODO(roadmap M5.28b): whether activations need user approval is a Policy question, not decided here.
namespace aios::nn {

inline constexpr const char* kModelActivateContract = "model.activate";

enum class ActivationError : std::uint8_t {
    UnknownModel,  ///< no such name, or no such version of it
    NameTooLong,   ///< "model.activate:" + name does not fit a core::StepName
    WrongEffect,   ///< the authorised Step is not exactly one model.activate Write on this registry
    Malformed,     ///< the payload is not a registered (name, version, hash), or was never proposed here
    Revoked,       ///< revalidation failed: capability revoked, or audit log exhausted
    Replayed,      ///< the authorisation was already consumed
};

template <class T>
class GovernedModelRegistry {
public:
    GovernedModelRegistry(core::ObjectId object, core::ContentStore& content) : object_(object), content_(&content) {}
    // One wrapper per registry: a copy would fork its active versions and history.
    GovernedModelRegistry(const GovernedModelRegistry&) = delete;
    GovernedModelRegistry& operator=(const GovernedModelRegistry&) = delete;
    GovernedModelRegistry(GovernedModelRegistry&&) = delete;
    GovernedModelRegistry& operator=(GovernedModelRegistry&&) = delete;
    ~GovernedModelRegistry() = default;

    /// Read-only: active versions change only through commit().
    [[nodiscard]] const ModelRegistry<T>& registry() const noexcept { return registry_; }
    /// Mutable for running judges and registering models, never for activate().
    [[nodiscard]] std::expected<void, RegistryError> add(std::string name, std::uint32_t version, core::JudgeId id,
                                                         typename ModelRegistry<T>::Fn judge) {
        return registry_.add(std::move(name), version, id, std::move(judge));
    }
    [[nodiscard]] core::ObjectId object() const noexcept { return object_; }
    /// Every committed activation Claim, oldest first.
    [[nodiscard]] std::span<const core::Claim> history() const noexcept { return claims_; }

    /// A Proposal to make `version` of `name` active. It carries no authority.
    [[nodiscard]] std::expected<core::Proposal<core::StepSpec>, ActivationError> propose_activate(
        std::string_view name, std::uint32_t version, core::StepId step, core::JudgeId judge, core::Budget cost,
        std::string_view evidence = {}) const {
        if (evidence.find('\n') != std::string_view::npos) {
            return std::unexpected(ActivationError::Malformed);
        }
        const auto id = id_of(name, version);
        if (!id) {
            return std::unexpected(ActivationError::UnknownModel);
        }
        const auto step_name = core::StepName::parse(std::string(kModelActivateContract) + ":" + std::string(name));
        if (!step_name) {
            return std::unexpected(ActivationError::NameTooLong);
        }
        std::string payload = std::string(name) + "\n" + std::to_string(version) + "\n" + hex(*id);
        if (!evidence.empty()) {
            payload += "\n" + std::string(evidence);
        }
        core::StepSpec spec{
            step,
            *step_name,
            {core::Effect{core::Operation::Write, object_, content_->put(payload), core::Reversibility::Reversible,
                          core::kTrusted, core::ContractId{kModelActivateContract}}},
            cost};
        return core::Proposal<core::StepSpec>{std::move(spec), std::nullopt, {}, core::kTrusted, cost, judge};
    }

    /// Commits an authorised activation and returns its Claim: subject = this registry's object,
    /// predicate "model.active:<name>", object "<version> <model hash>", provenance = the Step.
    std::expected<core::Claim, ActivationError> commit(core::Governor& gov,
                                                       const core::Authorized<core::StepSpec>& auth,
                                                       const ChangeMeta& meta) {
        const auto& step = auth.value();
        if (step.effects.size() != 1) {
            return std::unexpected(ActivationError::WrongEffect);
        }
        const auto& e = step.effects.front();
        if (e.op != core::Operation::Write || e.target != object_ ||
            e.contract != core::ContractId{kModelActivateContract}) {
            return std::unexpected(ActivationError::WrongEffect);
        }
        const auto text = content_->get(e.payload);
        if (!text) {
            return std::unexpected(ActivationError::Malformed);
        }
        auto target = parse(*text);
        if (!target || id_of(target->name, target->version) != target->id) {
            return std::unexpected(ActivationError::Malformed);
        }
        const std::string predicate = "model.active:" + target->name;
        std::optional<core::ClaimId> supersedes;
        for (const core::Claim& c : claims_) {
            if (c.predicate == predicate) {
                supersedes = c.id;
            }
        }
        core::Claim claim{
            .id = meta.id,
            .subject = object_,
            .predicate = predicate,
            .object = std::to_string(target->version) + " " + hex(target->id) +
                      (target->evidence.empty() ? std::string() : " " + target->evidence),
            .valid_from = meta.at,
            .valid_to = std::nullopt,
            .recorded_at = meta.at,
            .status = meta.status,
            .confidence = meta.confidence,
            .provenance = core::Provenance{.step = step.id, .evidence_claims = {}, .evidence_objects = {}},
            .owner = meta.owner,
            .label = meta.label,
            .supersedes = supersedes};
        claims_.reserve(claims_.size() + 1);  // so recording the Claim cannot throw after the commit
        if (!gov.revalidate(auth)) {
            return std::unexpected(ActivationError::Revoked);
        }
        if (!gov.consume(auth)) {
            return std::unexpected(ActivationError::Replayed);
        }
        if (auto ok = registry_.activate(target->name, target->version); !ok) {
            return std::unexpected(ActivationError::UnknownModel);  // unreachable: checked above
        }
        claims_.push_back(claim);
        return claim;
    }

private:
    struct Target {
        std::string name;
        std::uint32_t version{0};
        core::JudgeId id;
        std::string evidence;  ///< empty when the payload has no fourth line
    };

    [[nodiscard]] std::optional<core::JudgeId> id_of(std::string_view name, std::uint32_t version) const {
        // Entries are append-only, so (name, version) always names the same model hash.
        return registry_.id_of(name, version);
    }

    [[nodiscard]] static std::string hex(core::JudgeId id) {
        std::array<char, 16> buf{};
        buf.fill('0');
        std::array<char, 16> raw{};
        const auto r = std::to_chars(raw.data(), raw.data() + raw.size(), id.v, 16);
        const auto len = static_cast<std::size_t>(r.ptr - raw.data());
        std::copy(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(len),
                  buf.end() - static_cast<std::ptrdiff_t>(len));
        return {buf.data(), buf.size()};
    }

    /// Strict inverse of the payload format: three '\n'-separated fields, a decimal version and
    /// exactly 16 lowercase hex digits, then optionally a non-empty fourth field (the evidence).
    [[nodiscard]] static std::optional<Target> parse(std::string_view s) {
        const auto a = s.find('\n');
        if (a == std::string_view::npos) {
            return std::nullopt;
        }
        const auto b = s.find('\n', a + 1);
        if (b == std::string_view::npos) {
            return std::nullopt;
        }
        const std::string_view ver = s.substr(a + 1, b - a - 1);
        std::string_view hash = s.substr(b + 1);
        std::string_view evidence;
        if (const auto c = hash.find('\n'); c != std::string_view::npos) {
            evidence = hash.substr(c + 1);
            hash = hash.substr(0, c);
            if (evidence.empty() || evidence.find('\n') != std::string_view::npos) {
                return std::nullopt;
            }
        }
        Target t{.name = std::string(s.substr(0, a)), .version = 0, .id = {}, .evidence = std::string(evidence)};
        const auto rv = std::from_chars(ver.data(), ver.data() + ver.size(), t.version);
        if (ver.empty() || rv.ec != std::errc{} || rv.ptr != ver.data() + ver.size() || hash.size() != 16) {
            return std::nullopt;
        }
        const auto rh = std::from_chars(hash.data(), hash.data() + hash.size(), t.id.v, 16);
        if (rh.ec != std::errc{} || rh.ptr != hash.data() + hash.size() || hex(t.id) != hash) {
            return std::nullopt;
        }
        return t;
    }

    ModelRegistry<T> registry_;
    core::ObjectId object_;
    core::ContentStore* content_;
    std::vector<core::Claim> claims_;  ///< committed activation Claims, append-only
};

}  // namespace aios::nn
