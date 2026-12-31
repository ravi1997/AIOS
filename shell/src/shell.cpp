#include "aios/shell/shell.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <format>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "aios/nn/command_completer.hpp"
#include "aios/nn/eval.hpp"
#include "aios/nn/intent_parser.hpp"
#include "aios/sim/close_tree_runner.hpp"
#include "aios/sim/goal_runner.hpp"
#include "aios/sim/unshare_all_runner.hpp"

namespace aios::shell {
namespace {

/// `text` in double quotes with \\, \" and control characters escaped, so it cannot run into what
/// follows it on the line (review of #721).
std::string quoted(std::string_view text) {
    std::string out = "\"";
    for (const char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c;
        }
    }
    return out + "\"";
}

/// Why a Claim was retracted, as `why` and `retractions` say it (M2.129, M2.145).
std::string reason_text(const services::RetractionReason& reason) {
    using Kind = services::RetractionReason::Kind;
    switch (reason.kind()) {
        case Kind::User: return " by you";
        case Kind::ScopeClosed: return " when its scope was closed";
        case Kind::SourceForgotten: break;
    }
    const auto source = reason.source();
    return " when its source" + (source ? " memory claim#" + std::to_string(source->v) : std::string{}) +
           " was forgotten";
}

constexpr core::Budget kBudget{1'000'000, 0, 0};
constexpr std::uint64_t kObjects = 4;
/// Step ids for model activations, far from goal and intent ids.
constexpr std::uint64_t kActivationSteps = std::uint64_t{1} << 40;
constexpr core::ObjectId kMemorySpace{1000};  ///< The user's Memory space: where typed intents go.
/// How many ticks of the shell's clock (one per intent) something may go unused before `reviews`
/// suggests it (M2.100).
constexpr core::Instant kReviewIdle = 5;
/// Step ids for `drop` (M2.106a), far from goal, intent and activation ids.
constexpr std::uint64_t kDropSteps = std::uint64_t{1} << 41;
/// Step ids for `share` and `scope` (M2.111), far from the others.
constexpr std::uint64_t kShareSteps = std::uint64_t{1} << 42;
constexpr std::uint64_t kScopeSteps = std::uint64_t{1} << 43;
/// The object Knowledge scopes are created under, and where their ids and name Claims start.
constexpr core::ObjectId kKnowledgeRoot{1001};
constexpr std::uint64_t kScopeBase = 2000;
/// Knowledge Claim ids for the retractions a `drop` of a scope makes (M2.106b).
constexpr std::uint64_t kRetractionClaims = std::uint64_t{1} << 44;
/// Step and Knowledge Claim ids for `note` (M2.117).
constexpr std::uint64_t kNotes = std::uint64_t{1} << 45;
/// Step ids for `forget` (M2.122).
constexpr std::uint64_t kForgetSteps = std::uint64_t{1} << 46;
/// Step ids and retraction Claim ids for `close` (M2.123).
constexpr std::uint64_t kCloseSteps = std::uint64_t{1} << 47;
/// `rename` Steps and Claims (M2.126): 2n retracts the old name, 2n + 1 asserts the new one.
constexpr std::uint64_t kRenames = std::uint64_t{1} << 48;
/// `retract` and `restore` Steps and Claims (M2.130).
constexpr std::uint64_t kRetracts = std::uint64_t{1} << 49;
constexpr std::uint64_t kRestores = std::uint64_t{1} << 50;
/// `promote` Steps and Claims (M2.135).
constexpr std::uint64_t kPromotes = std::uint64_t{1} << 51;
/// `remember` records and their Steps (M2.152): kRemembers + n.
constexpr std::uint64_t kRemembers = std::uint64_t{1} << 53;
/// `declare` Steps (M2.158): kDeclares + n.
constexpr std::uint64_t kDeclares = std::uint64_t{1} << 55;
/// `export` Steps (M2.156): kExports + n.
constexpr std::uint64_t kExports = std::uint64_t{1} << 54;
/// `unshare all` Steps (M2.147): kUnshareAllSteps + (n << 8) + k for the n-th one's k-th Step.
constexpr std::uint64_t kUnshareAllSteps = std::uint64_t{1} << 52;
constexpr std::uint64_t kCloseRetractions = (std::uint64_t{1} << 44) + (std::uint64_t{1} << 40);
constexpr core::Budget kViewBudget{0, std::uint64_t{64} * 1024, std::uint64_t{16} * 1024};

// Any ASCII whitespace separates words, so tabs and the '\r' of CRLF input are not part of one.
constexpr bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

std::vector<std::string_view> words(std::string_view line) {
    std::vector<std::string_view> out;
    std::size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && is_space(line[i])) {
            ++i;
        }
        const std::size_t start = i;
        while (i < line.size() && !is_space(line[i])) {
            ++i;
        }
        if (i > start) {
            out.push_back(line.substr(start, i - start));
        }
    }
    return out;
}

const char* name(core::Verdict v) {
    switch (v) {
        case core::Verdict::Allowed: return "Allowed";
        case core::Verdict::Denied: return "Denied";
        case core::Verdict::Approved: return "Approved";
        case core::Verdict::Committed: return "Committed";
        case core::Verdict::Aborted: return "Aborted";
        case core::Verdict::Prechecked: return "Prechecked";
    }
    return "?";
}

const char* name(core::DenialReason r) {
    switch (r) {
        case core::DenialReason::None: return "";
        case core::DenialReason::UnknownContract: return "UnknownContract";
        case core::DenialReason::ContractMismatch: return "ContractMismatch";
        case core::DenialReason::Privileged: return "Privileged";
        case core::DenialReason::MissingCapability: return "MissingCapability";
        case core::DenialReason::OverBudget: return "OverBudget";
        case core::DenialReason::NeedsApproval: return "NeedsApproval";
        case core::DenialReason::AuditUnavailable: return "AuditUnavailable";
        case core::DenialReason::MalformedPlan: return "MalformedPlan";
        case core::DenialReason::MixedHolders: return "MixedHolders";
    }
    return "?";
}

/// Trained once per process; the same bits on every machine.
const nn::IntentParser& parser() {
    static const nn::IntentParser p = nn::IntentParser::train_default();
    return p;
}

/// Trained once per process; the same bits on every machine.
const nn::CommandCompleter& completer() {
    static const nn::CommandCompleter c = nn::CommandCompleter::train_default();
    return c;
}

std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

std::optional<std::uint64_t> number(std::string_view s) {
    std::uint64_t v = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || end != s.data() + s.size() || v == 0) {
        return std::nullopt;
    }
    return v;
}

}  // namespace

core::ContractRegistry Shell::registry() {
    core::ContractRegistry r = core::ContractRegistry::builtin();
    (void)services::KnowledgeService::register_contracts(r);
    (void)services::MemoryService::register_contracts(r);
    (void)services::ContextService::register_contracts(r);
    return r;
}

Shell::Shell() {
    // The built-in completer is version 1 of "completer", identified by its model file hash.
    const nn::CommandCompleter& builtin = completer();
    if (!models_.add(
            "completer", 1, core::JudgeId{builtin.model_hash()},
            [&builtin](const core::ContextView& view, core::Budget budget) { return builtin.judge(view, budget); })) {
        throw std::logic_error("shell: built-in completer not registered");
    }
    constexpr std::array<const char*, kObjects> kSeed{"Q3 report draft", "meeting notes", "budget", "holiday photo"};
    for (std::uint64_t i = 1; i <= kObjects; ++i) {
        const core::ObjectId id{i};
        store_.put(id, kSeed.at(i - 1));
        if (auto cap = table_.mint_root(
                kUser, id, core::Rights::Read | core::Rights::Write | core::Rights::Delete | core::Rights::Send)) {
            caps_.add(*cap);
        }
    }
    if (auto cap = table_.mint_root(kUser, kModelsObject, core::Rights::Read | core::Rights::Write)) {
        caps_.add(*cap);
    }
    (void)memory_.open_space(kMemorySpace, kUser);
    // Delete lets the user forget their own records (M2.106a), Write and Delegate share them
    // (M2.111); the Governor still asks each time.
    if (auto cap = table_.mint_root(kUser, kMemorySpace,
                                    core::Rights::Read | core::Rights::Create | core::Rights::Delete |
                                        core::Rights::Write | core::Rights::Delegate)) {
        caps_.add(*cap);
    }
    if (auto cap = table_.mint_root(kUser, kKnowledgeRoot, core::Rights::Create)) {
        caps_.add(*cap);
    }
    // Audit times and Knowledge reads are on the shell's clock, so the reviews can tell when a
    // grant was made and when a scope was last read.
    log_.set_clock([this] { return now_; });
    knowledge_.set_read_clock([this] { return now_; });
    // A scope has one name at a time: renaming retracts the old one first (M2.126).
    knowledge_.declare_single_valued("scope.name");
    share_review_ = std::make_unique<sim::ShareReviewSweep>(review_queue_, memory_, caps_, kReviewIdle, 1);
    scope_review_ = std::make_unique<sim::ScopeReview>(review_queue_, knowledge_, caps_, kReviewIdle, 1);
    retention_review_ = std::make_unique<sim::RetentionReview>(review_queue_, memory_, caps_, kReviewIdle, 1);
    inbox_ = std::make_unique<sim::ReviewInbox>(share_review_.get(), scope_review_.get(), retention_review_.get());
    // Reads and deletes carry no content; writes and sends reference content put here first.
    auto& content = store_.content();
    rules_.add({"read", {{core::Operation::Read, "object.read", {}}}});
    rules_.add({"archive",
                {{core::Operation::Read, "object.read", {}},
                 {core::Operation::Write, "object.write", content.put("[archived]")}}});
    rules_.add({"delete", {{core::Operation::Delete, "object.delete", {}}}});
    rules_.add({"mail", {{core::Operation::Send, "mail.send", content.put("report")}}});
    // "move X into Y" (M5.36b): the subject is read, the destination written, then the subject deleted.
    using Target = planning::StepTemplate::Target;
    rules_.add({"move",
                {{core::Operation::Read, "object.read", {}, Target::Subject},
                 {core::Operation::Write, "object.write", content.put("[moved here]"), Target::Destination},
                 {core::Operation::Delete, "object.delete", {}, Target::Subject}}});
}

std::string Shell::handle(std::string_view line) {
    const auto w = words(line);
    if (w.empty()) {
        return {};
    }
    const std::string_view cmd = w[0];
    // Every command starts its own audit range in history, closing the typed command before it:
    // what a command audits without naming itself (a drop's precheck, a model activation) is
    // never listed under an earlier typed command (review of #701).
    if (typed_.empty() || !typed_.back().what.empty() || typed_.back().audit_from != log_.entries().size()) {
        push_typed(Typed{now_, {}, log_.entries().size()});
    }
    // yes and no answer the question just asked: anything else in between drops it unless it only
    // reads. Listing the readers rather than the actors means a new acting command can never be
    // missed (M2.452, after the review of #692); a missed reader only drops the question.
    static constexpr std::array<std::string_view, 21> kKeepsQuestion{
        "yes",    "no",          "help",   "history", "complete", "ls",     "explain",
        "models", "shadow",      "outbox", "records", "kinds",    "shares", "scopes",
        "audit",  "retractions", "why",    "find",    "usage",    "shared", "notes"};
    if (std::ranges::find(kKeepsQuestion, cmd) == kKeepsQuestion.end()) {
        awaiting_.reset();
    }
    if (cmd == "help") {
        if (w.size() >= 3 &&
            ((w[1] == "count" && w[2] == "headings") || (w.size() == 4 && w[2] == "count" && w[3] == "headings"))) {
            return help_count_headings_command(w);  // M2.514, M2.519, M2.535
        }
        if (w.size() >= 3 && (w[1] == "count" || w[2] == "count") && w[1] != "headings") {
            // One command's count forms (M2.415), count forms with these words (M2.444), or both
            // (M2.447).
            const bool all = w[1] == "count";
            std::string joined;
            for (std::size_t k = all ? 2 : 3; k < w.size(); ++k) {
                joined += (joined.empty() ? "" : " ") + std::string(w[k]);
            }
            return help_count(all ? std::string_view{} : w[1], joined);
        }
        if (w.size() >= 3) {  // one command's forms holding these words (M2.481)
            std::string joined;
            for (std::size_t k = 2; k < w.size(); ++k) {
                joined += (joined.empty() ? "" : " ") + std::string(w[k]);
            }
            return help(w[1], joined);
        }
        return w.size() == 2 ? help(w[1]) : help();
    }
    if (cmd == "ls") {
        return list();
    }
    if (cmd == "do") {
        if (w.size() != 3) {
            return "usage: do <verb> <object id>\n";
        }
        return run(w[1], w[2]);
    }
    if (cmd == "say") {
        std::string request;
        for (std::size_t i = 1; i < w.size(); ++i) {
            request += (i > 1 ? " " : "") + std::string(w[i]);
        }
        return request.empty() ? "usage: say <request>\n" : say(request);
    }
    if (cmd == "complete") {
        // The prefix is taken exactly as typed after "complete ", trailing spaces included.
        const auto at = line.find("complete") + std::string_view{"complete"}.size();
        const std::string_view prefix = at < line.size() ? line.substr(at + 1) : std::string_view{};
        return prefix.empty() ? "usage: complete <prefix>\n" : complete(prefix);
    }
    if (cmd == "shadow") {
        return w.size() == 1 ? shadow() : "usage: shadow (no arguments)\n";
    }
    if (cmd == "models") {
        return w.size() == 1 ? list_models() : "usage: models (no arguments)\n";
    }
    if (cmd == "model") {
        std::uint32_t version = 0;
        if (w.size() != 4 || w[1] != "use" ||
            std::from_chars(w[3].data(), w[3].data() + w[3].size(), version).ptr != w[3].data() + w[3].size()) {
            return "usage: model use <name> <version>\n";
        }
        return use_model(w[2], version);
    }
    if (cmd == "yes" || cmd == "no") {
        return w.size() == 1 ? answer(cmd == "yes") : "usage: " + std::string(cmd) + " (no arguments)\n";
    }
    if (cmd == "history") {
        if (w.size() == 1) {
            return history();
        }
        if (w.size() >= 2 && w[1] == "count") {
            return history_count_command(w);  // M2.326; `since <tick>` M2.337
        }
        if (w.size() >= 2 && w[1] == "names") {
            return history_names_command(w);  // M2.508, M2.513, M2.517
        }
        if (w.size() >= 3 && w[1] == "by" && w[2] == "verdict") {
            return history_by_verdict_command(w);  // M2.484-M2.491
        }
        if (const auto last = w.size() == 2 ? number(w[1]) : std::nullopt) {
            return history(static_cast<std::size_t>(*last));
        }
        if (w.size() == 2 && w[1].find_first_not_of("0123456789") == std::string_view::npos) {
            return "usage: history [<n> | <command>]\n";  // 0 or too large
        }
        // `history since <tick>` (M2.181): typed commands from that tick on.
        if (w.size() == 3 && w[1] == "since") {
            const auto since = w[2] == "0" ? std::optional<std::uint64_t>{0} : number(w[2]);
            return since ? history(std::nullopt, std::nullopt, core::Instant{*since}) : "usage: history since <tick>\n";
        }
        if (w.size() == 3 && w[1] == "by" && w[2] == "command") {
            return history_by_command();  // M2.257
        }
        if (w.size() == 4 && w[1] == "by" && w[2] == "command" && w[3] != "since") {
            // `refused` (M2.295), or one command (M2.279)
            return w[3] == "refused" ? history_by_command(std::nullopt, std::nullopt, true)
                                     : history_by_command(std::nullopt, std::string(w[3]));
        }
        if (w.size() == 6 && w[1] == "by" && w[2] == "command" && w[3] != "since" && w[4] == "since") {  // M2.280
            const auto since = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
            if (!since) {
                return "usage: history by command [<command> | refused] [since <tick>]\n";
            }
            // `refused since <tick>` (M2.296), or one command since a tick
            return w[3] == "refused" ? history_by_command(core::Instant{*since}, std::nullopt, true)
                                     : history_by_command(core::Instant{*since}, std::string(w[3]));
        }
        if (w.size() >= 4 && w[1] == "by" && w[2] == "command") {  // M2.258
            std::optional<std::uint64_t> since;
            if (w.size() == 5 && w[3] == "since") {
                since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
            }
            return since ? history_by_command(core::Instant{*since}) : "usage: history by command [since <tick>]\n";
        }
        if (w.size() >= 4 && w[1] == "refused" && w[2] == "by" && w[3] == "reason") {
            return history_refused_by_reason(w);  // M2.495
        }
        if (w.size() == 2 && w[1] == "refused") {
            return history(std::nullopt, std::nullopt, std::nullopt, true);  // M2.196
        }
        if (const auto last = w.size() == 3 && w[1] == "refused" ? number(w[2]) : std::nullopt) {
            return history(static_cast<std::size_t>(*last), std::nullopt, std::nullopt, true);  // M2.247
        }
        if (w.size() == 4 && w[1] == "refused" && w[2] == "since") {  // M2.222
            const auto since = w[3] == "0" ? std::optional<std::uint64_t>{0} : number(w[3]);
            return since ? history(std::nullopt, std::nullopt, core::Instant{*since}, true)
                         : "usage: history refused [since <tick>]\n";
        }
        // `history <command>` (M2.177): one typed command's entries, e.g. `history forget all`;
        // a trailing `since <tick>` keeps only those from that tick on (M2.201).
        std::size_t end = w.size();
        std::optional<core::Instant> since;
        if (end >= 4 && w[end - 2] == "since") {
            const auto tick = w[end - 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[end - 1]);
            if (!tick) {
                return "usage: history <command> since <tick>\n";
            }
            since = core::Instant{*tick};
            end -= 2;
        }
        // `history refused <command>` (M2.227): that command's refused entries only; `refused`
        // may also follow the command (M2.497).
        const bool after = w[1] != "refused" && end > 2 && w[end - 1] == "refused";
        end -= after ? 1 : 0;
        const bool refused = w[1] == "refused" || after;
        const std::size_t from = w[1] == "refused" ? 2 : 1;
        std::string only;
        for (std::size_t i = from; i < end; ++i) {
            only += (i > from ? " " : "") + std::string(w[i]);
        }
        return history(std::nullopt, only, since, refused);
    }
    if (cmd == "approve" || cmd == "cancel") {
        if (w.size() != 1) {
            return "usage: " + std::string(cmd) + " (no arguments)\n";
        }
        return cmd == "approve" ? approve() : cancel();
    }
    if (cmd == "explain") {
        return explain();
    }
    if (cmd == "audit") {
        if (w.size() == 3 && w[1] == "by" && w[2] == "contract") {
            return audit_by_contract();  // M2.266
        }
        if ((w.size() == 3 || (w.size() == 5 && w[3] == "since")) && w[1] == "by" && w[2] == "verdict") {  // M2.273
            if (w.size() == 3) {
                return audit_by_verdict();
            }
            const auto since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
            return since ? audit_by_verdict(core::Instant{*since}) : "usage: audit by verdict [since <tick>]\n";
        }
        if (w.size() == 4 && w[1] == "by" && w[2] == "verdict") {
            // `denied` (M2.297), or one contract (M2.276)
            return w[3] == "denied" ? audit_denied_by_contract() : audit_by_verdict(std::nullopt, std::string(w[3]));
        }
        if (w.size() == 6 && w[1] == "by" && w[2] == "verdict" && w[4] == "since") {  // M2.281
            const auto since = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
            if (!since) {
                return "usage: audit by verdict [<contract> | denied] [since <tick>]\n";
            }
            // `denied since <tick>` (M2.301), or one contract since a tick
            return w[3] == "denied" ? audit_denied_by_contract(core::Instant{*since})
                                    : audit_by_verdict(core::Instant{*since}, std::string(w[3]));
        }
        if (w.size() == 5 && w[1] == "by" && w[2] == "contract" && w[3] == "since") {  // M2.269
            const auto since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
            return since ? audit_by_contract(core::Instant{*since}) : "usage: audit by contract [since <tick>]\n";
        }
        if (w.size() >= 2 && w[1] == "since") {  // M2.206
            std::optional<std::uint64_t> since;
            if (w.size() == 3) {
                since = w[2] == "0" ? std::optional<std::uint64_t>{0} : number(w[2]);
            }
            return since ? audit_since(core::Instant{*since}) : "usage: audit since <tick>\n";
        }
        if (w.size() == 2 && w[1] == "refused") {
            return audit_refused();  // M2.232
        }
        if ((w.size() == 5 || (w.size() == 7 && w[5] == "since")) && w[1] == "refused" && w[2] == "by" &&
            w[3] == "reason" && w[4] != "since") {
            // One contract's reasons (M2.308), from a tick on (M2.309).
            std::optional<core::Instant> since;
            if (w.size() == 7) {
                since = w[6] == "0" ? std::optional<std::uint64_t>{0} : number(w[6]);
                if (!since) {
                    return "usage: audit refused by reason <contract> [since <tick>]\n";
                }
            }
            return audit_refused_by(false, since, w[4]);
        }
        if ((w.size() == 4 || (w.size() == 6 && w[4] == "since")) && w[1] == "refused" && w[2] == "by" &&
            (w[3] == "reason" || w[3] == "contract")) {
            // M2.250, M2.254; `since <tick>` M2.260.
            std::optional<std::uint64_t> since;
            if (w.size() == 6) {
                since = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
                if (!since) {
                    return "usage: audit refused [since <tick>] [<contract>] | by reason | by contract\n";
                }
            }
            return audit_refused_by(w[3] == "contract", since);
        }
        if (w.size() >= 3 && w[1] == "refused") {
            // `since <tick>` (M2.236) and a contract (M2.241), in either order (M2.243).
            constexpr const char* kUsage =
                "usage: audit refused [since <tick>] [<contract>] | by reason | by contract\n";
            std::optional<core::Instant> since;
            std::string_view contract;
            for (std::size_t i = 2; i < w.size(); ++i) {
                if (w[i] == "since" && !since && i + 1 < w.size()) {
                    const auto tick = w[i + 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[i + 1]);
                    if (!tick) {
                        return kUsage;
                    }
                    since = core::Instant{*tick};
                    ++i;
                } else if (contract.empty() && w[i].find('.') != std::string_view::npos) {
                    contract = w[i];
                } else {
                    return kUsage;
                }
            }
            return audit_refused(since, contract);
        }
        if (w.size() >= 2 && w[1] == "count") {
            return audit_count(w);  // M2.328
        }
        if (w.size() == 4 && w[2] == "since") {  // one contract or prefix from a tick on (M2.316)
            const auto since = w[3] == "0" ? std::optional<std::uint64_t>{0} : number(w[3]);
            return since && w[1].find('.') != std::string_view::npos
                       ? audit(w[1], core::Instant{*since})
                       : "usage: audit [<contract> | <prefix>.] [since <tick>]\n";
        }
        return w.size() > 2 ? "usage: audit [<contract> | <prefix>.] [since <tick>]\n"
                            : audit(w.size() > 1 ? w[1] : std::string_view{});
    }
    if (cmd == "outbox") {
        return outbox();
    }
    if (cmd == "unshare" && w.size() == 3 && w[1] == "all") {
        const auto with = number(w[2]);
        return with ? unshare_all(core::PrincipalId{*with}) : "usage: unshare all <principal id>\n";
    }
    if (cmd == "share" && w.size() == 5 && w[3] == "until") {
        const auto claim = number(w[1]);
        const auto with = number(w[2]);
        const auto until = number(w[4]);
        if (!claim || !with || !until) {
            return "usage: share <memory claim id> <principal id> [until <tick>]\n";
        }
        return share(core::ClaimId{*claim}, core::PrincipalId{*with}, core::Instant{*until});
    }
    if (cmd == "unshare" && w.size() == 2) {  // from everyone (M2.190)
        const auto claim = number(w[1]);
        return claim ? unshare_everyone(core::ClaimId{*claim}) : "usage: unshare <memory claim id> [<principal id>]\n";
    }
    if (cmd == "share" || cmd == "unshare") {
        const auto claim = w.size() == 3 ? number(w[1]) : std::nullopt;
        const auto with = w.size() == 3 ? number(w[2]) : std::nullopt;
        if (!claim || !with) {
            return "usage: " + std::string(cmd) + " <memory claim id> <principal id>\n";
        }
        return cmd == "share" ? share(core::ClaimId{*claim}, core::PrincipalId{*with})
                              : unshare(core::ClaimId{*claim}, core::PrincipalId{*with});
    }
    if (cmd == "recall") {
        const auto record = w.size() == 2 ? number(w[1]) : std::nullopt;
        return record ? recall(core::ClaimId{*record}) : "usage: recall <memory claim id>\n";
    }
    if (cmd == "remember") {
        // remember <text> [as <kind>] [until <tick>] (M2.159, M2.180): a trailing "until <tick>"
        // ends the note's validity, and Memory erases it then; "as <kind>" names its kind.
        constexpr const char* kUsage = "usage: remember <text> [as <kind>] [until <tick>]\n";
        std::size_t end = w.size();
        std::optional<core::Instant> until;
        if (end >= 4 && w[end - 2] == "until") {
            until = number(w[end - 1]);
            if (!until) {
                return kUsage;
            }
            end -= 2;
        }
        std::string kind = "note";
        if (end >= 4 && w[end - 2] == "as") {
            kind = std::string(w[end - 1]);
            end -= 2;
        }
        std::string text;
        for (std::size_t i = 1; i < end; ++i) {
            text += (i > 1 ? " " : "") + std::string(w[i]);
        }
        return text.empty() ? kUsage : remember_text(text, kind, until);
    }
    if (cmd == "declare") {
        // declare <kind> [max <bytes>] [predicates <p>...] (M2.158)
        constexpr const char* kUsage = "usage: declare <kind> [max <bytes>] [predicates <predicate>...]\n";
        if (w.size() < 2) {
            return kUsage;
        }
        services::MemoryKind rules;
        std::size_t at = 2;
        if (at < w.size() && w[at] == "max") {
            const auto most = at + 1 < w.size() ? number(w[at + 1]) : std::nullopt;
            if (!most) {
                return kUsage;
            }
            rules.max_bytes = most;
            at += 2;
        }
        if (at < w.size()) {
            if (w[at] != "predicates" || at + 1 == w.size()) {
                return kUsage;
            }
            for (std::size_t i = at + 1; i < w.size(); ++i) {
                rules.predicates.emplace_back(w[i]);
            }
        }
        return declare(std::string(w[1]), rules);
    }
    if (cmd == "kinds") {
        if (w.size() == 3 && w[1] == "by" && w[2] == "size") {
            return kinds(true);  // M2.200
        }
        if ((w.size() == 5 || (w.size() == 7 && w[5] == "since")) && w[1] == "by" && w[2] == "size" &&
            w[3] == "as") {  // M2.299; `since <tick>` M2.300
            std::optional<std::uint64_t> since{0};
            if (w.size() == 7) {
                since = w[6] == "0" ? std::optional<std::uint64_t>{0} : number(w[6]);
            }
            return since ? kind_size(std::string(w[4]), core::Instant{*since})
                         : "usage: kinds by size as <kind> [since <tick>]\n";
        }
        if (w.size() == 3 && w[1] == "by" && w[2] == "use") {
            return kinds(false, true);  // M2.220
        }
        if (w.size() == 5 && w[1] == "by" && w[2] == "use" && w[3] == "since") {  // M2.284
            const auto since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
            return since ? kinds(false, true, core::Instant{*since}) : "usage: kinds by use [since <tick>]\n";
        }
        if (w.size() == 3 && w[1] == "by" && w[2] == "age") {
            return kinds_by_age();  // M2.259
        }
        if (w.size() == 5 && w[1] == "by" && w[2] == "age" && w[3] == "as") {
            return kind_age(std::string(w[4]));  // M2.294
        }
        if (w.size() == 5 && w[1] == "by" && w[2] == "age" && w[3] == "since") {  // M2.263
            const auto since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
            return since
                       ? kinds_by_age(core::Instant{*since})
                       : "usage: kinds [by size | by use | by age [since <tick>] | empty [since <tick>] | since <tick> "
                         "[by size]]\n";
        }
        constexpr const char* kUsage =
            "usage: kinds [by size | by use | by age | empty [count | by age] [since <tick>] | since <tick> [by "
            "size]]\n";
        if (w.size() == 2 && w[1] == "empty") {
            return kinds_empty();  // M2.245
        }
        if (w.size() >= 2 && w[1] == "count") {
            return kinds_count(w);  // M2.333, M2.334, M2.349
        }
        if ((w.size() == 3 || (w.size() == 5 && w[3] == "since")) && w[1] == "empty" && w[2] == "count") {
            // M2.317; `since <tick>` M2.320
            std::optional<std::uint64_t> since;
            if (w.size() == 5) {
                since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
                if (!since) {
                    return kUsage;
                }
            }
            const std::string listed = kinds_empty(since);
            const auto n = listed.starts_with("  ") ? std::ranges::count(listed, '\n') : 0;
            return std::to_string(n) + " declared memory kind" + (n == 1 ? "" : "s") + " hold" + (n == 1 ? "s" : "") +
                   " no live record\n";
        }
        if ((w.size() == 4 || (w.size() == 6 && w[4] == "since")) && w[1] == "empty" && w[2] == "by" &&
            w[3] == "age") {  // M2.304; `since <tick>` M2.311
            std::optional<std::uint64_t> since;
            if (w.size() == 6) {
                since = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
                if (!since) {
                    return kUsage;
                }
            }
            return kinds_empty(since, true);
        }
        if (w.size() == 4 && w[1] == "empty" && w[2] == "since") {  // M2.252
            const auto since = w[3] == "0" ? std::optional<std::uint64_t>{0} : number(w[3]);
            return since ? kinds_empty(core::Instant{*since}) : kUsage;
        }
        const bool sized = w.size() == 5 && w[3] == "by" && w[4] == "size";  // M2.238
        if ((w.size() == 3 || sized) && w[1] == "since") {                   // M2.228
            const auto since = w[2] == "0" ? std::optional<std::uint64_t>{0} : number(w[2]);
            return since ? kinds(sized, false, core::Instant{*since}) : kUsage;
        }
        return w.size() == 1 ? kinds() : kUsage;
    }
    if (cmd == "export") {
        if (w.size() == 3 && w[1] == "since") {  // M2.211
            const auto since = w[2] == "0" ? std::optional<std::uint64_t>{0} : number(w[2]);
            return since ? export_memory(core::Instant{*since}) : "usage: export [<kind>] [since <tick>]\n";
        }
        if (w.size() == 2 && w[1] != "since") {
            return export_memory(std::nullopt, std::string(w[1]));  // one kind (M2.223)
        }
        if (w.size() == 4 && w[1] != "since" && w[2] == "since") {  // one kind, from a tick (M2.224)
            const auto since = w[3] == "0" ? std::optional<std::uint64_t>{0} : number(w[3]);
            return since ? export_memory(core::Instant{*since}, std::string(w[1]))
                         : "usage: export [<kind>] [since <tick>]\n";
        }
        return w.size() == 1 ? export_memory() : "usage: export [<kind>] [since <tick>]\n";
    }
    if (cmd == "find") {
        constexpr const char* kUsage = "usage: find <word> [in | under <scope> | since <tick>]\n";
        if (w.size() == 4 && w[2] == "since") {  // M2.251
            const auto since = w[3] == "0" ? std::optional<std::uint64_t>{0} : number(w[3]);
            return since ? find_word(std::string(w[1]), std::nullopt, false, false, std::nullopt, core::Instant{*since})
                         : kUsage;
        }
        if (w.size() == 4 && w[2] == "in" && w[3] == "memory") {  // memory records only (M2.230)
            return find_word(std::string(w[1]), std::nullopt, false, true);
        }
        if (w.size() == 6 && w[2] == "in" && w[3] == "memory" && w[4] == "as") {  // one kind (M2.237)
            return find_word(std::string(w[1]), std::nullopt, false, true, std::string(w[5]));
        }
        // `... in memory [as <kind>] since <tick>` (M2.253).
        if ((w.size() == 6 || (w.size() == 8 && w[4] == "as")) && w[2] == "in" && w[3] == "memory" &&
            w[w.size() - 2] == "since") {
            const std::string_view tick = w.back();
            const auto since = tick == "0" ? std::optional<std::uint64_t>{0} : number(tick);
            const auto kind = w.size() == 8 ? std::optional<std::string>(w[5]) : std::nullopt;
            return since ? find_word(std::string(w[1]), std::nullopt, false, true, kind, core::Instant{*since})
                         : "usage: find <word> in memory [as <kind>] [since <tick>]\n";
        }
        if (w.size() == 4 && (w[2] == "in" || w[2] == "under")) {  // one scope (M2.221) or subtree (M2.225)
            const auto scope = scope_ref(w[3]);
            return scope ? find_word(std::string(w[1]), *scope, w[2] == "under") : scope.error();
        }
        return w.size() == 2 ? find_word(std::string(w[1])) : kUsage;
    }
    if (cmd == "usage") {
        return w.size() == 1 ? usage() : "usage: usage (no arguments)\n";
    }
    if (cmd == "records") {
        return records_command(w);
    }
    if (cmd == "shared") {
        if (w.size() == 3 && w[1] == "by" && w[2] == "use") {
            return shared(true, std::nullopt);
        }
        if (w.size() == 3 && w[1] == "since") {  // recorded at or after a tick (M2.207)
            const auto since = w[2] == "0" ? std::optional<std::uint64_t>{0} : number(w[2]);
            return since ? shared(false, std::nullopt, core::Instant{*since})
                         : "usage: shared [by use | from <principal> | since <tick>]\n";
        }
        if (w.size() == 3 && w[1] == "from") {  // one principal's shares only (M2.197)
            const auto from = number(w[2]);
            return from ? shared(false, core::PrincipalId{*from})
                        : "usage: shared [by use | from <principal> | since <tick>]\n";
        }
        return w.size() == 1 ? shared() : "usage: shared [by use | from <principal> | since <tick>]\n";
    }
    if (cmd == "shares") {
        if (w.size() == 1) {
            return shares();
        }
        if (w.size() >= 2 && w[1] == "count") {
            return shares_count_command(w);  // M2.322, M2.325, M2.338
        }
        if (w.size() == 3 && w[1] == "by" && w[2] == "use") {
            return shares(std::nullopt, true);
        }
        if (w.size() == 3 && w[1] == "by" && w[2] == "age") {
            return shares(std::nullopt, false, std::nullopt, std::nullopt, true);  // M2.271
        }
        if (w.size() >= 4 && w[1] == "by" && w[2] == "age") {  // M2.275
            std::optional<std::uint64_t> since;
            if (w.size() == 5 && w[3] == "since") {
                since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
            }
            return since ? shares(std::nullopt, false, core::Instant{*since}, std::nullopt, true)
                         : "usage: shares by age [since <tick>]\n";
        }
        if (w.size() == 3 && w[1] == "by" && w[2] == "principal") {
            return shares_by_principal();  // M2.255
        }
        if (w.size() >= 4 && w[1] == "by" && w[2] == "principal") {  // `since` M2.262, `by use` M2.291, both M2.306
            const bool by_use = w[3] == "by" && w.size() >= 5 && w[4] == "use";
            const std::size_t at = by_use ? 5 : 3;  // where `since <tick>` would start
            if (by_use && w.size() == 5) {
                return shares_by_principal(std::nullopt, true);
            }
            std::optional<std::uint64_t> since;
            if (w.size() == at + 2 && w[at] == "since") {
                since = w[at + 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[at + 1]);
            }
            return since ? shares_by_principal(core::Instant{*since}, by_use)
                         : "usage: shares by principal [by use] [since <tick>]\n";
        }
        if (w.size() == 3 && w[1] == "since") {  // M2.204
            const auto since = w[2] == "0" ? std::optional<std::uint64_t>{0} : number(w[2]);
            return since ? shares(std::nullopt, false, core::Instant{*since})
                         : "usage: shares [<principal> | by use | since <tick> | expiring before <tick>]\n";
        }
        if (w.size() == 4 && w[1] == "expiring" && w[2] == "before") {  // M2.246
            const auto before = number(w[3]);
            return before ? shares(std::nullopt, false, std::nullopt, core::Instant{*before})
                          : "usage: shares [<principal> | by use | since <tick> | expiring before <tick>]\n";
        }
        if (w.size() == 5 && w[2] == "expiring" && w[3] == "before") {  // one principal (M2.248)
            const auto with = number(w[1]);
            const auto before = number(w[4]);
            return with && before ? shares(core::PrincipalId{*with}, false, std::nullopt, core::Instant{*before})
                                  : "usage: shares <principal> expiring before <tick>\n";
        }
        if (w.size() == 4 && w[2] == "since" && w[1] != "by") {  // one principal, from a tick on (M2.285)
            const auto with = number(w[1]);
            const auto since = w[3] == "0" ? std::optional<std::uint64_t>{0} : number(w[3]);
            return with && since ? shares(core::PrincipalId{*with}, false, core::Instant{*since})
                                 : "usage: shares <principal> since <tick>\n";
        }
        if (w.size() == 4 && w[2] == "by" && w[3] == "age") {  // one principal, by age (M2.272)
            const auto with = number(w[1]);
            return with ? shares(core::PrincipalId{*with}, false, std::nullopt, std::nullopt, true)
                        : "usage: shares <principal> by age\n";
        }
        if (w.size() == 4 && w[2] == "by" && w[3] == "use") {  // one principal, by use (M2.217)
            const auto with = number(w[1]);
            return with ? shares(core::PrincipalId{*with}, true) : "usage: shares <principal> by use\n";
        }
        const auto with = w.size() == 2 ? number(w[1]) : std::nullopt;
        return with ? shares(core::PrincipalId{*with})
                    : "usage: shares [<principal> | by use | since <tick> | expiring before <tick>]\n";
    }
    if (cmd == "rename") {
        if (w.size() < 3) {
            return "usage: rename <scope> <name>\n";
        }
        const auto scope = scope_ref(w[1]);
        if (!scope) {
            return scope.error();
        }
        std::string name;
        for (std::size_t i = 2; i < w.size(); ++i) {
            name += (i > 2 ? " " : "") + std::string(w[i]);
        }
        return rename(*scope, name);
    }
    if (cmd == "scopes") {
        if (w.size() == 1) {
            return scopes();
        }
        if (w.size() == 3 && w[1] == "by" && w[2] == "use") {
            return scopes_by_use();
        }
        if (w.size() == 5 && w[1] == "by" && w[2] == "use" && w[3] == "since") {  // M2.293
            const auto since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
            return since ? scopes_by_use(false, std::nullopt, core::Instant{*since})
                         : "usage: scopes by use [under <scope> | since <tick>]\n";
        }
        if (w.size() == 5 && w[1] == "by" && w[2] == "use" && w[3] == "under") {  // M2.277
            const auto scope = scope_ref(w[4]);
            return scope ? scopes_by_use(false, *scope) : scope.error();
        }
        if (w.size() == 3 && w[1] == "by" && w[2] == "size") {
            return scopes_by_use(true);  // M2.209
        }
        if (w.size() == 5 && w[1] == "by" && w[2] == "size" && w[3] == "under") {  // M2.274
            const auto scope = scope_ref(w[4]);
            return scope ? scopes_by_use(true, *scope) : scope.error();
        }
        if (w.size() == 5 && w[1] == "by" && w[2] == "size" && w[3] == "since") {  // M2.282
            const auto since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
            return since ? scopes_by_use(true, std::nullopt, core::Instant{*since})
                         : "usage: scopes by size [under <scope> | since <tick>]\n";
        }
        if (w.size() == 3 && w[1] == "by" && w[2] == "age") {
            return scopes_by_age();  // M2.256
        }
        if (w.size() == 5 && w[1] == "by" && w[2] == "age" && w[3] == "since") {  // M2.264
            const auto since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
            return since ? scopes_by_age(std::nullopt, core::Instant{*since})
                         : "usage: scopes by age [since <tick> | under <scope>]\n";
        }
        if (w.size() == 5 && w[1] == "by" && w[2] == "age" && w[3] == "under") {  // M2.261
            const auto scope = scope_ref(w[4]);
            return scope ? scopes_by_age(*scope) : scope.error();
        }
        if (w.size() >= 2 && w[1] == "count") {
            return scopes_count(w);  // M2.332, M2.335
        }
        if (w.size() >= 3 && w[1] == "empty" && w[2] == "count") {
            return scopes_empty_count(w);  // M2.318, M2.319, M2.342
        }
        if (w.size() >= 2 && w[1] == "empty") {
            // `since <tick>` (M2.240) and `under <scope>` (M2.244), alone or together in either
            // order (M2.249).
            // `by age` (M2.303) in any position among them.
            constexpr const char* kUsage =
                "usage: scopes empty [count [since <tick>] [under <scope>] | [by age] [since <tick>] [under "
                "<scope>]]\n";
            std::optional<core::Instant> since;
            std::optional<core::ObjectId> under;
            bool by_age = false;
            for (std::size_t i = 2; i < w.size(); i += 2) {
                if (i + 1 >= w.size()) {
                    return kUsage;
                }
                if (w[i] == "by" && w[i + 1] == "age" && !by_age) {
                    by_age = true;
                } else if (w[i] == "since" && !since) {
                    const auto tick = w[i + 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[i + 1]);
                    if (!tick) {
                        return kUsage;
                    }
                    since = core::Instant{*tick};
                } else if (w[i] == "under" && !under) {
                    const auto scope = scope_ref(w[i + 1]);
                    if (!scope) {
                        return scope.error();
                    }
                    under = *scope;
                } else {
                    return kUsage;
                }
            }
            return scopes_empty(since, under, by_age);
        }
        if (w.size() == 3 && w[1] == "since") {  // M2.203
            const auto since = w[2] == "0" ? std::optional<std::uint64_t>{0} : number(w[2]);
            return since ? scopes(std::nullopt, core::Instant{*since}) : "usage: scopes since <tick>\n";
        }
        if (w.size() != 2) {
            return "usage: scopes [<scope> | by use | by size | by age | since <tick> | empty [since <tick> | under "
                   "<scope>]]\n";
        }
        const auto scope = scope_ref(w[1]);
        return scope ? scopes(*scope) : scope.error();
    }
    if (cmd == "scope") {
        // `scope <name> under <scope id>` creates it below one of the user's scopes (M2.127);
        // `limit <n>` caps its believed Claims, its name included (M2.131).
        constexpr const char* kUsage = "usage: scope <name> [under <scope id>] [limit <n>]\n";
        std::size_t end = w.size();
        std::optional<std::size_t> limit;
        if (end >= 4 && w[end - 2] == "limit") {
            if (w[end - 1] == "0") {
                return "a scope's limit is at least 1: its name is its first claim\n";
            }
            const auto n = number(w[end - 1]);  // a positive number
            if (!n) {
                return kUsage;
            }
            limit = static_cast<std::size_t>(*n);
            end -= 2;
        }
        std::optional<core::ObjectId> under;
        if (end >= 4 && w[end - 2] == "under") {
            const auto parent = scope_ref(w[end - 1]);
            if (!parent) {
                return parent.error();
            }
            under = *parent;
            end -= 2;
        }
        std::string name;
        for (std::size_t i = 1; i < end; ++i) {
            name += (i > 1 ? " " : "") + std::string(w[i]);
        }
        if (name.empty()) {
            return kUsage;
        }
        if (under && !scope_names_.contains(*under)) {
            return "no knowledge scope#" + std::to_string(under->v) + " named here\n";
        }
        return make_scope(name, under.value_or(kKnowledgeRoot), limit);
    }
    if (cmd == "promote") {
        const auto record = w.size() == 3 ? number(w[1]) : std::nullopt;
        if (!record) {
            return "usage: promote <memory claim id> <scope>\n";
        }
        const auto scope = scope_ref(w[2]);
        if (!scope) {
            return scope.error();
        }
        return promote(core::ClaimId{*record}, *scope);
    }
    if (cmd == "retract" || cmd == "restore") {
        const auto claim = w.size() == 2 ? number(w[1]) : std::nullopt;
        if (!claim) {
            return "usage: " + std::string(cmd) + " <claim id>\n";
        }
        return cmd == "retract" ? retract(core::ClaimId{*claim}) : restore(core::ClaimId{*claim});
    }
    if (cmd == "why") {
        if (w.size() == 3 && w[1] == "scope") {
            return why_scope(w[2]);  // M2.191
        }
        const auto claim = w.size() == 2 ? number(w[1]) : std::nullopt;
        return claim ? why(core::ClaimId{*claim}) : "usage: why <claim id> | why scope <scope>\n";
    }
    if (cmd == "retractions") {
        return retractions_command(w);
    }
    if (cmd == "notes") {  // M2.210; parsed in notes_command
        return notes_command(w);
    }
    if (cmd == "ask") {
        // ask <scope> [<predicate>] [since <tick>] (M2.140, M2.166)
        constexpr const char* kUsage = "usage: ask <scope> [<predicate>] [since <tick>]\n";
        std::size_t end = w.size();
        std::optional<core::Instant> since;
        if (end >= 4 && w[end - 2] == "since") {
            // number() rejects 0, and "since 0" is every Claim, so take it as written.
            const auto tick = w[end - 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[end - 1]);
            if (!tick) {
                return kUsage;
            }
            since = core::Instant{*tick};
            end -= 2;
        }
        if (end != 2 && end != 3) {
            return kUsage;
        }
        const auto scope = scope_ref(w[1]);
        if (!scope) {
            return scope.error();
        }
        return ask(*scope, end == 3 ? std::optional<std::string>(w[2]) : std::nullopt, since);
    }
    if (cmd == "note") {
        if (w.size() < 3) {
            return "usage: note <scope> <text>\n";
        }
        const auto scope = scope_ref(w[1]);
        if (!scope) {
            return scope.error();
        }
        std::string text;
        for (std::size_t i = 2; i < w.size(); ++i) {
            text += (i > 2 ? " " : "") + std::string(w[i]);
        }
        return note(*scope, text);
    }
    if (cmd == "close") {
        if (w.size() != 2) {
            return "usage: close <scope>\n";
        }
        const auto scope = scope_ref(w[1]);
        if (!scope) {
            return scope.error();
        }
        return close(*scope);
    }
    if (cmd == "forget" && w.size() == 3 && w[1] == "since") {  // M2.212
        const auto since = w[2] == "0" ? std::optional<std::uint64_t>{0} : number(w[2]);
        return since ? forget_all({}, core::Instant{*since}) : "usage: forget since <tick>\n";
    }
    if (cmd == "forget" && w.size() == 3 && w[1] == "all") {
        return forget_all(std::string(w[2]));
    }
    if (cmd == "forget") {
        const auto claim = w.size() == 2 ? number(w[1]) : std::nullopt;
        if (!claim) {
            return "usage: forget <memory claim id>\n";
        }
        return forget(core::ClaimId{*claim});
    }
    if (cmd == "reviews") {
        return w.size() == 1 ? reviews() : "usage: reviews (no arguments)\n";
    }
    if (cmd == "keep") {
        std::size_t n = 0;
        if (w.size() != 2 ||
            std::from_chars(w[1].data(), w[1].data() + w[1].size(), n).ptr != w[1].data() + w[1].size()) {
            return "usage: keep <n> (a number from reviews)\n";
        }
        return keep(n);
    }
    if (cmd == "kept") {
        return w.size() == 1 ? kept() : "usage: kept (no arguments)\n";
    }
    if (cmd == "reconsider") {
        std::size_t n = 0;
        if (w.size() != 2 ||
            std::from_chars(w[1].data(), w[1].data() + w[1].size(), n).ptr != w[1].data() + w[1].size()) {
            return "usage: reconsider <n> (a number from kept)\n";
        }
        return reconsider(n);
    }
    if (cmd == "snooze") {
        std::size_t n = 0;
        core::Instant ticks = 0;
        const auto parse = [](std::string_view word, auto& value) {
            const auto [end, ec] = std::from_chars(word.data(), word.data() + word.size(), value);
            return ec == std::errc{} && end == word.data() + word.size();
        };
        if (w.size() != 3 || !parse(w[1], n) || !parse(w[2], ticks) || ticks == 0) {
            return "usage: snooze <n> <ticks> (a number from reviews, and how many ticks to hide it)\n";
        }
        return snooze(n, ticks);
    }
    if (cmd == "drop") {
        std::size_t n = 0;
        if (w.size() != 2 ||
            std::from_chars(w[1].data(), w[1].data() + w[1].size(), n).ptr != w[1].data() + w[1].size()) {
            return "usage: drop <n> (a number from reviews)\n";
        }
        return drop(n);
    }
    if (cmd == "quit" || cmd == "exit") {
        done_ = true;
        return "bye\n";
    }
    return "unknown command '" + std::string(cmd) + "'; try help\n";
}

namespace {

/// What a command that changes something does, for `help <command>` (M2.137).
struct CommandHelp {
    std::string_view name;
    std::string_view usage;
    std::string_view changes;
    std::string_view contracts;
};

constexpr std::array<CommandHelp, 12> kCommandHelp{{
    {"share", "share <claim> <principal> [until <tick>]",
     "lets a principal recall one of your memory records, until that tick if given", "memory.share"},
    {"unshare", "unshare <claim> <principal> | unshare all <principal>",
     "stops one principal recalling one record, or (after approve) every record", "memory.unshare"},
    {"scope", "scope <name> [under <scope>] [limit <n>]", "creates a knowledge scope and names it",
     "knowledge.create_scope, knowledge.assert"},
    {"note", "note <scope> <text>", "adds a claim of yours to a scope", "knowledge.assert"},
    {"rename", "rename <scope> <name>", "retracts a scope's name and asserts the new one",
     "knowledge.retract, knowledge.assert"},
    {"retract", "retract <claim>", "stops believing one of your knowledge claims (restore undoes it)",
     "knowledge.retract"},
    {"restore", "restore <claim>", "believes a claim you retracted again, as a new claim", "knowledge.restore"},
    {"promote", "promote <claim> <scope>", "copies one of your memory records into a scope", "knowledge.promote"},
    {"forget", "forget <claim>",
     "shows, then on approve retracts its believed knowledge copies and erases a memory record "
     "and the records citing it; the erase cannot be undone",
     "knowledge.retract, memory.forget"},
    {"close", "close <scope>",
     "shows, then on approve retracts every claim of a scope tree and closes it; "
     "cannot be undone",
     "knowledge.retract, knowledge.close_scope"},
    {"drop", "drop <n>", "shows, then on approve forgets a record, stops a grant or closes a scope from reviews",
     "memory.forget, memory.unshare, knowledge.retract, knowledge.close_scope"},
    {"approve", "approve", "runs what waits for approval with your approval for those Steps only",
     "those of the goal, drop, forget or close that waits"},
}};

}  // namespace

std::string Shell::help_count_headings_command(const std::vector<std::string_view>& w) {
    // `help count headings [<words>]` (M2.514, M2.535) or `help <command> count headings` (M2.519).
    if (w[1] != "count" || w[2] != "headings") {
        return help_headings(true, w[1]);
    }
    std::string words;
    for (std::size_t k = 3; k < w.size(); ++k) {
        words.append(words.empty() ? "" : " ").append(w[k]);
    }
    if (words == "count") {
        // `help count headings count` (M2.545): how many count forms there are, under how many
        // headings, in one line.
        std::size_t headings = 0;
        std::size_t forms = 0;
        const std::string listed = help_headings(true);
        for (std::size_t at = listed.find(": "); at != std::string::npos;
             at = listed.find(": ", listed.find('\n', at))) {
            ++headings;
            forms += std::stoul(listed.substr(at + 2));
        }
        return std::format("{} count forms under {} headings\n", forms, headings);
    }
    return help_headings(true, {}, words);
}

std::string Shell::help_section(std::string_view heading) {
    // The lines under one heading of the full help, the heading too (M2.500).
    const std::string all = help();
    const std::string h(heading);
    const std::size_t at = all.starts_with(h + "\n") ? 0 : all.find("\n" + h + "\n");
    if (at == std::string::npos) {
        return "no help heading " + h + "; type help\n";
    }
    const std::size_t from = at == 0 ? 0 : at + 1;
    std::size_t to = all.find('\n', from) + 1;
    while (to < all.size() && all.compare(to, 2, "  ") == 0) {
        to = all.find('\n', to) + 1;
    }
    return all.substr(from, to - from);
}

std::string Shell::help(std::string_view command, std::string_view words) {
    for (const CommandHelp& h : kCommandHelp) {
        if (h.name == command && words.empty()) {
            return "usage: " + std::string(h.usage) + "\nchanges: " + std::string(h.changes) +
                   "\ncontracts: " + std::string(h.contracts) + "\n";
        }
    }
    if (command == "count") {
        return help_count({});
    }
    if (command == "headings" && words == "count") {
        // `help headings count` (M2.540): how many headings and forms the help has, in one line
        // (`help count headings` counts the count forms under each).
        std::size_t headings = 0;
        std::size_t forms = 0;
        const std::string listed = help_headings(false);
        for (std::size_t at = listed.find(": "); at != std::string::npos;
             at = listed.find(": ", listed.find('\n', at))) {
            ++headings;
            forms += std::stoul(listed.substr(at + 2));
        }
        return std::format("{} headings, {} forms in all\n", headings, forms);
    }
    if (command == "headings") {  // `help headings [<words>]` (M2.501, M2.522)
        return help_headings(false, {}, words);
    }
    // `help <heading>:` (M2.500): the lines under one heading of the full help, the heading too.
    if (const std::string heading = std::string(command) + (words.empty() ? "" : " ") + std::string(words);
        heading.ends_with(':')) {
        return help_section(heading);
    }
    // A command that changes nothing: its line from the full help.
    const std::string all = help();
    const std::string prefix = "  " + std::string(command) + " ";
    std::string forms;
    for (std::size_t at = 0; at < all.size();) {
        const std::size_t end = all.find('\n', at);
        const std::string line = all.substr(at, end - at);
        // Every form of the command: history (M2.479), any reader (M2.480); with words, only the
        // forms whose command text holds them (M2.481).
        if (line.starts_with(prefix) &&
            (words.empty() || line.substr(0, line.find("  ", 2)).find(words) != std::string::npos)) {
            forms += line + "\n";
        }
        at = end == std::string::npos ? all.size() : end + 1;
    }
    if (forms.empty() && !words.empty()) {
        return "no " + std::string(command) + " form holds \"" + std::string(words) + "\"; type help " +
               std::string(command) + "\n";
    }
    if (!forms.empty() && command == "history" && words.empty()) {  // with the bound on what history keeps (M2.473)
        return forms + "  (history keeps your last " + std::to_string(kMaxTyped) +
               " typed commands and says how many it let go; the audit log keeps every one)\n"
               "  (see help audit for every decision the Governor made, typed or not)\n";  // M2.494
    }
    if (!forms.empty() && command == "audit" && words.empty()) {  // M2.494
        return forms + "  (see help history for your typed commands and what the Governor decided on each)\n";
    }
    if (!forms.empty()) {
        return forms;
    }
    return "no command " + std::string(command) + "; type help\n";
}

std::string Shell::help_headings(bool count_forms, std::string_view command, std::string_view holding) {
    // `help headings` (M2.501): each heading of the full help and how many lines it holds, with
    // its first form (M2.515).
    // `help count headings` (M2.514): only the count forms (as `help count` lists them) under each
    // heading, leaving out the headings with none; with a command, only its own (M2.519). With
    // words, only the forms holding them (M2.522).
    const std::string all = help();
    std::string out;
    std::string heading;
    std::size_t lines = 0;
    std::string first;  // the heading's first form, so a reader sees what it starts with (M2.515)
    const auto flush = [&] {
        if (lines > 0) {
            out.append("  ").append(heading).append(" ").append(std::to_string(lines));
            out.append(count_forms ? " count form" : " line").append(lines == 1 ? "" : "s");
            out.append(" (first: ").append(first).append(")\n");
        }
    };
    for (std::size_t at = 0; at < all.size();) {
        const std::size_t end = all.find('\n', at);
        const std::string line = all.substr(at, end - at);
        at = end == std::string::npos ? all.size() : end + 1;
        if (line.ends_with(':') && !line.starts_with(" ")) {
            flush();
            heading = line;
            lines = 0;
            first.clear();
        } else if (!heading.empty() && line.starts_with("  ")) {
            const std::size_t space = line.find(' ', 2);
            const bool is_count = line[2] != ' ' && space != std::string::npos &&
                                  line.compare(space, 7, " count ") == 0 && !line.starts_with("  help ") &&
                                  !line.ends_with("  the same, in the other order") &&  // as help count
                                  (command.empty() || line.substr(2, space - 2) == command);
            // Each of the words must be in the form, in any order (M2.542).
            const std::string form = line.substr(2, line.find("  ", 2) - 2);
            bool holds = true;
            for (std::size_t from = 0; from < holding.size();) {
                const std::size_t gap = std::min(holding.find(' ', from), holding.size());
                if (gap > from && form.find(holding.substr(from, gap - from)) == std::string::npos) {
                    holds = false;
                }
                from = gap + 1;
            }
            if ((!count_forms || is_count) && holds) {
                if (lines++ == 0) {
                    first = line.substr(2, line.find("  ", 2) - 2);
                }
            }
        }
    }
    flush();
    if (out.empty() && !holding.empty()) {
        return "no help form holds \"" + std::string(holding) + "\"; type help headings\n";
    }
    if (out.empty() && !command.empty()) {
        return "no count command for " + std::string(command) + "; type help count\n";
    }
    return out;
}

std::string Shell::help_count(std::string_view command, std::string_view words) {
    // `help count` (M2.413): every `<command> count ...` line of the full help, in its order; with
    // a command, that command's count forms only (M2.415). A form that is only another order of
    // the line before it is listed once, with one note at the end (M2.443). With words, only the
    // forms whose command text holds them (M2.444). With a heading (`help <heading>: count`,
    // M2.529), only the count forms under that heading.
    const bool heading = command.ends_with(':');
    std::string all = heading ? help_section(command) : help();
    if (heading) {
        if (all.starts_with("no help heading")) {
            return all;
        }
        command = {};
    }
    std::string out;
    bool other_order = false;
    for (std::size_t at = 0; at < all.size();) {
        const std::size_t end = all.find('\n', at);
        const std::string line = all.substr(at, end - at);
        const std::size_t word = line.find_first_not_of(' ');
        const std::size_t space = line.find(' ', word);
        if (word == 2 && space != std::string::npos && line.compare(space, 7, " count ") == 0 &&
            !line.starts_with("  help ") && (command.empty() || line.substr(2, space - 2) == command) &&
            (words.empty() || line.substr(0, line.find("  ", 2)).find(words) != std::string::npos)) {
            if (line.ends_with("  the same, in the other order")) {
                other_order = true;
            } else {
                out += line + "\n";
            }
        }
        at = end == std::string::npos ? all.size() : end + 1;
    }
    if (out.empty() && !words.empty()) {
        return "no count command has \"" + std::string(words) + "\"; type help count\n";
    }
    if (out.empty()) {
        return "no count command for " + std::string(command) + "; type help count\n";
    }
    // One line names the filters the listed forms take, so they can be found by name (M2.460).
    static constexpr std::array<std::string_view, 7> kFilters{"unused", "nonempty", "retracted", "ending",
                                                              "unread", "denied",   "refused"};
    std::string filters;
    for (const std::string_view f : kFilters) {
        if (out.find("[" + std::string(f) + "]") != std::string::npos) {
            filters += (filters.empty() ? "" : ", ") + std::string(f);
        }
    }
    if (!filters.empty()) {
        out += "  (filters: " + filters + "; each form shows the ones it takes)\n";
    }
    return other_order ? out + "  (each `by A by B` form also takes `by B by A`)\n" : out;
}

std::string Shell::help() {
    // Grouped by what the commands work on (M2.208); `help <command>` still finds any line.
    return "commands:\n"
           "goals and models:\n"
           "  ls                     list objects\n"
           "  do <verb> <object id>  state an intent (verbs: read, archive, delete, mail)\n"
           "  say <request>          ask in your own words; I confirm my reading first\n"
           "  complete <prefix>      suggest the rest of a command (shown, never run)\n"
           "  models                 list the shell's models and their versions\n"
           "  model use <name> <v>   make version v of a model active (an audited step)\n"
           "  shadow                 where candidate models disagreed with the active one\n"
           "  yes / no               accept or drop the reading I asked about\n"
           "  approve                approve the goal waiting for you\n"
           "  cancel                 drop the goal waiting for you\n"
           "  explain                show the last goal's decisions and context\n"
           "  outbox                 show what left the machine\n"
           "memory:\n"
           "  share <claim> <principal> [until <tick>]  share one of your memory records with a principal\n"
           "  unshare <claim> <principal>  stop sharing one record with a principal\n"
           "  unshare all <principal>  show, then on approve end every grant to that principal\n"
           "  remember <text> [as <kind>] [until <tick>]  keep a note in your memory (of a declared kind)\n"
           "  records count [as <kind>]  only how many live records you hold (of one kind)\n"
           "  records count [as <kind>] since <tick>  only how many of them (of one kind) were recorded at or after a "
           "tick\n"
           "  records count by kind [since <tick>]  how many live records there are (recorded from a tick on), and of "
           "each kind, in one line\n"
           "  records count by kind by use [since <tick>] [unused]  how many of each kind's live records you recalled, "
           "in one "
           "line\n"
           "  records count by use by kind [since <tick>] [unused]  the same, in the other order\n"
           "  records count by use [as <kind>] [unused]  how many live records (of one kind) you recalled and how many "
           "never, "
           "in one line\n"
           "  records count by use since <tick>  the same, only the records recorded at or after a tick\n"
           "  records count by use as <kind> since <tick>  both: one kind's records from a tick on\n"
           "  records [<kind>]       list your memory records (or one kind): kind, when, size, expiry, shares\n"
           "  records [<kind>] by use  list your memory records (or one kind), least recently recalled first\n"
           "  records by use [as <kind>] since <tick>  the same (or one kind), only the records recorded at or after a "
           "tick\n"
           "  records [<kind>] since <tick>  list your memory records (or one kind) recorded at or after a tick\n"
           "  records shared         list only your memory records shared with someone now\n"
           "  records [<kind>] by size  list your memory records (or one kind) largest first\n"
           "  records by size [as <kind>] since <tick>  the same (or one kind), only the records recorded at or after "
           "a tick\n"
           "  records by age [as <kind>] [since <tick>]  list your memory records (or one kind, or from a tick on) "
           "oldest first, with their age in ticks\n"
           "  records expiring before <tick>  list the memory records retention erases before a tick, soonest first\n"
           "  records expiring before <tick> as <kind>  the same, one kind only\n"
           "  usage                  what your memory and scopes hold against their limits\n"
           "  recall <claim>         read one memory record; counts as using it\n"
           "  find <word> [in <scope>] your memory records, then knowledge notes (of one scope), that mention a word; "
           "counts as use\n"
           "  find <word> under <scope> the same, with the notes of a scope and every scope under it\n"
           "  find <word> in memory  your memory records only, not knowledge notes (a scope named memory needs its "
           "id)\n"
           "  find <word> in memory as <kind> the same, one kind of memory record only\n"
           "  find <word> since <tick> the same, only records and notes recorded at or after a tick\n"
           "  find <word> in memory [as <kind>] since <tick> memory records only, recorded at or after a tick\n"
           "  export                 print every memory record of yours, to take them with you\n"
           "  export since <tick>    print only the memory records recorded at or after a tick\n"
           "  export <kind>          print only the memory records of one kind\n"
           "  export <kind> since <tick> print only one kind's records recorded at or after a tick\n"
           "  kinds                  the kinds of memory record you hold, and their rules\n"
           "  kinds by size          the kinds of memory record you hold, the largest in bytes first\n"
           "  kinds by size as <kind> [since <tick>]  one kind's record count and the bytes they take (from a tick "
           "on)\n"
           "  kinds by use           the kinds of memory record you hold, least recently recalled first\n"
           "  kinds by use since <tick>  the same, counting only records recorded at or after a tick\n"
           "  kinds by age           the kinds of memory record you hold, by their oldest record, oldest first\n"
           "  kinds by age since <tick>  the same, counting only records recorded at or after a tick\n"
           "  kinds by age as <kind>  one kind's record count and the ticks of its oldest and newest record\n"
           "  kinds since <tick>     the kinds of the memory records recorded at or after a tick\n"
           "  kinds since <tick> by size  the same, the largest in bytes first\n"
           "  kinds empty            the declared memory kinds that hold no live record\n"
           "  kinds empty since <tick>  the declared kinds with no record recorded at or after a tick\n"
           "  kinds count            only how many kinds your records use, and how many are declared\n"
           "  kinds count since <tick>  the same, counting only records recorded at or after a tick\n"
           "  kinds count by records [nonempty]  each kind's live record count in one line, declared kinds with none "
           "included\n"
           "  kinds count by records since <tick> [nonempty]  the same, counting only records recorded at or after a "
           "tick\n"
           "  kinds count by records by use [since <tick>] [unused]  each kind's recalled-of-live record counts, "
           "declared kinds "
           "included\n"
           "  kinds count by use by records [since <tick>] [unused]  the same, in the other order\n"
           "  kinds count by use     each kind's count of live records you recalled, in one line\n"
           "  kinds count by use since <tick>  the same, counting only records recorded at or after a tick\n"
           "  kinds count by use <kind> [since <tick>] [unused]  one kind's recalled and live record counts, in one "
           "line\n"
           "  kinds empty count [since <tick>]  only how many declared kinds hold no live record (from a tick on)\n"
           "  kinds empty by age     the same, the earliest declared first, with the tick each was declared\n"
           "  kinds empty by age since <tick>  the same, counting only records recorded at or after a tick\n"
           "  declare <kind> [max <bytes>] [predicates <p>...]  declare a memory kind and its rules\n"
           "  unshare <claim>        stop sharing one memory record with everyone, in one Step\n"
           "  shared                 what other principals share with you (never the content)\n"
           "  shared by use          what is shared with you, least recently recalled by you first\n"
           "  shared from <principal>  what one principal shares with you\n"
           "  shared since <tick>    what is shared with you that was recorded at or after a tick\n"
           "  shares [<principal>]   list what you share (or with one principal), and since when\n"
           "  shares [<principal>] by use  list what you share (or with one principal), least recently recalled first\n"
           "  shares [<principal>] since <tick>  list only the grants you made (to one principal) at or after a tick\n"
           "  shares [<principal>] by age  list your live grants (or one principal's) oldest first, with the tick each "
           "was made\n"
           "  shares by age since <tick>  the same, only the grants made at or after a tick\n"
           "  shares count           only how many live grants you made, and to how many principals\n"
           "  shares count <principal>  only how many live grants you made to one principal\n"
           "  shares count [<principal>] since <tick>  the same, only the grants made at or after a tick\n"
           "  shares count by principal [since <tick>]  how many live grants there are (made from a tick on), and to "
           "each principal, in one line\n"
           "  shares count by principal by use [since <tick>] [unused]  how many of each principal's live grants they "
           "recalled, "
           "in one line\n"
           "  shares count by use by principal [since <tick>] [unused]  the same, in the other order\n"
           "  shares count by use [since <tick>] [unused]  how many live grants were recalled and how many never, in "
           "one line\n"
           "  shares count by use <principal> [since <tick>] [unused]  the same, for the grants to one principal only\n"
           "  shares count by expiry [since <tick>]  how many live grants (made from a tick on) end and how many never "
           "do, in one line\n"
           "  shares count by expiry <principal> [since <tick>]  the same, for the grants to one principal only\n"
           "  shares count by expiry by principal [since <tick>] [ending]  each principal's ending and lasting grant "
           "counts, in "
           "one line\n"
           "  shares count by expiry by use [<principal>] [since <tick>]  how many ending and lasting grants were "
           "recalled, in one "
           "line\n"
           "  shares count by use by expiry [<principal>] [since <tick>]  the same, in the other order\n"
           "  shares count by principal by expiry [since <tick>] [ending]  the same, in the other order\n"
           "  shares by principal    count your live grants per principal, with the first to end\n"
           "  shares by principal since <tick>  the same, only the grants made at or after a tick\n"
           "  shares by principal by use  the same, least recently recalled grantee first\n"
           "  shares by principal by use since <tick>  the same, only the grants made at or after a tick\n"
           "  shares expiring before <tick>  list only the grants that end before a tick, soonest first\n"
           "  shares <principal> expiring before <tick>  the same, for one principal's grants only\n"
           "  forget <claim>         show what forgetting a memory record takes; approve runs it\n"
           "  forget all <kind>      show, then on approve forget every record of that kind\n"
           "  forget since <tick>    show, then on approve forget every record recorded from that tick on\n"
           "knowledge:\n"
           "  scopes [<scope>]       list your knowledge scopes (or one subtree), their claims and last use\n"
           "  scopes by use [under <scope>]  list your open knowledge scopes (or one subtree), most recently used "
           "first\n"
           "  scopes by use since <tick>  the same, only the scopes created at or after a tick\n"
           "  scopes by size [under <scope>]  list your open knowledge scopes (or one subtree), most believed claims "
           "first\n"
           "  scopes by size since <tick>  the same, only the scopes created at or after a tick\n"
           "  scopes by age          list your open knowledge scopes, oldest first, with when each was made\n"
           "  scopes by age under <scope>  the same, for one scope and the scopes under it\n"
           "  scopes by age since <tick>  the same, only the scopes created at or after a tick\n"
           "  scopes since <tick>    list only the knowledge scopes created at or after a tick\n"
           "  scopes count           only how many open knowledge scopes you can read\n"
           "  scopes count by notes [under <scope>] [nonempty]  each open scope's (in one subtree) believed note "
           "count, in one "
           "line\n"
           "  scopes count by notes [under <scope>] since <tick> [nonempty]  the same, counting only notes written at "
           "or after a "
           "tick\n"
           "  scopes count by notes by use [under <scope>] [since <tick>] [unread]  each open scope's note count "
           "beside when it "
           "was last read, "
           "in one line\n"
           "  scopes count by use by notes [under <scope>] [since <tick>] [unread]  the same, in the other order\n"
           "  scopes count by use [under <scope>] [since <tick>] [unread]  how many open scopes were read and how many "
           "never, "
           "in one line\n"
           "  scopes count by retractions [under <scope>] [since <tick>] [retracted]  each open scope's (or one "
           "subtree's) "
           "retraction count, with "
           "its note count, in one line\n"
           "  scopes count under <scope>  only how many open scopes are in one subtree, its root included\n"
           "  scopes empty           list the open knowledge scopes that hold nothing but their name\n"
           "  scopes empty since <tick>  list only the empty knowledge scopes created at or after a tick\n"
           "  scopes empty under <scope> list only the empty knowledge scopes in one subtree\n"
           "  scopes empty since <tick> under <scope>  both filters at once\n"
           "  scopes empty by age    the same, oldest first, with the tick each was created (filters may follow)\n"
           "  scopes empty count [since <tick>] [under <scope>]  only how many open scopes (created from a tick "
           "on, in one subtree) hold nothing but their name\n"
           "  rename <scope> <name>  give one of your scopes a new name\n"
           "  scope <name> [under <scope>] [limit <n>]  create a knowledge scope with that name\n"
           "  note <scope> <text>    write a note into one of your scopes\n"
           "  notes <scope> [since <tick>]  the notes believed in a scope (from a tick on), oldest first\n"
           "  notes <scope> count [since <tick>]  only how many notes a scope believes (written from a tick on)\n"
           "  notes <scope> tree count [since <tick>]  only how many notes a scope and every scope under it believe "
           "(written from a tick on)\n"
           "  notes <scope> tree count by scope [since <tick>]  the same per scope of the tree, in one line\n"
           "  notes <scope> by age   the same, with how many ticks ago each note was written\n"
           "  notes <scope> by age since <tick>  the same, only the notes written at or after a tick\n"
           "  notes <scope> tree by age  the same for the scope and every scope under it\n"
           "  notes <scope> tree by age since <tick>  the same, only the notes written at or after a tick\n"
           "  notes <scope> tree     the notes of a scope and of every scope under it\n"
           "  notes <scope> tree since <tick> the same, only the notes written at or after a tick\n"
           "  ask <scope> [<predicate>] [since <tick>]  list what a scope holds (or only that predicate, or since a "
           "tick)\n"
           "  why <claim>            show a claim's evidence: a knowledge claim's, or a memory record's\n"
           "  why scope <scope>      which typed command created a scope, when, and under which scope\n"
           "  retract <claim>        stop believing one of your knowledge claims\n"
           "  retractions <scope> [tree] [all] [since <tick>]  what was retracted in a scope (or its tree), newest "
           "first, and why\n"
           "  retractions count <scope> [tree]  only how many claims of a scope (and the scopes under it) are "
           "retracted\n"
           "  retractions count <scope> [tree] since <tick>  only how many of its (or its tree's) claims were "
           "retracted at or after a tick\n"
           "  retractions count by scope [since <tick>] [retracted]  how many claims are retracted (from a tick on) in "
           "each scope "
           "you can read, in one line\n"
           "  retractions count by scope under <scope> [since <tick>] [retracted]  the same, for one subtree's scopes "
           "only\n"
           "  retractions count by scope by reason [since <tick> | under <scope> [since <tick>]]  each scope's "
           "retractions per reason, in one line\n"
           "  retractions count by reason by scope [since <tick> | under <scope> [since <tick>]]  the same, in the "
           "other order\n"
           "  retractions count by reason [since <tick>]  how many claims are retracted (from a tick on) in every "
           "scope you can read, per reason, in one line\n"
           "  retractions count by reason under <scope> [since <tick>]  the same, for one scope and the scopes under "
           "it\n"
           "  retractions by reason [since <tick>]  count the retractions (from a tick on) in every scope you can "
           "read, per reason\n"
           "  retractions by reason <scope> [since <tick>]  the same counts for one scope (from a tick on)\n"
           "  retractions by reason <scope> tree [since <tick>]  the same counts for a scope and every scope under it\n"
           "  retractions by scope [since <tick>]  count the retractions (from a tick on) in each scope you can read, "
           "most first\n"
           "  retractions by scope under <scope>  the same counts for one subtree only\n"
           "  restore <claim>        believe a claim you retracted again\n"
           "  promote <claim> <scope>  copy one of your memory records into a knowledge scope\n"
           "  close <scope>          show the close of a scope and those under it; approve runs it\n"
           "reviews:\n"
           "  reviews                what has gone unused and could be dropped (only suggested)\n"
           "  keep <n>               keep item n of reviews; it is not suggested again until used\n"
           "  snooze <n> <ticks>     hide item n of reviews for that many ticks\n"
           "  kept                   list what you kept or snoozed\n"
           "  reconsider <n>         take back keeping item n of kept\n"
           "  drop <n>               show the step that drops item n of reviews; approve runs it\n"
           "history:\n"
           "  history [<n>]          list your intents and typed commands (or the last n commands)\n"
           "  history <command> [since <tick>]  only one typed command's entries (from a tick on)\n"
           "  history since <tick>   list only the typed commands from that tick on\n"
           "  history refused [since <tick>] list only the typed commands the Governor refused, in whole or part\n"
           "  history refused <command> list only the refused entries of one typed command\n"
           "  history refused <n>    list only the last n refused typed commands\n"
           "  history refused by reason [<command>] [since <tick>]  count the kept refused typed commands (of one "
           "command, from a tick on) per denial reason\n"
           "  history count [refused] [since <tick>]  only how many typed commands (or refused ones) reached the "
           "Governor (from a tick on)\n"
           "  history count refused <command> [since <tick>]  only how many of one command's entries were refused\n"
           "  history count by command [since <tick>]  how many typed commands there are (from a tick on), and of each "
           "command, in one line\n"
           "  history count by command refused [since <tick>]  how many typed commands were refused (from a tick "
           "on), and of each command, in one line\n"
           "  history count by command by verdict [refused] [since <tick>]  each command's refused count beside its "
           "total, in "
           "one line\n"
           "  history count by verdict by command [refused] [since <tick>]  the same, in the other order\n"
           "  history count by reason  how many refusals of kept typed commands there are per denial reason, in one "
           "line\n"
           "  history count by verdict [since <tick>]  how many typed commands were allowed and refused, in one line\n"
           "  history count by verdict <command> [since <tick>]  the same, for one command only\n"
           "  history names          the command names history holds, with how many entries are kept and let go\n"
           "  history names refused  only the command names with refused entries, and how many, kept and let go\n"
           "  history names [refused] since <tick>  the same, counting only the kept entries typed at or after a tick\n"
           "  history names by verdict [since <tick>]  each command name's kept entries (typed from a tick on) the "
           "Governor allowed and refused\n"
           "  history names by verdict <command>  the same, for one command only\n"
           "  history names by verdict refused  only the names with refused kept entries\n"
           "  history names count    only how many command names history holds, kept and let go, in one line\n"
           "  history names count since <tick>  only how many names have kept entries typed at or after a tick\n"
           "  history names refused <command> [since <tick>]  one command's refused entries, kept and let go (kept "
           "ones from a tick on)\n"
           "  history names <command> [since <tick>]  one command's kept and let-go entries (kept ones from a tick "
           "on)\n"
           "  history by command     count your typed commands per command name, and the refused ones\n"
           "  history by command since <tick>  the same, only the commands typed at or after a tick\n"
           "  history by command <command> [since <tick>]  the same, for one command's entries only (from a tick on)\n"
           "  history by command refused [since <tick>]  only the command names with refusals (from a tick on), most "
           "refused first\n"
           "  history by verdict refused  only the refused typed commands, grouped by command\n"
           "  history by verdict <n>  the same as history by verdict, only the last n of each section\n"
           "  history by verdict [<command>] [since <tick>]  list your kept typed commands (of one command, from a "
           "tick "
           "on), allowed ones then "
           "refused ones\n"
           "audit:\n"
           "  audit count [refused] [<contract>] [since <tick>]  only how many decisions (or Denied ones) the audit "
           "log holds (for one contract, from a tick on)\n"
           "  audit count by verdict [since <tick>]  how many decisions there are (from a tick on), and of each "
           "verdict, in one line\n"
           "  audit count by verdict <contract> [since <tick>]  the same, for one contract's decisions only\n"
           "  audit count by verdict by contract [<prefix>] [since <tick>] [denied]  each contract's Denied count "
           "beside its "
           "decision "
           "count, in one line\n"
           "  audit count by contract [since <tick>]  how many decisions there are (from a tick on), and for each "
           "contract, in one line\n"
           "  audit count by contract refused [since <tick>]  how many Denied decisions there are (from a tick "
           "on), and for each contract, in one line\n"
           "  audit count by contract by verdict [<prefix>] [since <tick>] [denied]  each contract's verdict counts, "
           "in one "
           "line\n"
           "  audit [contract|prefix.]  verify the audit chain, or list a contract's (or prefix's) decisions\n"
           "  audit <contract|prefix.> since <tick>  the same decisions, only those recorded at or after a tick\n"
           "  audit since <tick>     list the decisions recorded at or after a tick\n"
           "  audit refused [since <tick>] [<contract>] list only the decisions the Governor Denied\n"
           "                         (from a tick on, for one contract, or both)\n"
           "  audit refused by reason  count the Denied decisions per denial reason\n"
           "  audit refused by reason <contract> [since <tick>]  the same, for one contract's Denied decisions only\n"
           "  audit refused by contract  count the Denied decisions per contract\n"
           "  audit by contract [since <tick>]  count every decision (or those from a tick on) per contract, by "
           "verdict\n"
           "  audit refused by reason|contract since <tick>  the same counts, only from a tick on\n"
           "  audit by verdict [since <tick>]  count every decision (or those from a tick on) per verdict\n"
           "  audit by verdict <contract> [since <tick>]  the same, for one contract's decisions only (from a tick "
           "on)\n"
           "  audit by verdict denied [since <tick>]  only the contracts with Denied decisions (from a tick on), most "
           "first\n"
           "session:\n"
           "  help [command]         this list, or one command's usage, changes and contracts\n"
           "  help [<command>] count  every count command (or one command's), in one place\n"
           "  help [<command>] count <words>  only the count commands whose form holds the words\n"
           "  help headings [<words>]  each heading of this list, how many forms it holds (that hold the words) and "
           "its first\n"
           "  help headings count    only how many headings and forms this list has, in one line\n"
           "  help count headings count  only how many count forms this list has, and under how many headings\n"
           "  help [<command>] count headings  how many count forms (of one command) each heading of this list holds\n"
           "  help count headings <words>  the same, counting only the count forms that hold the words\n"
           "  help <heading>: count [<words>]  only the count forms under one heading of this list (that hold the "
           "words)\n"
           "  quit                   leave\n";
}

std::string Shell::complete(std::string_view prefix) {
    // The prefix is the user's own words; the active "completer" judge only proposes the rest.
    core::Claim typed{};
    typed.predicate = "command_prefix";
    typed.object = std::string(prefix);
    typed.owner = kUser;
    typed.status = core::EpistemicStatus::UserAsserted;
    const core::ContextView view({typed}, nn::CommandCompleter::kCost);
    const auto proposed = models_.registry().judge("completer", view, nn::CommandCompleter::kCost);
    const auto model = models_.registry().active("completer");
    if (!model) {
        return "no suggestion for that prefix\n";
    }
    // Candidates run in shadow on the same view, even when the active model refuses: their answers
    // are only logged where they differ, and only the active model's answer is ever suggested.
    const auto answer = [prefix](const auto& r) {
        return r ? std::string(prefix) + r->value : std::string("(no answer)");
    };
    for (auto& s : models_.registry().shadow("completer", view, nn::CommandCompleter::kCost)) {
        if (static_cast<bool>(s.result) != static_cast<bool>(proposed) ||
            (s.result && s.result->value != proposed->value)) {
            shadow_log_.push_back(ShadowDisagreement{.prefix = std::string(prefix),
                                                     .active = *model,
                                                     .active_text = answer(proposed),
                                                     .candidate = std::move(s.model),
                                                     .candidate_text = answer(s.result)});
        }
    }
    // The words the help lines allow next, found deterministically beside the model's guess (M2.509).
    std::string next = next_words_from_help(prefix);
    // In a history form, a `<command>` is best one history holds: those are named too (M2.526).
    if (const std::string names = command_names();
        prefix.starts_with("history ") && next.contains("<command>") && !names.empty()) {
        next.append("commands history holds:").append(names.substr(0, names.size() - 1)).append("\n");
    }
    if (!proposed) {
        return "no suggestion for that prefix\n" + next;
    }
    // A proposal only: the user types the line themselves if they want it.
    return std::format("suggestion: {}{}  (confidence {:.2f}, model {:016x} completer v{}; not run)\n", prefix,
                       proposed->value, proposed->confidence.value_or(0.0F), proposed->judge.v, model->version) +
           next;
}

namespace {

// The words of a line, split at spaces.
std::vector<std::string> split_words(std::string_view text) {
    std::vector<std::string> out;
    for (std::size_t at = 0; at < text.size();) {
        const std::size_t end = std::min(text.find(' ', at), text.size());
        if (end > at) {
            out.emplace_back(text.substr(at, end - at));
        }
        at = end + 1;
    }
    return out;
}

// Whether the typed words match the form's first words: each the same word, or a
// `<placeholder>` unless it is itself one of the help's literal words (so "history by " is not
// read as a <n>).
bool typed_match(const std::vector<std::string>& words, const std::vector<std::string>& typed,
                 const std::set<std::string, std::less<>>& literal) {
    if (words.size() < typed.size()) {
        return false;
    }
    for (std::size_t i = 0; i < typed.size(); ++i) {
        if (words[i] != typed[i] && (!words[i].starts_with('<') || literal.contains(typed[i]))) {
            return false;
        }
    }
    return true;
}

// The word a form allows after the typed words of `head` (every one of them finished), or "" if
// the form does not start with them.
std::string word_after(std::string_view form, std::string_view head,
                       const std::set<std::string, std::less<>>& literal) {
    const auto typed = split_words(head);
    auto words = split_words(form);
    if (words.size() <= typed.size() || !typed_match(words, typed, literal)) {
        return {};
    }
    return std::move(words[typed.size()]);
}

// Whether the typed words of `head` are the whole form (M2.518).
bool whole_form(std::string_view form, std::string_view head, const std::set<std::string, std::less<>>& literal) {
    const auto typed = split_words(head);
    const auto words = split_words(form);
    return !typed.empty() && words.size() == typed.size() && typed_match(words, typed, literal);
}

}  // namespace

std::vector<std::string> Shell::help_form_variants(std::string_view form) {
    // Every way to read a help form's optional `[...]` parts: the first part is read with its
    // words (its own optional parts read the same way), then without it, and so on (M2.512).
    std::vector<std::string> out;
    std::vector<std::string> todo{std::string(form)};  // a stack, so the "with" reading comes out first
    while (!todo.empty()) {
        std::string f = std::move(todo.back());
        todo.pop_back();
        const std::size_t open = f.find('[');
        std::size_t close = open;
        for (std::size_t depth = 0; close < f.size(); ++close) {
            if (f[close] == '[') {
                ++depth;
            } else if (f[close] == ']' && --depth == 0) {
                break;
            }
        }
        if (open == std::string::npos || close >= f.size()) {
            out.push_back(std::move(f));  // no optional part left (or an unclosed one: read as it is)
            continue;
        }
        std::string without = f.substr(0, open);
        without.append(f, close + 1);
        std::string with = f.substr(0, open);
        with.append(f, open + 1, close - open - 1).append(f, close + 1);
        todo.push_back(std::move(without));
        todo.push_back(std::move(with));
    }
    return out;
}

std::string Shell::next_words_from_help(std::string_view prefix) {
    // Each help line's command text (before its two-space gap) that starts with the prefix gives
    // the word after it; listed once each, in help order (M2.509). Only for a prefix ending in a
    // space, so the word before it is complete. Without one, the last word is unfinished: only
    // the literal words that start with it are listed (M2.511).
    if (prefix.empty()) {
        return {};
    }
    const std::size_t cut = prefix.rfind(' ') == std::string_view::npos ? 0 : prefix.rfind(' ') + 1;
    const std::string_view partial = prefix.substr(cut);
    prefix = prefix.substr(0, cut);
    const std::string all = help();
    // A heading of several words typed after `help ` stands for the form's `<heading>:` (M2.538).
    std::string typed_head(prefix);
    for (std::size_t at = 0; at < all.size();) {
        const std::size_t end = all.find('\n', at);
        const std::string line = all.substr(at, end - at);
        at = end == std::string::npos ? all.size() : end + 1;
        if (line.ends_with(':') && !line.starts_with(' ') && typed_head.starts_with("help " + line + " ")) {
            typed_head = "help <heading>: " + typed_head.substr(6 + line.size());
            break;
        }
    }
    prefix = typed_head;
    std::vector<std::string> forms;
    for (std::size_t at = 0; at < all.size();) {
        const std::size_t end = all.find('\n', at);
        const std::string line = all.substr(at, end - at);
        at = end == std::string::npos ? all.size() : end + 1;
        if (line.starts_with("  ")) {
            // Each form counts once with and once without each optional `[...]` part (M2.512).
            std::ranges::move(help_form_variants(line.substr(2, line.find("  ", 2) - 2)), std::back_inserter(forms));
        }
    }
    std::set<std::string, std::less<>> literal_words;
    for (const std::string& form : forms) {
        for (std::string& w : split_words(form)) {
            if (!w.starts_with('<')) {
                literal_words.insert(std::move(w));
            }
        }
    }
    std::vector<std::string> words;
    for (const std::string& form : forms) {
        std::string word = word_after(form, prefix, literal_words);
        const bool unfinished_match = partial.empty() || (word.starts_with(partial) && !word.starts_with('<'));
        if (!word.empty() && unfinished_match && std::ranges::find(words, word) == words.end()) {
            words.push_back(std::move(word));
        }
    }
    // After `help `, each heading of the full help may come next too, as `help <heading>:` takes it
    // (M2.516); a heading of several words is offered whole.
    // With no word begun, the headings are one `<heading>:` placeholder, named on a line of their
    // own, so the next-word line stays short (M2.532).
    std::string headings;
    if (prefix == "help ") {
        for (std::size_t at = 0; at < all.size();) {
            const std::size_t end = all.find('\n', at);
            std::string line = all.substr(at, end - at);
            at = end == std::string::npos ? all.size() : end + 1;
            // A heading with no lines of its own (as `help headings` leaves out) is not offered.
            if (line.ends_with(':') && !line.starts_with(' ') && line.starts_with(partial) &&
                all.compare(at, 2, "  ") == 0) {
                if (partial.empty()) {
                    headings.append(headings.empty() ? "" : ", ").append(line);
                } else {
                    words.push_back(std::move(line));
                }
            }
        }
        if (!headings.empty()) {
            words.emplace_back("<heading>:");
        }
    }
    // A `<placeholder>` is not a word to type: it is named apart from the literal words (M2.510).
    std::string literal;
    std::string placeholders;
    for (const auto& word : words) {
        std::string& into = word.starts_with('<') ? placeholders : literal;
        into.append(into.empty() ? "" : ", ").append(word);
    }
    if (literal.empty() && placeholders.empty()) {
        // The typed words are a whole form that nothing may follow (M2.518).
        if (partial.empty() &&
            std::ranges::any_of(forms, [&](const std::string& f) { return whole_form(f, prefix, literal_words); })) {
            return "no form continues here: the typed words are a whole help form\n";
        }
        // Nothing in the help starts this way: said, not left blank (M2.523).
        return "no help form starts with these words; type help\n";
    }
    // A `<command>` stands for one of the shell's command names: they are named beside it, in
    // help order (M2.520).
    if (std::ranges::find(words, "<command>") != words.end()) {
        std::string names;
        std::set<std::string, std::less<>> seen;
        for (const std::string& form : forms) {
            const std::string name = form.substr(0, form.find(' '));
            if (!name.empty() && !name.ends_with(':') && seen.insert(name).second) {
                names.append(names.empty() ? "" : ", ").append(name);
            }
        }
        const std::size_t at = placeholders.find("<command>") + 9;
        placeholders.insert(at, " (one of: " + names + ")");
    }
    std::string out = partial.empty() ? std::string("next words from help: ")
                                      : std::format("words from help that finish \"{}\": ", partial);
    out.append(literal.empty() ? "(none)" : literal);
    if (!placeholders.empty()) {
        out.append("; or one of your own: ").append(placeholders);
    }
    out.append("\n");
    if (!headings.empty()) {
        out.append("<heading>: is one of: ").append(headings).append("\n");
    }
    return out;
}

std::string Shell::shadow() const {
    if (shadow_log_.empty()) {
        return "no shadow disagreements\n";
    }
    std::string out = std::format("{} shadow disagreement{} (candidates are never suggested or run):\n",
                                  shadow_log_.size(), shadow_log_.size() == 1 ? "" : "s");
    for (const ShadowDisagreement& d : shadow_log_) {
        out += std::format("  '{}': {} v{} '{}' but {} v{} '{}' (model {:016x})\n", d.prefix, d.active.name,
                           d.active.version, d.active_text, d.candidate.name, d.candidate.version, d.candidate_text,
                           d.candidate.id.v);
    }
    return out;
}

std::expected<core::JudgeId, nn::ModelFileRegistration> Shell::add_completer_file(std::uint32_t version,
                                                                                  std::span<const std::uint8_t> file) {
    auto loaded = nn::load_completer_file(file);
    if (!loaded) {
        return std::unexpected(loaded.error());
    }
    if (auto added = models_.add("completer", version, loaded->id, std::move(loaded->judge)); !added) {
        return std::unexpected(added.error() == nn::RegistryError::DuplicateId
                                   ? nn::ModelFileRegistration::DuplicateId
                                   : nn::ModelFileRegistration::DuplicateVersion);
    }
    return loaded->id;
}

std::string Shell::list_models() const {
    std::string out;
    for (const nn::ModelInfo& m : models_.registry().list()) {
        const auto active = models_.registry().active(m.name);
        out += std::format("  {} v{} {:016x}{}\n", m.name, m.version, m.id.v,
                           active && active->id == m.id ? " (active)" : "");
    }
    for (const core::Claim& c : models_.history()) {
        const auto name = std::string_view(c.predicate).substr(std::string_view("model.active:").size());
        const auto space = c.object.find(' ');
        const auto hash_end = c.object.find(' ', space + 1);
        out += std::format("  {} v{} activated by step {}{}\n", name, c.object.substr(0, space), c.provenance.step.v,
                           hash_end == std::string::npos ? std::string() : " (" + c.object.substr(hash_end + 1) + ")");
    }
    return out;
}

std::string Shell::use_model(std::string_view name, std::uint32_t version) {
    if (!models_.registry().id_of(name, version)) {
        return std::format("no version {} of {}\n", version, name);
    }
    // A quality gate, not authority (M5.47b, agreed with the core track): a completer must pass the
    // held-out lines before the shell proposes it at all. The score and the set it was scored on go
    // into the Step's payload and the Claim, so the audit shows why the swap was allowed.
    std::string evidence;
    std::string scored;
    if (name == "completer") {
        const nn::EvalScore score = nn::evaluate_completer([&](std::string_view line) -> std::optional<std::string> {
            core::Claim typed{};
            typed.predicate = "command_prefix";
            typed.object = std::string(line);
            typed.owner = kUser;
            typed.status = core::EpistemicStatus::UserAsserted;
            const core::ContextView view({typed}, nn::CommandCompleter::kCost);
            auto r = models_.registry().judge_version(name, version, view, nn::CommandCompleter::kCost);
            return r ? std::optional<std::string>(std::move(r->value)) : std::nullopt;
        });
        if (!score.passes()) {
            return std::format("{} v{} scored {}/{} on the held-out lines (floor {}); not activated\n", name, version,
                               score.correct, score.total, score.floor);
        }
        evidence = std::format("eval {}/{} floor {} set {:016x}", score.correct, score.total, score.floor,
                               nn::completer_eval_set_hash());
        scored = std::format("; scored {}/{} (floor {})", score.correct, score.total, score.floor);
    }
    const core::StepId step{kActivationSteps + ++next_activation_};
    auto proposal = models_.propose_activate(name, version, step, core::JudgeId{}, core::Budget{1, 0, 0}, evidence);
    if (!proposal) {
        return std::format("no version {} of {}\n", version, name);
    }
    // Typed by the user at this console: the user's own approval, for this Step only. The Governor
    // still checks the capability and audits its decision.
    auto auth = governor_.authorize(*proposal, caps_, kBudget, core::UserApproval{step, kUser});
    if (!auth) {
        return std::format("the governor refused to activate {} v{}\n", name, version);
    }
    const nn::ChangeMeta meta{.id = core::ClaimId{step.v},
                              .subject = kModelsObject,
                              .step = step,
                              .owner = kUser,
                              .at = ++now_,
                              .status = core::EpistemicStatus::UserAsserted,
                              .confidence = std::nullopt,
                              .label = core::kTrusted};
    if (auto claim = models_.commit(governor_, *auth, meta); !claim) {
        return std::format("could not activate {} v{}\n", name, version);
    }
    const auto active = models_.registry().active(name);
    return std::format("{} v{} is active (model {:016x}), step {}{}\n", name, version, active ? active->id.v : 0,
                       step.v, scored);
}

std::string Shell::list() const {
    std::string out;
    for (std::uint64_t i = 1; i <= kObjects; ++i) {
        const auto content = store_.get(core::ObjectId{i});
        out += "  object#" + std::to_string(i) + "  " + (content ? *content : std::string("(deleted)")) + "\n";
    }
    return out;
}

std::string Shell::run(std::string_view verb, std::string_view object) {
    const auto id = number(object);
    if (!id) {
        return "usage: do <verb> <object id>\n";
    }
    // Typed by the user at this console, so it is recorded as the user's own assertion.
    const auto recorded = intents_.record(kUser, core::ObjectId{*id}, verb, ++now_);
    if (!recorded) {
        return "usage: do <verb> <object id>\n";
    }
    return run_recorded(*recorded);
}

std::string Shell::run_recorded(core::ClaimId recorded) {
    const core::Claim* recorded_intent = intents_.find(recorded);
    if (recorded_intent == nullptr) {
        return "internal error: intent not recorded\n";
    }
    const core::Claim& intent = *recorded_intent;
    if (const auto* waiting = std::get_if<Pending>(&waiting_)) {
        // Kept in history, but not run: the goal waiting for approval comes first.
        return "goal #" + std::to_string(waiting->goal.id().v) +
               " is waiting for approval; type approve or cancel first\n";
    }
    if (auto busy = refuse_if_waiting()) {
        return *busy;
    }

    const core::GoalId goal_id{next_goal_++};
    explain_from_ = log_.entries().size();
    push_typed(Typed{now_, {}, explain_from_});  // a goal's decisions are not a typed command's
    explain_before_.clear();
    last_context_.clear();
    last_proposal_.clear();
    core::Goal goal{goal_id, kUser};
    // Only an intent that runs goes into Memory, and its recording counts among its goal's decisions.
    if (!remember(intent)) {
        return "internal error: intent not remembered\n";
    }
    if (const core::Claim* dest = destination_of(intent.id); dest != nullptr && !remember(*dest)) {
        return "internal error: destination not remembered\n";
    }

    planning::RulePlanner planner{core::JudgeId{1}, goal_id, rules_};
    planning::AskUserJudge asker{core::JudgeId{2}};
    const auto assembled = view_of(intent.id, goal_id);
    if (!assembled) {
        return "internal error: no context for this intent\n";
    }
    const core::ContextView& view = *assembled;
    std::string out;
    std::optional<core::Digest> shown;
    if (auto plan = planner.judge(view, kBudget)) {
        shown = core::plan_digest(plan->value);
        out += "plan for goal #" + std::to_string(goal_id.v) + ":\n";
        for (const auto& s : plan->value.steps) {
            for (const auto& e : s.effects) {
                out +=
                    "  " + std::to_string(s.id.v) + ". " + e.contract + " object#" + std::to_string(e.target.v) + "\n";
            }
        }
    }
    const auto result = sim::run_goal(goal, planner, asker, view, governor_, executor_, caps_, kBudget);
    if (result.outcome == sim::Outcome::Completed) {
        return out + "completed (" + std::to_string(result.steps_committed) + " steps)\n";
    }
    if (goal.state() == core::GoalState::AwaitingApproval && shown) {
        waiting_ = Pending{.goal = goal,
                           .intent = intent.id,
                           .shown = *shown,
                           .explain_from = explain_from_,
                           .explain_to = log_.entries().size(),
                           .proposal = {}};
    }
    return out + result.question->text +
           (std::holds_alternative<Pending>(waiting_) ? " Type approve to go ahead.\n" : "\n");
}

std::string Shell::approve() {
    // Whatever waited is taken out first: approve runs it at most once, whatever happens next.
    Waiting waited = std::exchange(waiting_, std::monostate{});
    if (const auto* close = std::get_if<PendingClose>(&waited)) {
        const PendingClose& c = *close;
        const auto plan = knowledge_.close_tree_plan(caps_, c.scope, c.goal, c.first);
        if (!plan || core::plan_digest(plan->plan) != c.shown) {
            return "knowledge scope#" + std::to_string(c.scope.v) + " changed since you saw it; nothing ran\n";
        }
        explain_as("close: knowledge scope#" + std::to_string(c.scope.v));
        return run_close(c.scope, c.goal, c.first, core::ClaimId{kCloseRetractions + (next_close_ << 16)});
    }
    if (const auto* forget = std::get_if<PendingForget>(&waited)) {
        return approve_forget(*forget);
    }
    if (const auto* all = std::get_if<PendingForgetAll>(&waited)) {
        return approve_forget_all(*all);
    }
    if (const auto* unshare = std::get_if<PendingUnshareAll>(&waited)) {
        return approve_unshare_all(*unshare);
    }
    if (const auto* drop = std::get_if<PendingDrop>(&waited)) {
        return approve_drop(*drop);
    }
    auto* goal = std::get_if<Pending>(&waited);
    if (goal == nullptr) {
        return "nothing is waiting for approval\n";
    }
    Pending p = std::move(*goal);
    if (explain_from_ != p.explain_from || !explain_before_.empty()) {
        // A typed command moved explain while this goal waited: explain this goal again, its own
        // records before it waited and from this approval on, never the command's (M2.121).
        explain_before_ = {{p.explain_from, p.explain_to}};
        explain_from_ = log_.entries().size();
        last_proposal_ = p.proposal;
    }
    planning::RulePlanner planner{core::JudgeId{1}, p.goal.id(), rules_};
    planning::AskUserJudge asker{core::JudgeId{2}};
    const auto assembled = view_of(p.intent, p.goal.id());
    if (!assembled) {
        return "internal error: no context for this intent\n";
    }
    const core::ContextView& view = *assembled;
    // The user approved the plan they were shown; never let that approval cover a different one.
    const auto plan = planner.judge(view, kBudget);
    if (!plan || core::plan_digest(plan->value) != p.shown) {
        return "the plan changed since you saw it; state the intent again\n";
    }
    // The approval is the user's own, typed at this console, for this goal only.
    push_typed(Typed{now_, {}, log_.entries().size()});  // the goal's, not a typed command's
    const auto result = sim::run_goal(p.goal, planner, asker, view, governor_, executor_, caps_, kBudget, kUser);
    if (result.outcome == sim::Outcome::Completed) {
        return "approved; completed (" + std::to_string(result.steps_committed) + " steps)\n";
    }
    return result.question->text + "\n";
}

std::string Shell::say(std::string_view request) {
    const nn::IntentParser& p = parser();
    const nn::ParsedIntent parsed = p.parse(request);
    planning::IntentDraft draft{.verb = {},
                                .object = parsed.slots.object,
                                .about = {},
                                .suggested_by = core::JudgeId{p.model_hash()},
                                .destination = parsed.slots.destination,
                                .goal = parsed.slots.goal};
    const bool has_destination = !parsed.slots.destination.empty();
    if (has_destination && parsed.kind != nn::IntentKind::Organize && parsed.kind != nn::IntentKind::Cancel) {
        // Only `move` acts on a destination: never offer a reading whose destination the plan would ignore.
        return "I can only move one object into another; say what to do with '" + parsed.slots.object + "' alone\n";
    }
    switch (parsed.kind) {
        case nn::IntentKind::Find: draft.verb = "read"; break;
        case nn::IntentKind::Organize: draft.verb = has_destination ? "move" : "archive"; break;
        case nn::IntentKind::Cancel: draft.verb = "cancel"; break;
        case nn::IntentKind::Status: return "that sounds like a status question; try ls or history\n";
        case nn::IntentKind::Explain: return "that sounds like a why question; try explain\n";
    }
    auto resolution = planning::resolve(draft, [this](std::string_view n) { return lookup(n); });
    if (auto* q = std::get_if<planning::Question>(&resolution)) {
        return q->text + "\n";
    }
    std::string text;
    if (auto* c = std::get_if<planning::Confirmation>(&resolution)) {
        text = c->question.text;
        awaiting_ = std::move(*c);
    } else {
        auto& cmd = std::get<planning::GoalCommand>(resolution);
        text = cmd.question.text;
        awaiting_ = std::move(cmd);
    }
    return text + " (yes/no)\n";
}

std::string Shell::answer(bool yes) {
    if (!awaiting_) {
        return "nothing to confirm\n";
    }
    auto reading = std::move(*awaiting_);
    awaiting_.reset();
    if (!yes) {
        return "dropped; nothing recorded\n";
    }
    if (const auto* c = std::get_if<planning::Confirmation>(&reading)) {
        // The user said yes at this console: only now does the reading become their intent.
        const auto recorded = planning::confirm(intents_, kUser, *c, ++now_);
        if (!recorded) {
            return "could not record that intent\n";
        }
        const auto goals_before = next_goal_;
        std::string out = run_recorded(*recorded);
        // Attribute only a goal that actually started; a blocked intent leaves explain as it was.
        if (c->question.suggested_by && next_goal_ != goals_before) {
            last_proposal_ = std::format("you confirmed \"{}\", proposed by model {:016x}", c->question.text,
                                         c->question.suggested_by->v);
            if (auto* waiting = std::get_if<Pending>(&waiting_)) {
                waiting->proposal = last_proposal_;
            }
        }
        return out;
    }
    const auto& cmd = std::get<planning::GoalCommand>(reading);
    auto* waiting = std::get_if<Pending>(&waiting_);
    if (waiting == nullptr || waiting->goal.id() != cmd.goal) {
        return "no goal #" + std::to_string(cmd.goal.v) + " of yours is waiting\n";
    }
    if (!planning::apply(waiting->goal, kUser, cmd)) {
        return "goal #" + std::to_string(cmd.goal.v) + " cannot be cancelled\n";
    }
    waiting_ = std::monostate{};
    return "goal #" + std::to_string(cmd.goal.v) + " cancelled; nothing ran\n";
}

std::vector<core::ObjectId> Shell::lookup(std::string_view name) const {
    const std::string want = lower(name);
    std::string_view digits = want;
    if (digits.starts_with("object#")) {
        digits.remove_prefix(7);
    }
    if (const auto id = number(digits)) {
        if (*id <= kObjects && store_.get(core::ObjectId{*id})) {
            return {core::ObjectId{*id}};
        }
        return {};
    }
    std::vector<core::ObjectId> out;
    for (std::uint64_t i = 1; i <= kObjects; ++i) {
        const auto content = store_.get(core::ObjectId{i});
        if (!content || want.empty()) {
            continue;
        }
        const std::string have = lower(*content);
        if (have == want || have.ends_with(" " + want)) {
            out.push_back(core::ObjectId{i});
        }
    }
    return out;
}

bool Shell::remember(const core::Claim& intent) {
    const core::StepSpec spec{core::StepId{intent.id.v},
                              "remember the intent",
                              {core::Effect{core::Operation::Create, kMemorySpace,
                                            core::ContentRef::of(services::MemoryService::payload_for(intent.id)),
                                            core::Reversibility::Reversible, intent.label, "memory.record"}},
                              core::Budget{1, 0, 0}};
    // Typed by the user at this console: the user's own approval, for this record only.
    auto auth = governor_.authorize(core::Proposal<core::StepSpec>{spec, {}, {intent.id}, intent.label, {}, {}}, caps_,
                                    kBudget, core::UserApproval{spec.id, kUser});
    return auth && memory_.record(*auth, intent, "intent").has_value();
}

std::optional<core::ContextView> Shell::view_of(core::ClaimId intent, core::GoalId goal) {
    services::ContextQuery q;
    q.memory_spaces = {kMemorySpace};
    q.now = now_;
    q.budget = kViewBudget;
    q.only = {intent};
    if (const core::Claim* dest = destination_of(intent); dest != nullptr) {
        q.only.push_back(dest->id);  // the planner needs the user's destination for a `move` (M5.36b)
    }
    const auto id = context_.assemble(caps_, goal, core::StepId{}, q);
    if (!id) {
        return std::nullopt;
    }
    std::optional<core::ContextView> out;
    if (const core::ContextView* v = context_.view(*id); v != nullptr && !v->claims().empty()) {
        out = *v;
    }
    if (const auto* why = context_.explain(*id); why != nullptr) {
        last_context_ = *why;
    }
    (void)context_.release(*id);
    return out;
}

const core::Claim* Shell::destination_of(core::ClaimId intent) const {
    const std::string of = std::to_string(intent.v);
    for (std::uint64_t i = 1; i <= intents_.size(); ++i) {
        const core::Claim* c = intents_.find(core::ClaimId{i});
        if (c != nullptr && c->predicate == "intent.destination" && c->object == of) {
            return c;
        }
    }
    return nullptr;
}

std::string Shell::cancel() {
    const Waiting waited = std::exchange(waiting_, std::monostate{});
    if (std::holds_alternative<PendingForget>(waited)) {
        return "forget cancelled; nothing ran\n";
    }
    if (std::holds_alternative<PendingClose>(waited)) {
        return "close cancelled; nothing ran\n";
    }
    if (std::holds_alternative<PendingForgetAll>(waited)) {
        return "forget cancelled; nothing ran\n";
    }
    if (std::holds_alternative<PendingUnshareAll>(waited)) {
        return "unshare cancelled; nothing ran\n";
    }
    if (std::holds_alternative<PendingDrop>(waited)) {
        return "drop cancelled; nothing ran\n";
    }
    if (const auto* goal = std::get_if<Pending>(&waited)) {
        return "goal #" + std::to_string(goal->goal.id().v) + " cancelled; nothing ran\n";
    }
    return "nothing is waiting for approval\n";
}

std::optional<std::string> Shell::refuse_if_waiting() const {
    if (std::holds_alternative<std::monostate>(waiting_)) {
        return std::nullopt;
    }
    return "something is waiting for approval; type approve or cancel first\n";
}

std::map<std::string, std::pair<std::size_t, std::size_t>> Shell::command_counts(
    std::optional<core::Instant> since) const {
    // Per command name, how many typed commands reached the Governor and how many of them it
    // refused in whole or part (M2.257), only those typed from `since` on (M2.258).
    const auto& entries = log_.entries();
    std::map<std::string, std::pair<std::size_t, std::size_t>> counts;  // name -> (all, refused)
    for (std::size_t i = 0; i < typed_.size(); ++i) {
        const std::size_t to = i + 1 < typed_.size() ? typed_[i + 1].audit_from : entries.size();
        if (typed_[i].what.empty() || typed_[i].audit_from >= std::min(to, entries.size()) ||
            (since && typed_[i].at < *since)) {
            continue;  // a goal's marker, a command that never reached the Governor, or too early
        }
        bool denied = false;
        for (std::size_t k = typed_[i].audit_from; k < to && k < entries.size(); ++k) {
            denied = denied || entries[k].verdict == core::Verdict::Denied;
        }
        auto& [all, refused] = counts[typed_[i].what.substr(0, typed_[i].what.find(':'))];
        ++all;
        refused += denied ? 1 : 0;
    }
    return counts;
}

std::string Shell::let_go_by_verdict(const std::optional<std::string>& only, bool since) const {
    // The commands the bounded history let go, allowed and refused apart (M2.469); a count from a
    // tick on leaves them out, as their ticks are no longer known.
    if (since) {
        return {};
    }
    std::size_t dropped = typed_dropped_;
    std::size_t refused = typed_dropped_refused_;
    if (only) {
        const auto all = typed_dropped_by_command_.find(*only);
        const auto denied = typed_dropped_refused_by_command_.find(*only);
        dropped = all == typed_dropped_by_command_.end() ? 0 : all->second;
        refused = denied == typed_dropped_refused_by_command_.end() ? 0 : denied->second;
    }
    if (dropped == 0) {
        return {};
    }
    return "; " + std::to_string(dropped) + " earlier let go: " + std::to_string(dropped - refused) + " allowed, " +
           std::to_string(refused) + " refused (audit has them)";
}

std::string Shell::history_refused_by_reason(const std::vector<std::string_view>& w) const {
    // `history refused by reason` (M2.495): the kept typed commands the Governor refused, counted
    // per denial reason (a command refused for two reasons counts under each), most first.
    // One command's refused entries only (M2.496); from a tick on (M2.503).
    std::size_t end = w.size();
    std::optional<core::Instant> since;
    if (end >= 6 && w[end - 2] == "since") {
        const auto tick = w[end - 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[end - 1]);
        if (!tick) {
            return "usage: history refused by reason [<command>] [since <tick>]\n";
        }
        since = core::Instant{*tick};
        end -= 2;
    }
    if (end != 4 && end != 5) {
        return "usage: history refused by reason [<command>] [since <tick>]\n";
    }
    const std::optional<std::string> only = end == 5 ? std::optional<std::string>{std::string(w[4])} : std::nullopt;
    std::string out;
    for (const auto& [reason, n] : refused_reasons(only, since)) {
        out += "  " + reason + ": " + std::to_string(n) + " command" + (n == 1 ? "" : "s") + "\n";
    }
    if (const std::string names = command_names();
        out.empty() && only && !names.empty() && !names.contains(" " + *only + ",")) {
        return "no " + *only + " commands in history; it holds " + names.substr(1, names.size() - 2) + "\n";  // M2.506
    }
    return out.empty()
               ? "the Governor refused none of your " + (only ? *only : std::string("typed")) + " commands still kept" +
                     (since ? " since tick " + std::to_string(*since) : std::string{}) + "\n"
               : out;
}

std::vector<std::pair<std::string, std::size_t>> Shell::refused_reasons(const std::optional<std::string>& only,
                                                                        std::optional<core::Instant> since) const {
    // Kept refused typed commands per denial reason, most first (M2.495, M2.502).
    const auto& entries = log_.entries();
    std::map<std::string, std::size_t, std::less<>> per_reason;
    for (std::size_t i = 0; i < typed_.size(); ++i) {
        const std::size_t to =
            std::min(i + 1 < typed_.size() ? typed_[i + 1].audit_from : entries.size(), entries.size());
        if (typed_[i].what.empty() || (only && !typed_[i].what.starts_with(*only + ":")) ||
            (since && typed_[i].at < *since)) {
            continue;
        }
        std::set<std::string, std::less<>> reasons;
        for (std::size_t k = typed_[i].audit_from; k < to; ++k) {
            if (entries[k].verdict == core::Verdict::Denied) {
                reasons.emplace(name(entries[k].reason));
            }
        }
        for (const auto& reason : reasons) {
            ++per_reason[reason];
        }
    }
    std::vector<std::pair<std::string, std::size_t>> order(per_reason.begin(), per_reason.end());
    std::ranges::stable_sort(order, std::greater<>{}, [](const auto& r) { return r.second; });
    return order;
}

std::string Shell::history_names_command(const std::vector<std::string_view>& words) const {
    // `history names [refused] [since <tick>]` (M2.508, M2.513, M2.517).
    // `history names since <tick> by verdict` is read as `history names by verdict since <tick>`
    // (M2.544).
    std::vector<std::string_view> w = words;
    if (w.size() == 6 && w[2] == "since" && w[4] == "by" && w[5] == "verdict") {
        w = {w[0], w[1], w[4], w[5], w[2], w[3]};
    }
    if ((w.size() == 3 || (w.size() == 5 && w[3] == "since")) && w[2] != "refused" && w[2] != "since" && w[2] != "by" &&
        w[2] != "count") {
        // `history names <command>` (M2.524): one command's kept and let-go entries; from a tick
        // on, its kept entries only (M2.525).
        std::optional<core::Instant> since;
        if (w.size() == 5) {
            const auto tick = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
            if (!tick) {
                return "usage: history names <command> [since <tick>]\n";
            }
            since = core::Instant{*tick};
        }
        const std::string line = "  " + std::string(w[2]) + ": ";
        const std::string all = history_names(false, since);
        if (const std::size_t at = all.starts_with(line) ? 0 : all.find("\n" + line); at != std::string::npos) {
            const std::size_t from = at == 0 ? 0 : at + 1;
            return all.substr(from, all.find('\n', from) + 1 - from);
        }
        const std::string names = command_names();
        if (since && names.contains(" " + std::string(w[2]) + ",")) {
            return "no " + std::string(w[2]) + " commands kept since tick " + std::to_string(*since) + "\n";
        }
        return names.empty() ? std::string("no typed commands in history\n")
                             : "no " + std::string(w[2]) + " commands in history; it holds " +
                                   names.substr(1, names.size() - 2) + "\n";
    }
    if ((w.size() == 4 || (w.size() == 6 && w[4] == "since")) && w[2] == "refused" && w[3] != "since") {
        // `history names refused <command>` (M2.528): one command's refused kept and let-go entries;
        // from a tick on, its refused kept entries only (M2.546).
        std::optional<core::Instant> since;
        if (w.size() == 6) {
            const auto tick = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
            if (!tick) {
                return "usage: history names refused <command> [since <tick>]\n";
            }
            since = core::Instant{*tick};
        }
        const std::string line = "  " + std::string(w[3]) + ": ";
        const std::string all = history_names(true, since);
        if (const std::size_t at = all.starts_with(line) ? 0 : all.find("\n" + line); at != std::string::npos) {
            const std::size_t from = at == 0 ? 0 : at + 1;
            return all.substr(from, all.find('\n', from) + 1 - from);
        }
        return "no refused " + std::string(w[3]) + " commands in history" +
               (since ? " since tick " + std::to_string(*since) : std::string{}) + "\n";
    }
    if ((w.size() == 3 || (w.size() == 5 && w[3] == "since")) && w[2] == "count") {
        // `history names count` (M2.533): how many command names history holds, in one line. From
        // a tick on (M2.539), only the names with kept entries typed then.
        if (w.size() == 5) {
            const auto tick = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
            if (!tick) {
                return "usage: history names count [since <tick>]\n";
            }
            std::size_t kept = 0;
            for (const auto& [name, c] : command_counts(core::Instant{*tick})) {
                kept += c.first > 0 ? 1 : 0;
            }
            return std::format("{} command name{} with kept entries since tick {}\n", kept, kept == 1 ? "" : "s",
                               *tick);
        }
        std::set<std::string, std::less<>> all;
        std::size_t kept = 0;
        for (const auto& [name, c] : command_counts(std::nullopt)) {
            all.insert(name);
            kept += c.first > 0 ? 1 : 0;
        }
        std::size_t let_go = 0;
        for (const auto& [name, n] : typed_dropped_by_command_) {
            all.insert(name);
            let_go += n > 0 ? 1 : 0;
        }
        return std::format("{} command name{} in history: {} with kept entries, {} with let-go ones\n", all.size(),
                           all.size() == 1 ? "" : "s", kept, let_go);
    }
    if ((w.size() == 4 || w.size() == 5 || (w.size() == 6 && w[4] == "since")) && w[2] == "by" && w[3] == "verdict") {
        // One command's line only (M2.537).
        // `refused` keeps only the names with refused kept entries (M2.541).
        const bool refused = w.size() == 5 && w[4] == "refused";
        const std::optional<std::string> only =
            w.size() == 5 && !refused ? std::optional<std::string>(std::string(w[4])) : std::nullopt;
        // `history names by verdict` (M2.521): each name's kept entries the Governor allowed and
        // refused, in one line each; from a tick on, only the entries typed then (M2.536).
        std::optional<core::Instant> since;
        if (w.size() == 6) {
            const auto tick = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
            if (!tick) {
                return "usage: history names by verdict [since <tick>]\n";
            }
            since = core::Instant{*tick};
        }
        std::string out;
        for (const auto& [name, c] : command_counts(since)) {
            if ((since && c.first == 0) || (only && name != *only) || (refused && c.second == 0)) {
                continue;
            }
            out += std::format("  {}: {} allowed, {} refused\n", name, c.first - c.second, c.second);
        }
        if (out.empty() && refused) {
            return "no refused typed commands in history\n";
        }
        if (out.empty() && only) {
            const std::string names = command_names();
            return names.empty()
                       ? std::string("no typed commands in history\n")
                       : "no " + *only + " commands in history; it holds " + names.substr(1, names.size() - 2) + "\n";
        }
        return out.empty() ? "no typed commands in history\n" : out;
    }
    const bool refused_only = w.size() >= 3 && w[2] == "refused";
    const std::size_t rest = refused_only ? 3 : 2;
    if (w.size() == rest) {
        return history_names(refused_only);
    }
    if (w.size() == rest + 2 && w[rest] == "since") {
        const auto since = w[rest + 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[rest + 1]);
        if (since) {
            return history_names(refused_only, core::Instant{*since});
        }
    }
    return "usage: history names [refused] [since <tick>] | history names by verdict | history names <command>\n";
}

std::string Shell::history_names(bool refused_only, std::optional<core::Instant> since) const {
    // `history names` (M2.508): each command name history holds, with how many of its entries are
    // kept (as `history by command` counts them) and how many were let go. `history names refused`
    // (M2.513): only the names with refused entries, counting only those, kept or let go. From a
    // tick on (M2.517) only kept entries count, since history does not know when the let-go ones
    // were typed; a list that may be partial says so, as `history since` does.
    std::map<std::string, std::pair<std::size_t, std::size_t>, std::less<>> per;
    std::set<std::string, std::less<>> all_refused;  // every kept entry refused (M2.531)
    for (const auto& [name, c] : command_counts(since)) {
        if (const std::size_t n = refused_only ? c.second : c.first; n > 0 || (!refused_only && !since)) {
            per[name].first = n;
        }
        if (!refused_only && c.first > 0 && c.second == c.first) {
            all_refused.insert(name);
        }
    }
    if (!since) {
        for (const auto& [name, n] : refused_only ? typed_dropped_refused_by_command_ : typed_dropped_by_command_) {
            if (n > 0 || !refused_only) {
                per[name].second = n;
            }
        }
    }
    std::string out;
    for (const auto& [name, c] : per) {
        out.append("  ").append(name).append(": ").append(std::to_string(c.first));
        out.append(refused_only ? " refused kept" : " kept");
        if (!since) {
            out.append(", ").append(std::to_string(c.second)).append(" let go");
        }
        out.append(all_refused.contains(name) ? " (all refused)\n" : "\n");
    }
    if (since && typed_dropped_last_at_ && *typed_dropped_last_at_ >= *since) {
        out.append("  (commands typed up to tick ").append(std::to_string(*typed_dropped_last_at_));
        out.append(" were let go; this list may miss some since tick ").append(std::to_string(*since));
        out.append("; audit has them)\n");
    }
    if (out.empty()) {
        return std::string(refused_only ? "no refused typed commands in history" : "no typed commands in history") +
               (since ? " since tick " + std::to_string(*since) : std::string{}) + "\n";
    }
    return out;
}

std::string Shell::command_names() const {
    // The command names history holds, kept or let go, as " a, b, c," (M2.504): empty if none.
    std::set<std::string, std::less<>> names;
    for (const Typed& t : typed_) {
        if (!t.what.empty()) {
            names.insert(t.what.substr(0, t.what.find(':')));
        }
    }
    for (const auto& [name, n] : typed_dropped_by_command_) {
        names.insert(name);
    }
    std::string out;
    for (const auto& name : names) {
        out += " " + name + ",";
    }
    return out;
}

std::string Shell::history_by_verdict_command(const std::vector<std::string_view>& w) const {
    // `history by verdict` (M2.484), from a tick on (M2.485).
    // One command's entries only (M2.486).
    const bool one = w.size() >= 4 && w[3] != "since";
    const std::size_t at = one ? 4 : 3;  // where `since <tick>` would start
    const std::optional<std::string> only = one ? std::optional<std::string>{std::string(w[3])} : std::nullopt;
    if (w.size() == 4 && w[3] == "refused") {
        return history_by_verdict(std::nullopt, std::nullopt, true);  // M2.490
    }
    if (const auto last = w.size() == 4 ? number(w[3]) : std::nullopt) {
        return history_by_verdict(std::nullopt, std::nullopt, false,
                                  static_cast<std::size_t>(*last));  // M2.491
    }
    if (w.size() == 4 && w[3].find_first_not_of("0123456789") == std::string_view::npos) {
        return "usage: history by verdict [<n> | refused | <command>] [since <tick>]\n";  // 0 or too large
    }
    if (w.size() == at) {
        return history_by_verdict(std::nullopt, only);
    }
    std::optional<std::uint64_t> tick;
    if (w.size() == at + 2 && w[at] == "since") {
        tick = w[at + 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[at + 1]);
    }
    return tick ? history_by_verdict(core::Instant{*tick}, only)
                : "usage: history by verdict [<command>] [since <tick>]\n";
}

std::string Shell::history_by_verdict(std::optional<core::Instant> since, const std::optional<std::string>& only,
                                      bool refused_only, std::optional<std::size_t> last) const {
    // `history by verdict` (M2.484): the kept typed commands, allowed ones then those the Governor
    // refused in whole or part, as `history count by verdict` counts them.
    const auto& entries = log_.entries();
    std::vector<std::string> allowed_lines;
    std::vector<std::string> refused_lines;
    std::size_t n_allowed = 0;
    std::size_t n_refused = 0;
    std::map<std::string, std::string, std::less<>> by_command;
    for (std::size_t i = 0; i < typed_.size(); ++i) {
        const std::size_t to = i + 1 < typed_.size() ? typed_[i + 1].audit_from : entries.size();
        if (typed_[i].what.empty() || typed_[i].audit_from >= std::min(to, entries.size()) ||
            (since && typed_[i].at < *since) || (only && !typed_[i].what.starts_with(*only + ":"))) {
            continue;  // a marker, a command that never reached the Governor, one before the tick or another
        }
        bool denied = false;
        std::string decisions;  // a refused command shows its decisions, as `history refused` does (M2.487)
        for (std::size_t k = typed_[i].audit_from; k < to && k < entries.size(); ++k) {
            denied = denied || entries[k].verdict == core::Verdict::Denied;
            decisions += (decisions.empty() ? ": " : ", ") + std::string(name(entries[k].verdict));
            if (entries[k].reason != core::DenialReason::None) {
                decisions += std::string(" (") + name(entries[k].reason) + ")";
            }
            decisions += " " + entries[k].contract;
        }
        const std::string line = "  tick " + std::to_string(typed_[i].at) + " " + typed_[i].what +
                                 (denied ? decisions : std::string{}) + "\n";
        (denied ? refused_lines : allowed_lines).push_back(line);
        ++(denied ? n_refused : n_allowed);
        if (denied) {
            by_command[typed_[i].what.substr(0, typed_[i].what.find(':'))] += "  " + line;
        }
    }
    // `history by verdict <n>` (M2.491): the last n of each section, saying how many it skipped.
    const auto section = [&](const std::vector<std::string>& lines) {
        const std::size_t skip = last && *last < lines.size() ? lines.size() - *last : 0;
        std::string out = skip > 0
                              ? "  (" + std::to_string(skip) + " earlier not shown; history by verdict lists them)\n"
                              : std::string{};
        for (std::size_t k = skip; k < lines.size(); ++k) {
            out += lines[k];
        }
        return out;
    };
    const std::string allowed = section(allowed_lines);
    const std::string refused = section(refused_lines);
    if (refused_only) {  // `history by verdict refused` (M2.490): the refused section, by command
        std::string out = "refused (" + std::to_string(n_refused) + "):\n";
        for (const auto& [command, lines] : by_command) {
            out.append("  ").append(command).append(":\n").append(lines);
        }
        return out + (typed_dropped_refused_ > 0 ? "  (" + std::to_string(typed_dropped_refused_) +
                                                       " earlier refused let go; audit has them)\n"
                                                 : std::string{});
    }
    // From a tick on, the let-go total is left out, but a list that may be partial says so (M2.483).
    const std::string partial = since && typed_dropped_last_at_ && *typed_dropped_last_at_ >= *since
                                    ? "  (commands typed up to tick " + std::to_string(*typed_dropped_last_at_) +
                                          " were let go; this list may miss some since tick " + std::to_string(*since) +
                                          "; audit has them)\n"
                                    : std::string{};
    // The let-go count is the command's own with `only` (M2.486).
    std::size_t dropped = typed_dropped_;
    std::size_t dropped_refused = typed_dropped_refused_;
    if (only) {
        const auto all = typed_dropped_by_command_.find(*only);
        const auto denied = typed_dropped_refused_by_command_.find(*only);
        dropped = all == typed_dropped_by_command_.end() ? 0 : all->second;
        dropped_refused = denied == typed_dropped_refused_by_command_.end() ? 0 : denied->second;
    }
    const std::string let_go = dropped > 0 && !since
                                   ? "  (" + std::to_string(dropped) +
                                         " earlier let go: " + std::to_string(dropped - dropped_refused) +
                                         " allowed, " + std::to_string(dropped_refused) + " refused; audit has them)\n"
                                   : std::string{};
    if (n_allowed + n_refused == 0 && only && dropped == 0) {
        if (const std::string names = command_names(); !names.empty() && !names.contains(" " + *only + ",")) {
            return "no " + *only + " commands in history; it holds " + names.substr(1, names.size() - 2) +
                   "\n";  // M2.504
        }
    }
    if (n_allowed + n_refused == 0) {
        return (only ? "no " + *only + " commands" : std::string("no typed commands")) + " reached the Governor" +
               (since ? " since tick " + std::to_string(*since) : std::string{}) + "\n" + partial + let_go;
    }
    return "allowed (" + std::to_string(n_allowed) + "):\n" + allowed + "refused (" + std::to_string(n_refused) +
           "):\n" + refused + partial + let_go;
}

std::string Shell::history_count_command(const std::vector<std::string_view>& w) const {
    // `history count [refused] [since <tick>]` (M2.326, M2.337), parsed apart from handle().
    if (w.size() == 4 && w[2] == "by" && w[3] == "reason") {
        // `history count by reason` (M2.502): the kept refused commands per reason, in one line.
        std::size_t total = 0;
        std::string each;
        for (const auto& [reason, n] : refused_reasons(std::nullopt)) {
            each += (each.empty() ? ": " : ", ") + reason + " " + std::to_string(n);
            total += n;
        }
        return std::to_string(total) + " refusal" + (total == 1 ? "" : "s") + " of typed commands still kept" + each +
               "\n";
    }
    if ((w.size() == 4 || (w.size() == 5 && w[4] != "since" && w[4] != "by") || (w.size() == 6 && w[4] == "since") ||
         (w.size() == 7 && w[4] != "since" && w[5] == "since")) &&
        w[2] == "by" && w[3] == "verdict") {
        // `history count by verdict` (M2.417): how many typed commands were allowed and refused,
        // in one line, as `history by command` counts them; from a tick on (M2.420), and for one
        // command only (M2.438).
        std::optional<std::uint64_t> since{0};
        if (w.size() == 6 || w.size() == 7) {
            since = w.back() == "0" ? std::optional<std::uint64_t>{0} : number(w.back());
        }
        if (!since) {
            return "usage: history count by verdict [<command>] [since <tick>]\n";
        }
        const std::optional<std::string> only =
            w.size() == 5 || w.size() == 7 ? std::optional<std::string>{std::string(w[4])} : std::nullopt;
        std::size_t total = 0;
        std::size_t refused = 0;
        for (const auto& [name, c] : command_counts(*since > 0 ? std::optional{core::Instant{*since}} : std::nullopt)) {
            if (!only || name == *only) {
                total += c.first;
                refused += c.second;
            }
        }
        if (const std::string names = command_names();
            only && total == 0 && !names.empty() && !names.contains(" " + *only + ",")) {
            return "no " + *only + " commands in history; it holds " + names.substr(1, names.size() - 2) +
                   "\n";  // M2.507
        }
        return std::to_string(total) + " typed " + (only ? *only + " " : std::string{}) + "command" +
               (total == 1 ? "" : "s") + " in history" +
               (*since > 0 ? " since tick " + std::to_string(*since) : std::string{}) + ": " +
               std::to_string(total - refused) + " allowed, " + std::to_string(refused) + " refused" +
               let_go_by_verdict(only, *since > 0) + "\n";
    }
    if ((w.size() == 6 || (w.size() == 7 && w[6] == "refused") || (w.size() == 8 && w[6] == "since") ||
         (w.size() == 9 && ((w[6] == "refused" && w[7] == "since") || (w[6] == "since" && w[8] == "refused")))) &&
        w[2] == "by" && w[4] == "by" &&
        ((w[3] == "command" && w[5] == "verdict") || (w[3] == "verdict" && w[5] == "command"))) {
        // With `refused`, only the commands with a refusal are listed (M2.446).
        // `history count by verdict by command` is the same command in the other order (M2.412).
        // `history count by command by verdict` (M2.397): each command's refused count beside its
        // total, in one line, commands by name, as `history by command` counts them; from a tick
        // on (M2.399).
        std::optional<std::uint64_t> since{0};
        const bool only_refused = w.size() == 7 || w.size() == 9;
        if (w.size() == 8 || w.size() == 9) {
            const std::string_view tick = w[6] == "since" ? w[7] : w[8];
            since = tick == "0" ? std::optional<std::uint64_t>{0} : number(tick);
        }
        if (!since) {
            return "usage: history count by command by verdict [refused] [since <tick>]\n";
        }
        // Without a tick, each command's let-go entries, allowed and refused apart, stand beside
        // its kept ones, so a command whose entries were all let go still has its line (M2.472).
        struct Counts {
            std::size_t kept = 0, kept_refused = 0, dropped = 0, dropped_refused = 0;
        };
        std::map<std::string, Counts, std::less<>> per;
        for (const auto& [name, c] : command_counts(*since > 0 ? std::optional{core::Instant{*since}} : std::nullopt)) {
            per[name].kept = c.first;
            per[name].kept_refused = c.second;
        }
        for (const auto& [name, dropped] : typed_dropped_by_command_) {
            if (*since == 0) {
                per[name].dropped = dropped;
                const auto denied = typed_dropped_refused_by_command_.find(name);
                per[name].dropped_refused = denied == typed_dropped_refused_by_command_.end() ? 0 : denied->second;
            }
        }
        std::size_t total = 0;
        std::size_t refused = 0;
        std::string each;
        for (const auto& [name, c] : per) {
            if (!only_refused || c.kept_refused > 0 || c.dropped_refused > 0) {
                each += (each.empty() ? ": " : ", ") + name + " " + std::to_string(c.kept_refused) + " of " +
                        std::to_string(c.kept) + " refused";
                if (c.dropped > 0) {
                    each += " (+" + std::to_string(c.dropped) + " let go, " + std::to_string(c.dropped_refused) +
                            " refused)";
                }
            }
            total += c.kept;
            refused += c.kept_refused;
        }
        return std::to_string(total) + " typed command" + (total == 1 ? "" : "s") + " in history" +
               (*since > 0 ? " since tick " + std::to_string(*since) : std::string{}) + ", " + std::to_string(refused) +
               " refused" + each + let_go_by_verdict(std::nullopt, *since > 0) + "\n";
    }
    if (w.size() >= 5 && w[2] == "by" && w[3] == "command" &&
        (w.size() == 5
             ? w[4] == "refused"
             : w.size() == 7 && ((w[4] == "refused" && w[5] == "since") || (w[4] == "since" && w[6] == "refused")))) {
        // `history count by command refused` (M2.356): each command's refused count in one line,
        // only the commands with any, as `history by command` counts them; from a tick on (M2.372),
        // with `refused` before or after `since <tick>` (M2.383).
        std::optional<std::uint64_t> since{0};
        if (w.size() == 7) {
            const std::string_view tick = w[4] == "since" ? w[5] : w[6];
            since = tick == "0" ? std::optional<std::uint64_t>{0} : number(tick);
        }
        if (!since) {
            return "usage: history count by command refused [since <tick>]\n";
        }
        // Without a tick, each command's let-go refused entries stand beside its kept ones (M2.476).
        std::map<std::string, std::pair<std::size_t, std::size_t>, std::less<>> kept_and_dropped;
        for (const auto& [name, c] : command_counts(*since > 0 ? std::optional{core::Instant{*since}} : std::nullopt)) {
            if (c.second > 0) {
                kept_and_dropped[name].first = c.second;
            }
        }
        for (const auto& [name, dropped] : typed_dropped_refused_by_command_) {
            if (*since == 0 && dropped > 0) {
                kept_and_dropped[name].second = dropped;
            }
        }
        std::size_t total = 0;
        std::size_t let_go = 0;
        std::string each;
        for (const auto& [name, c] : kept_and_dropped) {
            each += (each.empty() ? ": " : ", ") + name + " " + std::to_string(c.first) +
                    (c.second > 0 ? " (+" + std::to_string(c.second) + " let go)" : std::string{});
            total += c.first;
            let_go += c.second;
        }
        return std::to_string(total) + " typed command" + (total == 1 ? "" : "s") + " refused" +
               (*since > 0 ? " since tick " + std::to_string(*since) : std::string{}) + each +
               (let_go > 0 ? "; " + std::to_string(let_go) + " earlier refused let go (audit has them)"
                           : std::string{}) +
               "\n";
    }
    if ((w.size() == 4 || (w.size() == 6 && w[4] == "since")) && w[2] == "by" && w[3] == "command") {
        // `history count by command` (M2.351): the total and each command's count, in one line,
        // commands by name, as `history by command` counts them; from a tick on (M2.355).
        std::optional<std::uint64_t> since{0};
        if (w.size() == 6) {
            since = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
        }
        if (!since) {
            return "usage: history count by command [since <tick>]\n";
        }
        // Without a tick, each command's let-go entries stand beside its kept count, so a command
        // whose entries were all let go still has its line (M2.470).
        std::map<std::string, std::pair<std::size_t, std::size_t>, std::less<>> kept_and_dropped;
        for (const auto& [name, c] : command_counts(*since > 0 ? std::optional{core::Instant{*since}} : std::nullopt)) {
            kept_and_dropped[name].first = c.first;
        }
        for (const auto& [name, dropped] : typed_dropped_by_command_) {
            if (*since == 0) {
                kept_and_dropped[name].second = dropped;
            }
        }
        std::size_t total = 0;
        std::string each;
        for (const auto& [name, c] : kept_and_dropped) {
            each += (each.empty() ? ": " : ", ") + name + " " + std::to_string(c.first) +
                    (c.second > 0 ? " (+" + std::to_string(c.second) + " let go)" : std::string{});
            total += c.first;
        }
        const std::string let_go = *since == 0 && typed_dropped_ > 0
                                       ? "; " + std::to_string(typed_dropped_) + " earlier let go (audit has them)"
                                       : std::string{};  // M2.465
        return std::to_string(total) + " typed command" + (total == 1 ? "" : "s") + " in history" +
               (*since > 0 ? " since tick " + std::to_string(*since) : std::string{}) + each + let_go + "\n";
    }
    const bool refused = w.size() >= 3 && w[2] == "refused";
    // `history count refused <command>` (M2.471): one command's refused entries.
    const bool one = refused && w.size() >= 4 && w[3] != "since";
    const std::size_t at = std::size_t{2} + (refused ? 1U : 0U) + (one ? 1U : 0U);  // where `since <tick>` would start
    std::optional<std::uint64_t> since{0};
    if (w.size() == at + 2 && w[at] == "since") {
        since = w[at + 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[at + 1]);
    } else if (w.size() != at) {
        since = std::nullopt;
    }
    return since ? history_count(refused, core::Instant{*since},
                                 one ? std::optional<std::string>{std::string(w[3])} : std::nullopt)
                 : "usage: history count [refused [<command>]] [since <tick>] | history count by command [since "
                   "<tick>]\n";
}

std::string Shell::history_count(bool refused_only, core::Instant since, const std::optional<std::string>& only) const {
    // `history count [refused]` (M2.326): only how many typed commands reached the Governor (or
    // how many of them it refused), as `history by command` counts them; `only` keeps one
    // command's entries (M2.471).
    std::size_t n = 0;
    for (const auto& [name, c] : command_counts(since > 0 ? std::optional{since} : std::nullopt)) {
        if (!only || name == *only) {
            n += refused_only ? c.second : c.first;
        }
    }
    // Commands the bounded history let go are said apart, never added in: refused ones (M2.464),
    // or all of them (M2.465), or one command's refused ones (M2.471).
    std::size_t dropped = refused_only ? typed_dropped_refused_ : typed_dropped_;
    if (only) {
        const auto it = typed_dropped_refused_by_command_.find(*only);
        dropped = it == typed_dropped_refused_by_command_.end() ? 0 : it->second;
    }
    std::string what = refused_only ? "refused" : "typed";
    if (only) {
        what = "refused " + *only;
    }
    // `history count refused` names the commands of the refused entries let go (M2.478).
    std::string which;
    for (const auto& [name, k] : typed_dropped_refused_by_command_) {
        if (refused_only && !only && k > 0) {
            which += (which.empty() ? ": " : ", ") + name + " " + std::to_string(k);
        }
    }
    const std::string let_go = since == 0 && dropped > 0
                                   ? ", and " + std::to_string(dropped) + " earlier " + what + " command" +
                                         (dropped == 1 ? "" : "s") + " let go" + which + " (audit has them)"
                                   : std::string{};
    return std::to_string(n) + " typed " + (only ? *only + " " : std::string{}) + "command" + (n == 1 ? "" : "s") +
           (refused_only ? " refused" : " in history") +
           (since > 0 ? " since tick " + std::to_string(since) : std::string{}) + let_go + "\n";
}

std::string Shell::history_by_command(std::optional<core::Instant> since, const std::optional<std::string>& only,
                                      bool refused_only) const {
    // `history by command` (M2.257): per command name, how many typed commands reached the
    // Governor and how many of them it refused in whole or part, as `history` counts them.
    // `since` counts only the commands typed from that tick on (M2.258).
    std::map<std::string, std::pair<std::size_t, std::size_t>> counts = command_counts(since);
    // Without a tick, a command whose entries were all let go still has its line, and each line
    // says how many of its entries were let go (M2.474).
    // With `refused`, a command whose refused entries were all let go still has its line (M2.475).
    const bool show_dropped = !since;
    const auto& dropped_map = refused_only ? typed_dropped_refused_by_command_ : typed_dropped_by_command_;
    for (const auto& [name, dropped] : dropped_map) {
        if (show_dropped && dropped > 0) {
            counts.try_emplace(name, std::pair<std::size_t, std::size_t>{0, 0});
        }
    }
    const auto dropped_of = [&](const std::string& name) -> std::size_t {
        const auto it = dropped_map.find(name);
        return show_dropped && it != dropped_map.end() ? it->second : 0;
    };
    if (only) {  // one command's entries only (M2.279)
        std::erase_if(counts, [&](const auto& c) { return c.first != *only; });
    }
    std::vector<std::pair<std::string, std::pair<std::size_t, std::size_t>>> order(counts.begin(), counts.end());
    if (refused_only) {  // `history by command refused` (M2.295): most refused first, ties by name
        std::erase_if(order, [&](const auto& c) { return c.second.second == 0 && dropped_of(c.first) == 0; });
        std::ranges::stable_sort(order, std::greater<>{}, [](const auto& c) { return c.second.second; });
        if (order.empty()) {
            return since ? "no typed command was refused since tick " + std::to_string(*since) + "\n"
                         : std::string("no typed command was refused\n");
        }
    }
    std::string out;
    for (const auto& [command, n] : order) {
        const auto [all, refused] = n;
        const std::size_t dropped = dropped_of(command);
        out += "  " + command + ": " + std::to_string(all) + " command" + (all == 1 ? "" : "s") + ", " +
               (refused == 0 ? std::string("none") : std::to_string(refused)) + " refused" +
               (dropped > 0 ? "; " + std::to_string(dropped) + " earlier " + (refused_only ? "refused " : "") +
                                  "let go (audit has them)"
                            : std::string{}) +
               "\n";
    }
    if (out.empty() && only) {
        if (const std::string names = command_names(); !names.empty() && !names.contains(" " + *only + ",")) {
            return "no " + *only + " commands in history; it holds " + names.substr(1, names.size() - 2) +
                   "\n";  // M2.504
        }
        return "no " + *only + " commands reached the Governor\n";
    }
    if (out.empty() && since) {
        return "no typed commands reached the Governor since tick " + std::to_string(*since) + "\n";
    }
    return out.empty() ? "no typed commands reached the Governor\n" : out;
}

std::string Shell::history(std::optional<std::size_t> last, const std::optional<std::string>& only,
                           std::optional<core::Instant> since, bool refused) const {
    std::string out;
    if (only || since || refused) {
        // Intents are not typed commands: a filtered history lists typed entries only (M2.177).
    } else if (intents_.size() == 0) {
        out = "no intents yet\n";
    }
    for (std::uint64_t i = 1; !only && !since && !refused && i <= intents_.size(); ++i) {
        const core::Claim* c = intents_.find(core::ClaimId{i});
        if (c == nullptr || c->predicate != "intent") {
            continue;  // a destination belongs to its intent's line, not a line of its own
        }
        out += "  #" + std::to_string(i) + " " + c->object + " object#" + std::to_string(c->subject.v);
        if (const core::Claim* dest = destination_of(c->id); dest != nullptr) {
            out += " into object#" + std::to_string(dest->subject.v);
        }
        out += "\n";
    }
    // Typed commands, with the Governor's decisions on their Steps (M2.136): a command is listed
    // once it reached the Governor; one refused before that changed nothing and is left out.
    const auto& entries = log_.entries();
    std::vector<std::string> lines;
    for (std::size_t i = 0; i < typed_.size(); ++i) {
        const std::size_t to = i + 1 < typed_.size() ? typed_[i + 1].audit_from : entries.size();
        std::string decisions;
        bool denied = false;
        for (std::size_t k = typed_[i].audit_from; k < to && k < entries.size(); ++k) {
            denied = denied || entries[k].verdict == core::Verdict::Denied;
            decisions += (decisions.empty() ? " " : ", ") + std::string(name(entries[k].verdict));
            if (entries[k].reason != core::DenialReason::None) {
                decisions += std::string(" (") + name(entries[k].reason) + ")";  // why it was denied (M2.167)
            }
            decisions += " " + entries[k].contract;
        }
        if ((only && !typed_[i].what.starts_with(*only + ":")) || (since && typed_[i].at < *since) ||
            (refused && !denied)) {
            continue;
        }
        if (!decisions.empty() && !typed_[i].what.empty()) {
            lines.push_back("  tick " + std::to_string(typed_[i].at) + " " + typed_[i].what + ":" + decisions + "\n");
        }
    }
    // `history <n>`: only the last n typed commands, saying how many earlier ones it skipped (M2.146).
    const std::size_t skipped = last && *last < lines.size() ? lines.size() - *last : 0;
    std::string typed;
    // `history refused <command>` counts that command's refused entries let go (M2.468).
    const auto refused_dropped =
        only ? typed_dropped_refused_by_command_.find(*only) : typed_dropped_refused_by_command_.end();
    const std::size_t only_refused_dropped =
        refused_dropped != typed_dropped_refused_by_command_.end() && !since ? refused_dropped->second : 0;
    if (refused && only) {
        if (only_refused_dropped > 0) {
            typed = "  (" + std::to_string(only_refused_dropped) + " earlier refused " + *only + " command" +
                    (only_refused_dropped == 1 ? "" : "s") + " not kept; audit has them)\n";
        }
    } else if (refused && typed_dropped_refused_ > 0) {  // `history refused` counts the refused ones let go (M2.235)
        typed = "  (" + std::to_string(typed_dropped_refused_) + " earlier refused command" +
                (typed_dropped_refused_ == 1 ? "" : "s") + " not kept; audit has them)\n";
    } else if (!refused && only) {  // `history <command>` counts that command's entries let go (M2.466)
        const auto dropped = typed_dropped_by_command_.find(*only);
        if (dropped != typed_dropped_by_command_.end() && !since) {
            typed = "  (" + std::to_string(dropped->second) + " earlier " + *only + " command" +
                    (dropped->second == 1 ? "" : "s") + " not kept; audit has them)\n";
        }
    } else if (!refused && typed_dropped_ > 0) {
        typed = "  (" + std::to_string(typed_dropped_) + " earlier typed command" + (typed_dropped_ == 1 ? "" : "s") +
                " not kept; audit has them)\n";
    }
    // A list from a tick on says when commands typed at or after that tick were let go, so it
    // never hides that it is partial (M2.483).
    const std::string partial = since && typed_dropped_last_at_ && *typed_dropped_last_at_ >= *since
                                    ? "  (commands typed up to tick " + std::to_string(*typed_dropped_last_at_) +
                                          " were let go; this list may miss some since tick " + std::to_string(*since) +
                                          "; audit has them)\n"
                                    : std::string{};
    typed += partial;
    if (skipped > 0 && refused) {  // `history refused <n>` (M2.247)
        typed += "  (" + std::to_string(skipped) + " earlier refused command" + (skipped == 1 ? "" : "s") +
                 " not shown; history refused lists " + (skipped == 1 ? "it" : "them") + ")\n";
    } else if (skipped > 0) {
        typed += "  (" + std::to_string(skipped) + " earlier typed command" + (skipped == 1 ? "" : "s") +
                 " not shown; history lists them)\n";
    }
    for (std::size_t i = skipped; i < lines.size(); ++i) {
        typed += lines[i];
    }
    if (only && refused && lines.empty()) {
        return "the Governor refused none of your " + *only + " commands" +
               (since ? " since tick " + std::to_string(*since) : std::string{}) +
               (only_refused_dropped > 0
                    ? " still kept; " + std::to_string(only_refused_dropped) + " earlier refused " + *only +
                          " command" + (only_refused_dropped == 1 ? " was" : "s were") + " let go (audit has them)"
                    : std::string{}) +
               "\n";
    }
    if (only && lines.empty()) {
        if (since) {
            return "no " + *only + " commands since tick " + std::to_string(*since) + "\n" + partial;
        }
        if (const std::string names = command_names();
            typed.empty() && !names.empty() && !names.contains(" " + *only + ",")) {
            return "no " + *only + " commands in history; it holds " + names.substr(1, names.size() - 2) +
                   "\n";  // M2.505
        }
        return "no " + *only + " commands in history\n" + typed;
    }
    if (refused && lines.empty()) {
        return "the Governor refused none of your typed commands" +
               (since ? " since tick " + std::to_string(*since) : std::string{}) +
               (typed_dropped_refused_ > 0 && !since && !only
                    ? " still kept; " + std::to_string(typed_dropped_refused_) + " earlier refused command" +
                          (typed_dropped_refused_ == 1 ? " was" : "s were") + " let go (audit has them)"
                    : std::string{}) +
               "\n";
    }
    if (since && lines.empty()) {
        return "no typed commands since tick " + std::to_string(*since) + "\n" + partial;
    }
    return typed.empty() ? out : out + "typed commands:\n" + typed;
}

namespace {

/// One audit record as `explain` and `audit <contract>` show it.
std::string record_line(const core::AuditRecord& r) {
    std::string out = "  #" + std::to_string(r.seq) + " " + name(r.verdict);
    if (r.reason != core::DenialReason::None) {
        out += std::string(" (") + name(r.reason) + ")";
    }
    out += " " + r.contract + " step " + std::to_string(r.step.v);
    if (r.approved_by) {
        out += " approved by principal " + std::to_string(r.approved_by->v);
    }
    return out + "\n";
}

}  // namespace

std::string Shell::explain() const {
    const auto& entries = log_.entries();
    if (explain_from_ >= entries.size() && explain_before_.empty()) {
        return "no decisions recorded for the last goal\n";
    }
    std::vector<std::size_t> shown;
    for (const auto& [from, to] : explain_before_) {
        for (std::size_t i = from; i < to && i < entries.size(); ++i) {
            shown.push_back(i);
        }
    }
    for (std::size_t i = explain_from_; i < entries.size(); ++i) {
        shown.push_back(i);
    }
    std::string out = last_proposal_.empty() ? std::string{} : "  " + last_proposal_ + "\n";
    for (const std::size_t i : shown) {
        out += record_line(entries[i]);
    }
    if (!last_context_.empty()) {
        out += "context:\n";
        for (const auto& c : last_context_) {
            out += "  claim #" + std::to_string(c.id.v) + " rank " + std::to_string(c.rank) +
                   (c.included ? " kept" : " cut (budget)") + (c.relevant ? " relevant" : "") + " recorded at " +
                   std::to_string(c.recorded_at) + "\n";
        }
    }
    return out;
}

std::string Shell::audit_since(core::Instant since) const {
    // `audit since <tick>` (M2.206): the decisions recorded at or after a tick, read, never changed.
    std::string out;
    for (const core::AuditRecord& r : log_.entries()) {
        if (r.at >= since) {
            out += record_line(r);
        }
    }
    return out.empty() ? "no decisions recorded since tick " + std::to_string(since) + "\n" : out;
}

std::string Shell::audit_denied_by_contract(core::Instant since) const {
    // `audit by verdict denied` (M2.297): only the contracts with Denied decisions, most first
    // (ties by name), each with how many of its decisions were Denied of how many; read only.
    std::map<std::string, std::pair<std::size_t, std::size_t>> counts;  // contract -> (denied, all)
    for (const core::AuditRecord& r : log_.entries()) {
        if (r.at < since) {
            continue;  // `since <tick>` (M2.301)
        }
        auto& [denied, all] = counts[std::string(r.contract.view())];
        ++all;
        denied += r.verdict == core::Verdict::Denied ? 1 : 0;
    }
    std::vector<std::pair<std::string, std::pair<std::size_t, std::size_t>>> order(counts.begin(), counts.end());
    std::erase_if(order, [](const auto& c) { return c.second.first == 0; });
    std::ranges::stable_sort(order, std::greater<>{}, [](const auto& c) { return c.second.first; });
    std::string out;
    for (const auto& [contract, n] : order) {
        out += "  " + contract + ": " + std::to_string(n.first) + " of " + std::to_string(n.second) + " Denied\n";
    }
    if (out.empty()) {
        return "no decision was Denied" + (since > 0 ? " since tick " + std::to_string(since) : std::string{}) + "\n";
    }
    return out;
}

std::string Shell::audit_by_verdict(std::optional<core::Instant> since,
                                    const std::optional<std::string>& contract) const {
    // `audit by verdict [since <tick> | <contract>]` (M2.273, M2.276): how many decisions of each
    // verdict the log holds (from a tick on, or for one contract), verdicts in their declared
    // order; read only.
    std::map<core::Verdict, std::size_t> counts;
    for (const core::AuditRecord& r : log_.entries()) {
        if ((!since || r.at >= *since) && (!contract || r.contract.view() == *contract)) {
            ++counts[r.verdict];
        }
    }
    std::string out;
    for (const auto& [verdict, n] : counts) {
        out += "  " + std::string(name(verdict)) + ": " + std::to_string(n) + "\n";
    }
    if (out.empty() && contract) {
        return "no decisions recorded for " + *contract + "\n";
    }
    return out.empty() ? "no decisions recorded\n" : out;
}

std::string Shell::audit_by_contract(std::optional<core::Instant> since) const {
    // `audit by contract [since <tick>]` (M2.266, M2.269): per contract, how many decisions of each
    // verdict the log holds (from a tick on), verdicts in their declared order; read from the log,
    // never changed.
    std::map<std::string, std::map<core::Verdict, std::size_t>> counts;
    for (const core::AuditRecord& r : log_.entries()) {
        if (!since || r.at >= *since) {
            ++counts[std::string(r.contract.view())][r.verdict];
        }
    }
    std::string out;
    for (const auto& [contract, verdicts] : counts) {
        out += "  " + contract + ":";
        const char* sep = " ";
        for (const auto& [verdict, n] : verdicts) {
            out += sep + std::to_string(n) + " " + std::string(name(verdict));
            sep = ", ";
        }
        out += "\n";
    }
    return out.empty() ? "no decisions recorded\n" : out;
}

std::string Shell::audit_refused_by(bool by_contract, std::optional<core::Instant> since,
                                    std::string_view contract) const {
    // `audit refused by reason` (M2.250) or `by contract` (M2.254): how many Denied decisions
    // each reason or contract had, by name; read from the log, never changed.
    // `contract` (M2.308) counts that one contract's Denied decisions only.
    if (!contract.empty() && contracts_.find(contract) == nullptr) {
        return "no contract named " + std::string(contract) + "\n";
    }
    std::map<std::string, std::size_t> counts;
    for (const core::AuditRecord& r : log_.entries()) {
        if (r.verdict == core::Verdict::Denied && (!since || r.at >= *since) &&
            (contract.empty() || r.contract == contract)) {
            ++counts[by_contract ? std::string(r.contract.view()) : std::string(name(r.reason))];
        }
    }
    std::string out;
    for (const auto& [reason, n] : counts) {
        out += "  " + reason + ": " + std::to_string(n) + " decision" + (n == 1 ? "" : "s") + "\n";
    }
    if (out.empty() && !contract.empty()) {
        return "no " + std::string(contract) + " decision" +
               (since ? " recorded since tick " + std::to_string(*since) : std::string{}) + " was Denied\n";
    }
    if (out.empty() && since) {
        return "no decision recorded since tick " + std::to_string(*since) + " was Denied\n";
    }
    return out.empty() ? "no decision in the audit log was Denied\n" : out;
}

std::string Shell::audit_refused(std::optional<core::Instant> since, std::string_view contract) const {
    // `audit refused` (M2.232): every Denied decision, oldest first, read and never changed.
    // `since` keeps those from a tick on (M2.236), `contract` those of one contract (M2.241),
    // and both filters combine (M2.243).
    if (!contract.empty() && contracts_.find(contract) == nullptr) {
        return "no contract named " + std::string(contract) + "\n";
    }
    std::string out;
    for (const core::AuditRecord& r : log_.entries()) {
        if (r.verdict == core::Verdict::Denied && (!since || r.at >= *since) &&
            (contract.empty() || r.contract == contract)) {
            out += record_line(r);
        }
    }
    if (out.empty() && !contract.empty()) {
        return "no " + std::string(contract) + " decision" +
               (since ? " recorded since tick " + std::to_string(*since) : std::string{}) + " was Denied\n";
    }
    if (out.empty() && since) {
        return "no decision recorded since tick " + std::to_string(*since) + " was Denied\n";
    }
    return out.empty() ? "no decision in the audit log was Denied\n" : out;
}

std::string Shell::audit_count(const std::vector<std::string_view>& w) const {
    // `audit count` (M2.328): only how many decisions the audit log holds, for one contract
    // (M2.328) and/or from a tick on (M2.329), in either order. Read, never changed.
    // `refused` (M2.330) counts only the Denied decisions.
    constexpr const char* kUsage =
        "usage: audit count [refused] [<contract>] [since <tick>] | audit count by verdict|contract [since <tick>]\n";
    if ((w.size() == 5 || (w.size() == 7 && w[5] == "since")) && w[2] == "by" && w[3] == "contract" &&
        w[4] == "refused") {
        // `audit count by contract refused` (M2.366): each contract's Denied decision count in one
        // line, only the contracts with any; from a tick on (M2.371). Read from the log, never changed.
        std::optional<std::uint64_t> since{0};
        if (w.size() == 7) {
            since = w[6] == "0" ? std::optional<std::uint64_t>{0} : number(w[6]);
        }
        if (!since) {
            return kUsage;
        }
        std::map<std::string, std::size_t, std::less<>> counts;
        std::size_t n = 0;
        for (const core::AuditRecord& r : log_.entries()) {
            if (r.verdict == core::Verdict::Denied && r.at >= core::Instant{*since}) {
                ++counts[std::string(r.contract.view())];
                ++n;
            }
        }
        std::string out = std::to_string(n) + " Denied decision" + (n == 1 ? "" : "s") +
                          (*since > 0 ? " recorded since tick " + std::to_string(*since) : std::string{}) +
                          " in the audit log";
        const char* sep = ": ";
        for (const auto& [contract, k] : counts) {
            out += sep + contract + " " + std::to_string(k);
            sep = ", ";
        }
        return out + "\n";
    }
    const bool with_denied = w.size() > 6 && w.back() == "denied";  // M2.458
    const std::size_t md = w.size() - (with_denied ? 1 : 0);
    if ((md == 6 || (md == 7 && w[6] != "since") || (md == 8 && w[6] == "since") ||
         (md == 9 && w[6] != "since" && w[7] == "since")) &&
        w[2] == "by" && w[4] == "by" &&
        ((w[3] == "verdict" && w[5] == "contract") || (w[3] == "contract" && w[5] == "verdict"))) {
        // Either order also takes a contract prefix (M2.445), as `audit <prefix>` does, and a
        // trailing `denied` that lists only contracts with a Denied decision (M2.458).
        // `audit count by verdict by contract` (M2.393): each contract's Denied count beside its
        // decision count; `audit count by contract by verdict` (M2.403): each contract's verdict
        // counts, verdicts in their declared order. Both in one line, contracts by name, from a tick
        // on (M2.394, M2.404), from one count so they stay in step (M2.410). Read from the log.
        std::optional<std::uint64_t> since{0};
        if (md == 8 || md == 9) {
            since = w[md - 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[md - 1]);
        }
        if (!since) {
            return kUsage;
        }
        const std::string_view prefix = md == 7 || md == 9 ? w[6] : std::string_view{};
        std::map<std::string, std::map<core::Verdict, std::size_t>, std::less<>> counts;
        std::size_t n = 0;
        for (const core::AuditRecord& r : log_.entries()) {
            if (r.at >= core::Instant{*since} && r.contract.view().starts_with(prefix)) {
                ++counts[std::string(r.contract.view())][r.verdict];
                ++n;
            }
        }
        std::string out = std::to_string(n) + " decision" + (n == 1 ? "" : "s") +
                          (*since > 0 ? " recorded since tick " + std::to_string(*since) : std::string{}) +
                          " in the audit log" +
                          (prefix.empty() ? std::string{} : " for contracts starting \"" + std::string(prefix) + "\"");
        const bool denied_only = w[3] == "verdict";
        const char* sep = ": ";
        for (const auto& [contract, verdicts] : counts) {
            if (with_denied && !verdicts.contains(core::Verdict::Denied)) {
                continue;
            }
            if (denied_only) {
                std::size_t all = 0;
                for (const auto& [verdict, k] : verdicts) {
                    all += k;
                }
                const auto denied = verdicts.find(core::Verdict::Denied);
                out += sep + contract + " " + std::to_string(denied == verdicts.end() ? 0 : denied->second) + " of " +
                       std::to_string(all) + " Denied";
                sep = ", ";
                continue;
            }
            out += sep + contract;
            const char* inner = " (";
            for (const auto& [verdict, k] : verdicts) {
                out += inner + std::to_string(k) + " " + std::string(name(verdict));
                inner = ", ";
            }
            out += ")";
            sep = "; ";
        }
        return out + "\n";
    }
    if ((w.size() == 4 || (w.size() == 6 && w[4] == "since")) && w[2] == "by" && w[3] == "contract") {
        // `audit count by contract` (M2.361): the total and each contract's decision count, in one
        // line, contracts by name; from a tick on (M2.362). Read from the log, never changed.
        std::optional<std::uint64_t> since{0};
        if (w.size() == 6) {
            since = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
        }
        if (!since) {
            return kUsage;
        }
        std::map<std::string, std::size_t, std::less<>> counts;
        std::size_t n = 0;
        for (const core::AuditRecord& r : log_.entries()) {
            if (r.at >= core::Instant{*since}) {
                ++counts[std::string(r.contract.view())];
                ++n;
            }
        }
        std::string out = std::to_string(n) + " decision" + (n == 1 ? "" : "s") +
                          (*since > 0 ? " recorded since tick " + std::to_string(*since) : std::string{}) +
                          " in the audit log";
        const char* sep = ": ";
        for (const auto& [contract, k] : counts) {
            out += sep + contract + " " + std::to_string(k);
            sep = ", ";
        }
        return out + "\n";
    }
    if ((w.size() == 4 || w.size() == 5 || (w.size() == 6 && w[4] == "since") || (w.size() == 7 && w[5] == "since")) &&
        w[2] == "by" && w[3] == "verdict") {
        // `audit count by verdict` (M2.343): the total and each verdict's count, in one line,
        // verdicts in their declared order; from a tick on (M2.344), for one contract (M2.378), or
        // both (M2.379).
        std::optional<std::uint64_t> since{0};
        std::string_view contract;
        if (w.size() == 6 || w.size() == 7) {
            since = w.back() == "0" ? std::optional<std::uint64_t>{0} : number(w.back());
        }
        if (w.size() == 5 || w.size() == 7) {
            contract = w[4];
            if (contracts_.find(contract) == nullptr) {
                return "no contract named " + std::string(contract) + "\n";
            }
        }
        if (!since) {
            return kUsage;
        }
        std::map<core::Verdict, std::size_t> counts;
        std::size_t n = 0;
        for (const core::AuditRecord& r : log_.entries()) {
            if (r.at >= core::Instant{*since} && (contract.empty() || r.contract == contract)) {
                ++counts[r.verdict];
                ++n;
            }
        }
        std::string out = std::to_string(n) + " decision" + (n == 1 ? "" : "s") +
                          (contract.empty() ? std::string{} : " for " + std::string(contract)) +
                          (*since > 0 ? " recorded since tick " + std::to_string(*since) : std::string{}) +
                          " in the audit log";
        const char* sep = ": ";
        for (const auto& [verdict, k] : counts) {
            out += sep + std::to_string(k) + " " + std::string(name(verdict));
            sep = ", ";
        }
        return out + "\n";
    }
    std::string_view contract;
    std::optional<core::Instant> since;
    bool refused = false;
    for (std::size_t i = 2; i < w.size(); ++i) {
        if (w[i] == "refused" && !refused) {
            refused = true;
        } else if (w[i] == "since" && !since && i + 1 < w.size()) {
            const auto tick = w[i + 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[i + 1]);
            if (!tick) {
                return kUsage;
            }
            since = core::Instant{*tick};
            ++i;
        } else if (contract.empty() && w[i].find('.') != std::string_view::npos) {
            contract = w[i];
        } else {
            return kUsage;
        }
    }
    if (!contract.empty() && contracts_.find(contract) == nullptr) {
        return "no contract named " + std::string(contract) + "\n";
    }
    const auto n = static_cast<std::size_t>(std::ranges::count_if(log_.entries(), [&](const core::AuditRecord& r) {
        return (contract.empty() || r.contract == contract) && (!since || r.at >= *since) &&
               (!refused || r.verdict == core::Verdict::Denied);
    }));
    return std::to_string(n) + (refused ? " Denied" : "") + " decision" + (n == 1 ? "" : "s") +
           (contract.empty() ? std::string{} : " for " + std::string(contract)) +
           (since ? " recorded since tick " + std::to_string(*since) : std::string{}) + " in the audit log\n";
}

std::string Shell::audit(std::string_view arg, std::optional<core::Instant> since) const {
    // `since <tick>` (M2.316) keeps only the decisions recorded at or after that tick.
    const auto from = [since](const core::AuditRecord& r) { return !since || r.at >= *since; };
    const std::string after = since ? " since tick " + std::to_string(*since) : std::string{};
    if (arg.size() > 1 && arg.ends_with('.')) {
        // `audit <prefix>.` (M2.162): every contract under the prefix, e.g. `audit memory.`.
        std::string out;
        for (const core::AuditRecord& r : log_.entries()) {
            if (r.contract.view().starts_with(arg) && from(r)) {
                out += record_line(r);
            }
        }
        return out.empty() ? "no decisions recorded for contracts under " + std::string(arg) + after + "\n" : out;
    }
    if (!arg.empty() && arg.find('.') != std::string_view::npos) {
        // `audit <contract>` (M2.128): that contract's decisions, read from the log, never changed.
        if (contracts_.find(arg) == nullptr) {
            return "no contract named " + std::string(arg) + "\n";
        }
        std::string out;
        for (const core::AuditRecord& r : log_.entries()) {
            if (r.contract == arg && from(r)) {
                out += record_line(r);
            }
        }
        return out.empty() ? "no " + std::string(arg) + " decisions recorded" + after + "\n" : out;
    }
    if (!arg.empty()) {
        return "the audit log cannot be changed by anyone, including you\n";
    }
    return std::to_string(log_.entries().size()) + " records, chain " + (log_.verify() ? "verified" : "BROKEN") + "\n";
}

namespace {

/// One review item as the shell shows it, without its number.
std::string describe(const sim::ReviewInbox::Item& item) {
    using Kind = sim::ReviewInbox::Item::Kind;
    std::string out;
    switch (item.kind) {
        case Kind::Share:
            out = "grant of space#" + std::to_string(item.target.v) + " to principal#" +
                  std::to_string(item.with.value_or(core::PrincipalId{}).v) + " not used";
            break;
        case Kind::Scope: out = "knowledge scope#" + std::to_string(item.target.v) + " not used"; break;
        case Kind::Retention:
            out = "memory claim#" + std::to_string(item.record.value_or(core::ClaimId{}).v) + " not recalled";
            break;
    }
    return out + " since " + std::to_string(item.since);
}

}  // namespace

void Shell::sweep_reviews() {
    share_review_->sweep(now_);
    scope_review_->sweep(now_);
    retention_review_->sweep(now_);
}

std::string Shell::reviews() {
    sweep_reviews();
    last_reviews_ = inbox_->items();
    reviewed_at_ = now_;
    // What this sweep did, over all three reviews (M2.115).
    std::size_t fresh = 0;
    std::size_t lapsed = 0;
    std::size_t woke = 0;
    std::size_t pending = 0;
    std::size_t kept = 0;
    std::size_t snoozing = 0;
    const auto add = [&](const auto& c) {
        fresh += c.suggested;
        lapsed += c.lapsed;
        woke += c.woke;
        pending += c.pending;
        kept += c.kept;
        snoozing += c.snoozed;
    };
    add(share_review_->last_sweep());
    add(scope_review_->last_sweep());
    add(retention_review_->last_sweep());
    std::string out = std::format(
        "sweep at tick {}: {} new, {} lapsed, {} back from snooze; {} suggested, {} kept, "
        "{} snoozed\n",
        now_, fresh, lapsed, woke, pending, kept, snoozing);
    for (std::size_t i = 0; i < last_reviews_.size(); ++i) {
        out += "  " + std::to_string(i + 1) + ". " + describe(last_reviews_[i]) + "\n";
    }
    // Snoozed items are not numbered: they come back by themselves (M2.112).
    std::string snoozed;
    for (const auto& item : inbox_->dismissed()) {
        if (const auto until = inbox_->snoozed_until(item)) {
            snoozed += "  snoozed: " + describe(item) + ", back at tick " + std::to_string(*until) + "\n";
        }
    }
    if (last_reviews_.empty()) {
        return out + "nothing to review\n" + snoozed;
    }
    return out + snoozed + "(suggestions only: `keep <n>` to keep one, `snooze <n> <ticks>` to hide it for a while)\n";
}

std::string Shell::kept() {
    sweep_reviews();
    last_kept_ = inbox_->dismissed();
    kept_at_ = now_;
    if (last_kept_.empty()) {
        return "nothing kept\n";
    }
    std::string out;
    for (std::size_t i = 0; i < last_kept_.size(); ++i) {
        out += "  " + std::to_string(i + 1) + ". " + describe(last_kept_[i]);
        if (const auto until = inbox_->snoozed_until(last_kept_[i])) {
            out += ", snoozed until tick " + std::to_string(*until);
        }
        out += "\n";
    }
    return out + "(`reconsider <n>` to have one suggested again)\n";
}

std::string Shell::reconsider(std::size_t n) {
    if (n == 0 || n > last_kept_.size()) {
        return "no item " + std::to_string(n) + " in the last kept listing\n";
    }
    if (kept_at_ != now_) {
        return "the kept listing is out of date (from tick " + std::to_string(kept_at_) + ", now " +
               std::to_string(now_) + "); run kept again\n";
    }
    // As for keep (review of #680): something may have changed at the same tick.
    sweep_reviews();
    if (!std::ranges::contains(inbox_->dismissed(), last_kept_[n - 1])) {
        return "item " + std::to_string(n) + " changed since the kept listing; run kept again\n";
    }
    if (!inbox_->reconsider(last_kept_[n - 1])) {
        return "item " + std::to_string(n) + " is no longer kept; run kept again\n";
    }
    return "reconsidered item " + std::to_string(n) + "; reviews suggests it again while it stays unused\n";
}

std::string Shell::snooze(std::size_t n, core::Instant ticks) {
    if (auto why = stale_item(n)) {
        return *why;
    }
    // A deadline past the clock's range would wrap to one already past (review of #679).
    if (ticks > std::numeric_limits<core::Instant>::max() - now_) {
        return "snooze for at most " + std::to_string(std::numeric_limits<core::Instant>::max() - now_) +
               " ticks; nothing changed\n";
    }
    const core::Instant until = now_ + ticks;
    if (!inbox_->snooze(last_reviews_[n - 1], until)) {
        return "item " + std::to_string(n) + " is no longer suggested; run reviews again\n";
    }
    return "snoozed item " + std::to_string(n) + " until tick " + std::to_string(until) + "\n";
}

std::optional<std::string> Shell::stale_item(std::size_t n) {
    if (n == 0 || n > last_reviews_.size()) {
        return "no item " + std::to_string(n) + " in the last reviews\n";
    }
    if (reviewed_at_ != now_) {
        return "the reviews listing is out of date (from tick " + std::to_string(reviewed_at_) + ", now " +
               std::to_string(now_) + "); run reviews again\n";
    }
    // Something may have changed at the same tick (e.g. a grant made again, review of #680):
    // sweep, and act only if exactly the listed suggestion still stands.
    sweep_reviews();
    if (!std::ranges::contains(inbox_->items(), last_reviews_[n - 1])) {
        return "item " + std::to_string(n) + " changed since the reviews listing; run reviews again\n";
    }
    return std::nullopt;
}

std::string Shell::keep(std::size_t n) {
    if (auto why = stale_item(n)) {
        return *why;
    }
    if (!inbox_->dismiss(last_reviews_[n - 1])) {
        return "item " + std::to_string(n) + " is no longer suggested; run reviews again\n";
    }
    return "kept item " + std::to_string(n) + "\n";
}

std::string Shell::drop(std::size_t n) {
    if (auto busy = refuse_if_waiting()) {
        return *busy;
    }
    if (auto why = stale_item(n)) {
        return *why;
    }
    using Kind = sim::ReviewInbox::Item::Kind;
    const sim::ReviewInbox::Item& item = last_reviews_[n - 1];
    const core::GoalId goal{next_goal_++};
    // Room for a whole Plan's Step ids (at most kMaxPlanSteps) between two drops.
    const core::StepId first{kDropSteps + (++next_drop_ << 8)};
    // Prechecked (M2.114): nothing is shown for approval that the Governor would refuse anyway.
    const auto plan = inbox_->propose(item, goal, first, now_, sim::ReviewInbox::Precheck{&governor_, caps_, kBudget});
    if (!plan) {
        if (const std::optional<core::Denial>& denial = plan.error().denial; denial.has_value()) {
            return std::string("the governor would refuse this (") + name(denial->reason) + "); nothing was proposed\n";
        }
        return "item " + std::to_string(n) + " is no longer suggested; run reviews again\n";
    }
    std::string out = "plan for goal #" + std::to_string(goal.v) + ": ";
    std::string warning = "This cannot be undone. ";
    core::ClaimId record{};
    std::vector<core::ClaimId> along;
    switch (item.kind) {
        case Kind::Retention: {
            record = item.record.value_or(core::ClaimId{});
            along = retention_review_->takes(record);
            if (auto copied = promoted_block(record, along)) {
                return *copied;
            }
            out += "forget memory claim#" + std::to_string(record.v);
            if (!along.empty()) {
                out += ", and the records citing it:";
                for (const core::ClaimId c : along) {
                    out += " claim#" + std::to_string(c.v);
                }
            }
            break;
        }
        case Kind::Share: {
            const core::PrincipalId with = item.with.value_or(core::PrincipalId{});
            out += "stop sharing space#" + std::to_string(item.target.v) + " with principal#" + std::to_string(with.v) +
                   ":";
            for (const auto& grant :
                 memory_.shared_with(caps_, item.target, with).value_or(std::vector<services::GrantEntry>{})) {
                out += " claim#" + std::to_string(grant.record.v);
            }
            warning.clear();  // sharing again restores a grant
            break;
        }
        case Kind::Scope: {
            out += "close knowledge scope#" + std::to_string(item.target.v);
            if (const auto tree = knowledge_.close_tree_plan(caps_, item.target, goal, first)) {
                std::size_t claims = 0;
                for (const auto& closing : tree->closings) {
                    claims += closing.targets.size();
                    if (closing.scope != item.target) {
                        out += ", scope#" + std::to_string(closing.scope.v);
                    }
                }
                out += ", retracting " + std::to_string(claims) + " claim(s)";
            }
            break;
        }
    }
    waiting_ = PendingDrop{item, goal, first, record, std::move(along), core::plan_digest(*plan)};
    return out + "\n" + warning + "Type approve to go ahead, or cancel.\n";
}

std::string Shell::approve_drop(const PendingDrop& d) {
    using Kind = sim::ReviewInbox::Item::Kind;
    // The user approved what they were shown; check it still stands before acting on it
    // (propose sweeps first).
    const auto plan = inbox_->propose(d.item, d.goal, d.first, now_);
    // A forget's Plan names the root only; what it takes along must be what was shown too.
    if (!plan || core::plan_digest(*plan) != d.shown ||
        (d.item.kind == Kind::Retention && retention_review_->takes(d.record) != d.along)) {
        return "the suggestion changed since you saw it; run reviews again\n";
    }
    if (d.item.kind == Kind::Retention) {
        if (auto copied = promoted_block(d.record, d.along)) {
            return *copied;
        }
    }
    // From here the last goal is this drop: explain shows its decisions only (review of #676).
    explain_from_ = log_.entries().size();
    push_typed(Typed{now_, "drop: a reviews item", explain_from_});
    explain_before_.clear();
    last_context_.clear();
    const std::string target = "space#" + std::to_string(d.item.target.v) + " with principal#" +
                               std::to_string(d.item.with.value_or(core::PrincipalId{}).v);
    switch (d.item.kind) {
        case Kind::Retention: {
            last_proposal_ = "drop: forget memory claim#" + std::to_string(d.record.v) + " (reviews item)";
            for (const core::StepSpec& step : plan->steps) {
                // Typed by the user at this console: their own approval, for this Step only.
                auto auth = governor_.authorize(
                    core::Proposal<core::StepSpec>{step, {}, {}, core::kTrusted, {}, core::JudgeId{}}, caps_, kBudget,
                    core::UserApproval{step.id, kUser});
                if (!auth || !memory_.forget(*auth, d.record)) {
                    return "the governor refused to forget claim#" + std::to_string(d.record.v) + "\n";
                }
            }
            return "approved; forgot memory claim#" + std::to_string(d.record.v) + "\n";
        }
        case Kind::Share: {
            last_proposal_ = "drop: stop sharing " + target + " (reviews item)";
            sim::UnshareAllRunner runner{governor_, contracts_, memory_, caps_};
            if (!runner.start(d.item.target, d.item.with.value_or(core::PrincipalId{}), d.goal, d.first)) {
                return "the governor refused to stop sharing " + target + "\n";
            }
            // One approved Step at a time; each is the user's own approval for that Step only.
            while (const auto step = runner.next_step()) {
                if (!runner.run_next(core::UserApproval{*step, kUser})) {
                    return "stopping sharing " + target + " was refused part way; run reviews again\n";
                }
            }
            return "approved; stopped sharing " + target + "\n";
        }
        case Kind::Scope: {
            const std::string scope = "knowledge scope#" + std::to_string(d.item.target.v);
            last_proposal_ = "drop: close " + scope + " (reviews item)";
            return run_close(d.item.target, d.goal, d.first, core::ClaimId{kRetractionClaims + (next_drop_ << 16)});
        }
    }
    return "nothing ran\n";
}

std::string Shell::share(core::ClaimId record, core::PrincipalId with, std::optional<core::Instant> until) {
    if (with == kUser) {
        return "claim#" + std::to_string(record.v) + " is already yours; share it with someone other than yourself\n";
    }
    // A grant with an end (M2.150) must end after now: one that has already ended grants nothing.
    if (until && *until <= now_) {
        return "tick " + std::to_string(*until) + " is not after now (tick " + std::to_string(now_) +
               "); share until a later tick\n";
    }
    const std::string end = until ? " until tick " + std::to_string(*until) : std::string{};
    explain_as("share: memory claim#" + std::to_string(record.v) + " with principal#" + std::to_string(with.v) + end);
    const core::StepSpec spec{
        core::StepId{kShareSteps + ++next_share_},
        "share a memory record",
        {core::Effect{core::Operation::Write, kMemorySpace,
                      core::ContentRef::of(services::MemoryService::share_payload(record, with, until)),
                      core::Reversibility::Reversible, core::kTrusted, "memory.share"}},
        core::Budget{1, 0, 0}};
    // Typed by the user at this console: their own approval, for this grant only.
    auto auth = governor_.authorize(core::Proposal<core::StepSpec>{spec, {}, {}, core::kTrusted, {}, core::JudgeId{}},
                                    caps_, kBudget, core::UserApproval{spec.id, kUser});
    if (!auth || !memory_.share(*auth, record, with, until)) {
        return "sharing memory claim#" + std::to_string(record.v) + " was refused\n";
    }
    grants_changed(with);
    return "shared memory claim#" + std::to_string(record.v) + " with principal#" + std::to_string(with.v) + end + "\n";
}

std::string Shell::unshare(core::ClaimId record, core::PrincipalId with) {
    // Memory treats dropping a grant that is not there as done; say so rather than log a Step.
    const auto granted = memory_.shared_with(caps_, kMemorySpace, with).value_or(std::vector<services::GrantEntry>{});
    if (std::ranges::none_of(granted, [record](const services::GrantEntry& g) { return g.record == record; })) {
        return "memory claim#" + std::to_string(record.v) + " is not shared with principal#" + std::to_string(with.v) +
               "; nothing changed\n";
    }
    explain_as("unshare: memory claim#" + std::to_string(record.v) + " from principal#" + std::to_string(with.v));
    auto auth = typed_step(core::StepId{kShareSteps + ++next_share_}, "unshare a memory record",
                           core::Effect{core::Operation::Write, kMemorySpace,
                                        core::ContentRef::of(services::MemoryService::share_payload(record, with)),
                                        core::Reversibility::Reversible, core::kTrusted, "memory.unshare"});
    if (!auth || !memory_.unshare(*auth, record, with)) {
        return "unsharing memory claim#" + std::to_string(record.v) + " was refused\n";
    }
    grants_changed(with);
    return "stopped sharing memory claim#" + std::to_string(record.v) + " with principal#" + std::to_string(with.v) +
           "\n";
}

std::string Shell::unshare_everyone(core::ClaimId record) {
    // `unshare <claim>` (M2.190): every grant of one record ends in one typed Step, one
    // memory.unshare effect per principal, so the Governor audits them as a single decision.
    const auto listed = memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{});
    const auto entry = std::ranges::find(listed, record, &services::RecordEntry::id);
    if (entry == listed.end()) {
        return "no memory claim#" + std::to_string(record.v) + " in your space\n";
    }
    if (entry->shared_with.empty()) {
        return "memory claim#" + std::to_string(record.v) + " is not shared; nothing changed\n";
    }
    if (entry->shared_with.size() > core::EffectSet::kCapacity) {
        return "memory claim#" + std::to_string(record.v) + " is shared with " +
               std::to_string(entry->shared_with.size()) + " principals, more than one Step can end (" +
               std::to_string(core::EffectSet::kCapacity) + "); unshare some one by one first\n";
    }
    explain_as("unshare: memory claim#" + std::to_string(record.v) + " from everyone");
    core::StepSpec spec{
        core::StepId{kShareSteps + ++next_share_}, "unshare a memory record from everyone", {}, core::Budget{1, 0, 0}};
    for (const core::PrincipalId with : entry->shared_with) {
        spec.effects.push_back(core::Effect{core::Operation::Write, kMemorySpace,
                                            core::ContentRef::of(services::MemoryService::share_payload(record, with)),
                                            core::Reversibility::Reversible, core::kTrusted, "memory.unshare"});
    }
    // Typed by the user at this console: their own approval, for this Step only.
    auto auth = governor_.authorize(core::Proposal<core::StepSpec>{spec, {}, {}, core::kTrusted, {}, core::JudgeId{}},
                                    caps_, kBudget, core::UserApproval{spec.id, kUser});
    if (!auth) {
        return "unsharing memory claim#" + std::to_string(record.v) + " was refused\n";
    }
    std::string out;
    for (const core::PrincipalId with : entry->shared_with) {
        if (!memory_.unshare(*auth, record, with)) {
            return out + "unsharing memory claim#" + std::to_string(record.v) + " from principal#" +
                   std::to_string(with.v) + " was refused\n";
        }
        grants_changed(with);
        out += "stopped sharing memory claim#" + std::to_string(record.v) + " with principal#" +
               std::to_string(with.v) + "\n";
    }
    return out;
}

std::string Shell::shared(bool by_use, std::optional<core::PrincipalId> from,
                          std::optional<core::Instant> since) const {
    // "What is shared with me" (M2.161): memory.shared_into lists, without content, the records
    // other principals share into the user's space and that are visible now.
    const auto entries = memory_.shared_into(caps_, kMemorySpace, now_);
    if (!entries) {
        return "reading what is shared with you was refused\n";
    }
    if (entries->empty()) {
        return "nothing is shared with you\n";
    }
    // With `by_use` (M2.188): least recently recalled by the user first, never-recalled before all.
    std::vector<services::SharedEntry> sorted;
    for (const services::SharedEntry& e : *entries) {
        if ((!from || e.owner == *from) && (!since || e.recorded_at >= *since)) {
            sorted.push_back(e);
        }
    }
    if (sorted.empty() && since) {
        return "nothing recorded since tick " + std::to_string(*since) + " is shared with you\n";
    }
    if (sorted.empty()) {
        return "principal#" + std::to_string(from.value_or(core::PrincipalId{}).v) + " shares nothing with you\n";
    }
    if (by_use) {
        std::ranges::stable_sort(sorted, {}, [](const services::SharedEntry& e) { return e.last_recall; });
    }
    std::string out;
    for (const services::SharedEntry& e : sorted) {
        out += "  claim#" + std::to_string(e.id.v) + " from principal#" + std::to_string(e.owner.v) + ", " + e.kind +
               ", recorded at tick " + std::to_string(e.recorded_at);
        if (const std::optional<core::Instant>& until = e.until; until) {
            out += ", until tick " + std::to_string(*until);
        }
        if (by_use) {
            const std::optional<core::Instant>& at = e.last_recall;
            out += at ? ", last recalled at tick " + std::to_string(*at) : std::string(", never recalled");
        }
        out += "\n";
    }
    return out;
}

bool Shell::live_grant(const std::optional<core::Instant>& until) const {
    // As Memory's recall decides it: a grant with an end is visible while now < until.
    return !until || now_ < *until;
}

std::string Shell::shares_count_command(const std::vector<std::string_view>& w) const {
    // `shares count [<principal>] [since <tick>]` (M2.322, M2.325, M2.338), parsed apart from handle().
    constexpr const char* kUsage =
        "usage: shares count [<principal>] [since <tick>] | shares count by principal [since <tick>]\n";
    if ((w.size() == 6 || w.size() == 7 || (w.size() == 8 && w[6] == "since") || (w.size() == 9 && w[7] == "since")) &&
        w[2] == "by" && w[4] == "by" && ((w[3] == "expiry" && w[5] == "use") || (w[3] == "use" && w[5] == "expiry"))) {
        // `shares count by use by expiry` is the same command in the other order (M2.432).
        // `shares count by expiry by use` (M2.428): how many ending and how many lasting live
        // grants were recalled, in one line; only grants made from a tick on (M2.429), to one
        // principal only (M2.437), or both. Reading grants notes no recall, so this is not use.
        std::optional<core::PrincipalId> only;
        if (w.size() == 7 || w.size() == 9) {
            const auto with = number(w[6]);
            if (!with) {
                return kUsage;
            }
            only = core::PrincipalId{*with};
        }
        core::Instant since = 0;
        if (w.size() == 8 || w.size() == 9) {
            const auto tick = w.back() == "0" ? std::optional<std::uint64_t>{0} : number(w.back());
            if (!tick) {
                return kUsage;
            }
            since = core::Instant{*tick};
        }
        std::array<std::size_t, 4> n{};  // ending recalled, ending, lasting recalled, lasting
        for (const services::Exposure& e :
             memory_.exposure(caps_, kMemorySpace, now_).value_or(std::vector<services::Exposure>{})) {
            if (only && e.with != *only) {
                continue;
            }
            for (const services::GrantEntry& g :
                 memory_.shared_with(caps_, kMemorySpace, e.with).value_or(std::vector<services::GrantEntry>{})) {
                if (live_grant(g.until) && (since == 0 || (g.granted_at && *g.granted_at >= since))) {
                    const std::size_t at = g.until ? 0 : 2;
                    n.at(at) += g.last_recall ? 1U : 0U;
                    ++n.at(at + 1);
                }
            }
        }
        const std::size_t total = n[1] + n[3];
        return std::to_string(total) + " live grant" + (total == 1 ? "" : "s") +
               (since > 0 ? " made since tick " + std::to_string(since) : std::string{}) +
               (only ? " to principal#" + std::to_string(only->v) : std::string{}) + ": " + std::to_string(n[0]) +
               " of " + std::to_string(n[1]) + " with an end recalled, " + std::to_string(n[2]) + " of " +
               std::to_string(n[3]) + " without recalled\n";
    }
    const bool ending_only = w.size() > 6 && w.back() == "ending";  // M2.455
    const std::size_t me = w.size() - (ending_only ? 1 : 0);
    if ((me == 6 || (me == 8 && w[6] == "since")) && w[2] == "by" && w[4] == "by" &&
        ((w[3] == "expiry" && w[5] == "principal") || (w[3] == "principal" && w[5] == "expiry"))) {
        // `shares count by principal by expiry` is the same command in the other order (M2.407).
        // A trailing `ending` lists only principals holding a grant with an end (M2.455).
        // `shares count by expiry by principal` (M2.392): each principal's ending and lasting live
        // grant counts, in one line, principals by id; only grants made from a tick on (M2.396).
        // Reading grants notes no recall, so this is not use.
        core::Instant since = 0;
        if (me == 8) {
            const auto tick = w[7] == "0" ? std::optional<std::uint64_t>{0} : number(w[7]);
            if (!tick) {
                return kUsage;
            }
            since = core::Instant{*tick};
        }
        std::size_t total = 0;
        std::string each;
        for (const services::Exposure& e :
             memory_.exposure(caps_, kMemorySpace, now_).value_or(std::vector<services::Exposure>{})) {
            std::size_t ending = 0;
            std::size_t lasting = 0;
            for (const services::GrantEntry& g :
                 memory_.shared_with(caps_, kMemorySpace, e.with).value_or(std::vector<services::GrantEntry>{})) {
                if (live_grant(g.until) && (since == 0 || (g.granted_at && *g.granted_at >= since))) {
                    ++(g.until ? ending : lasting);
                }
            }
            if (ending + lasting > 0 && (!ending_only || ending > 0)) {
                each += (each.empty() ? ": " : "; ") + std::string("principal#") + std::to_string(e.with.v) + " " +
                        std::to_string(ending) + " with an end, " + std::to_string(lasting) + " without";
            }
            total += ending + lasting;
        }
        return std::to_string(total) + " live grant" + (total == 1 ? "" : "s") +
               (since > 0 ? " made since tick " + std::to_string(since) : std::string{}) + each + "\n";
    }
    if ((w.size() == 4 || w.size() == 5 || (w.size() == 6 && w[4] == "since") || (w.size() == 7 && w[5] == "since")) &&
        w[2] == "by" && w[3] == "expiry") {
        // `shares count by expiry` (M2.359): how many live grants end and how many never do, in
        // one line; only grants made from a tick on (M2.365), to one principal (M2.377), or both
        // (M2.385). Reading grants notes no recall, so this is not use.
        std::optional<core::PrincipalId> only;
        if (w.size() == 5 || w.size() == 7) {
            const auto with = number(w[4]);
            if (!with) {
                return kUsage;
            }
            only = core::PrincipalId{*with};
        }
        core::Instant since = 0;
        if (w.size() == 6 || w.size() == 7) {
            const auto tick = w.back() == "0" ? std::optional<std::uint64_t>{0} : number(w.back());
            if (!tick) {
                return kUsage;
            }
            since = core::Instant{*tick};
        }
        std::size_t ending = 0;
        std::size_t lasting = 0;
        for (const services::Exposure& e :
             memory_.exposure(caps_, kMemorySpace, now_).value_or(std::vector<services::Exposure>{})) {
            if (only && e.with != *only) {
                continue;
            }
            for (const services::GrantEntry& g :
                 memory_.shared_with(caps_, kMemorySpace, e.with).value_or(std::vector<services::GrantEntry>{})) {
                if (live_grant(g.until) && (since == 0 || (g.granted_at && *g.granted_at >= since))) {
                    ++(g.until ? ending : lasting);
                }
            }
        }
        const std::size_t total = ending + lasting;
        return std::to_string(total) + " live grant" + (total == 1 ? "" : "s") +
               (since > 0 ? " made since tick " + std::to_string(since) : std::string{}) +
               (only ? " to principal#" + std::to_string(only->v) : std::string{}) + ": " + std::to_string(ending) +
               " with an end, " + std::to_string(lasting) + " without\n";
    }
    const bool name_unused_grants = w.size() > 4 && w.back() == "unused";  // M2.462
    const std::size_t mg = w.size() - (name_unused_grants ? 1 : 0);
    if ((mg == 4 || mg == 5 || (mg == 6 && w[4] == "since") || (mg == 7 && w[4] != "since" && w[5] == "since")) &&
        w[2] == "by" && w[3] == "use") {
        // `shares count by use` (M2.418): how many live grants were recalled and how many never, in
        // one line; only grants made from a tick on (M2.419), to one principal (M2.421), or both
        // (M2.435). A trailing `unused` names the grants never recalled (M2.462). Reading grants
        // notes no recall, so this is not use.
        std::optional<core::PrincipalId> only;
        if (mg == 5 || mg == 7) {
            const auto with = number(w[4]);
            if (!with) {
                return kUsage;
            }
            only = core::PrincipalId{*with};
        }
        core::Instant since = 0;
        if (mg == 6 || mg == 7) {
            const auto tick = w[mg - 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[mg - 1]);
            if (!tick) {
                return kUsage;
            }
            since = core::Instant{*tick};
        }
        std::size_t used = 0;
        std::size_t unused = 0;
        std::string names;
        for (const services::Exposure& e :
             memory_.exposure(caps_, kMemorySpace, now_).value_or(std::vector<services::Exposure>{})) {
            if (only && e.with != *only) {
                continue;
            }
            for (const services::GrantEntry& g :
                 memory_.shared_with(caps_, kMemorySpace, e.with).value_or(std::vector<services::GrantEntry>{})) {
                if (live_grant(g.until) && (since == 0 || (g.granted_at && *g.granted_at >= since))) {
                    ++(g.last_recall ? used : unused);
                    if (!g.last_recall) {
                        names += (names.empty() ? " (" : ", ") + std::string("claim#") + std::to_string(g.record.v) +
                                 " to principal#" + std::to_string(e.with.v);
                    }
                }
            }
        }
        const std::size_t total = used + unused;
        return std::to_string(total) + " live grant" + (total == 1 ? "" : "s") +
               (since > 0 ? " made since tick " + std::to_string(since) : std::string{}) +
               (only ? " to principal#" + std::to_string(only->v) : std::string{}) + ": " + std::to_string(used) +
               " recalled, " + std::to_string(unused) + " never" +
               (name_unused_grants && !names.empty() ? names + ")" : std::string{}) + "\n";
    }
    const bool unused_only = w.size() > 6 && w.back() == "unused";  // M2.450
    const std::size_t m = w.size() - (unused_only ? 1 : 0);
    if ((m == 6 || (m == 8 && w[6] == "since")) && w[2] == "by" && w[4] == "by" &&
        ((w[3] == "principal" && w[5] == "use") || (w[3] == "use" && w[5] == "principal"))) {
        // `shares count by use by principal` is the same command in the other order (M2.426).
        // A trailing `unused` lists only principals holding a grant never recalled (M2.450).
        // `shares count by principal by use` (M2.382): how many of each principal's live grants they
        // recalled, in one line, principals by id; only grants made from a tick on (M2.386).
        // Reading grants notes no recall, so this is not use.
        core::Instant since = 0;
        if (m == 8) {
            const auto tick = w[7] == "0" ? std::optional<std::uint64_t>{0} : number(w[7]);
            if (!tick) {
                return kUsage;
            }
            since = core::Instant{*tick};
        }
        std::size_t total = 0;
        std::size_t recalled = 0;
        std::string each;
        for (const services::Exposure& e :
             memory_.exposure(caps_, kMemorySpace, now_).value_or(std::vector<services::Exposure>{})) {
            std::size_t live = 0;
            std::size_t used = 0;
            for (const services::GrantEntry& g :
                 memory_.shared_with(caps_, kMemorySpace, e.with).value_or(std::vector<services::GrantEntry>{})) {
                if (live_grant(g.until) && (since == 0 || (g.granted_at && *g.granted_at >= since))) {
                    ++live;
                    used += g.last_recall ? std::size_t{1} : std::size_t{0};
                }
            }
            if (live > 0) {
                if (!unused_only || used < live) {
                    each += (each.empty() ? ": " : ", ") + std::to_string(used) + " of " + std::to_string(live) +
                            " to principal#" + std::to_string(e.with.v);
                }
                total += live;
                recalled += used;
            }
        }
        return std::to_string(total) + " live grant" + (total == 1 ? "" : "s") +
               (since > 0 ? " made since tick " + std::to_string(since) : std::string{}) + ", " +
               std::to_string(recalled) + " recalled" + each + "\n";
    }
    if ((w.size() == 4 || (w.size() == 6 && w[4] == "since")) && w[2] == "by" && w[3] == "principal") {
        // `shares count by principal` (M2.346): the total and each principal's live grant count,
        // in one line, principals by id; only grants made from a tick on (M2.354). Reading grants
        // notes no recall, so this is not use.
        core::Instant since = 0;
        if (w.size() == 6) {
            const auto tick = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
            if (!tick) {
                return kUsage;
            }
            since = core::Instant{*tick};
        }
        std::size_t total = 0;
        std::string each;
        for (const services::Exposure& e :
             memory_.exposure(caps_, kMemorySpace, now_).value_or(std::vector<services::Exposure>{})) {
            const auto live = static_cast<std::size_t>(std::ranges::count_if(
                memory_.shared_with(caps_, kMemorySpace, e.with).value_or(std::vector<services::GrantEntry>{}),
                [&](const services::GrantEntry& g) {
                    return live_grant(g.until) && (since == 0 || (g.granted_at && *g.granted_at >= since));
                }));
            if (live > 0) {
                each += (total == 0 ? ": " : ", ") + std::to_string(live) + " to principal#" + std::to_string(e.with.v);
                total += live;
            }
        }
        return std::to_string(total) + " live grant" + (total == 1 ? "" : "s") +
               (since > 0 ? " made since tick " + std::to_string(since) : std::string{}) + each + "\n";
    }
    std::size_t end = w.size();
    core::Instant since = 0;
    if (end >= 4 && w[end - 2] == "since") {
        const auto tick = w[end - 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[end - 1]);
        if (!tick) {
            return kUsage;
        }
        since = core::Instant{*tick};
        end -= 2;
    }
    if (end > 3) {
        return kUsage;
    }
    const auto with = end == 3 ? number(w[2]) : std::nullopt;
    if (end == 3 && !with) {
        return kUsage;
    }
    return shares_count(with ? std::optional<core::PrincipalId>{core::PrincipalId{*with}} : std::nullopt, since);
}

std::string Shell::shares_count(std::optional<core::PrincipalId> only, core::Instant since) const {
    // `shares count` (M2.322): only how many live grants the user made, and to how many
    // principals. Reading grants notes no recall, so this is not use.
    std::size_t grants = 0;
    std::size_t principals = 0;
    for (const services::Exposure& e :
         memory_.exposure(caps_, kMemorySpace, now_).value_or(std::vector<services::Exposure>{})) {
        if (only && e.with != *only) {
            continue;  // `shares count <principal>` (M2.325)
        }
        const auto live = static_cast<std::size_t>(std::ranges::count_if(
            memory_.shared_with(caps_, kMemorySpace, e.with).value_or(std::vector<services::GrantEntry>{}),
            [&](const services::GrantEntry& g) {
                // `since <tick>` (M2.338): only grants made at or after it; an unknown time is older.
                return live_grant(g.until) && (since == 0 || (g.granted_at && *g.granted_at >= since));
            }));
        grants += live;
        principals += live > 0 ? 1 : 0;
    }
    const std::string from = since > 0 ? " made since tick " + std::to_string(since) : std::string{};
    if (only) {
        return std::to_string(grants) + " live grant" + (grants == 1 ? "" : "s") + from + " to principal#" +
               std::to_string(only->v) + "\n";
    }
    return std::to_string(grants) + " live grant" + (grants == 1 ? "" : "s") + from + " to " +
           std::to_string(principals) + " principal" + (principals == 1 ? "" : "s") + "\n";
}

std::string Shell::shares_by_principal(std::optional<core::Instant> since, bool by_use) const {
    // `shares by principal` (M2.255): per grantee, how many live grants and when the first of
    // them ends. Reading grants notes no recall, so this is not use.
    // `by use` (M2.291): grantees whose latest recall of a live grant is oldest first, those who
    // never recalled one first of all (ties in exposure order), each line saying when.
    std::vector<std::pair<std::optional<core::Instant>, std::string>> lines;
    for (const services::Exposure& e :
         memory_.exposure(caps_, kMemorySpace, now_).value_or(std::vector<services::Exposure>{})) {
        std::size_t live = 0;
        std::optional<core::Instant> first;
        std::optional<core::Instant> used;
        for (const services::GrantEntry& g :
             memory_.shared_with(caps_, kMemorySpace, e.with).value_or(std::vector<services::GrantEntry>{})) {
            if (!live_grant(g.until) || (since && (!g.granted_at || *g.granted_at < *since))) {
                continue;  // ended, or granted before the tick asked for (M2.262)
            }
            ++live;
            if (g.until) {
                first = std::min(first.value_or(*g.until), *g.until);
            }
            if (g.last_recall) {
                used = std::max(used.value_or(*g.last_recall), *g.last_recall);
            }
        }
        if (live > 0) {
            std::string line =
                "  principal#" + std::to_string(e.with.v) + ": " + std::to_string(live) + " grant" +
                (live == 1 ? "" : "s") +
                (first ? ", the first ends at tick " + std::to_string(*first) : std::string(", none ends"));
            if (by_use) {
                line += used ? ", last recalled at tick " + std::to_string(*used) : std::string(", never recalled");
            }
            lines.emplace_back(used, line + "\n");
        }
    }
    if (by_use) {
        std::ranges::stable_sort(lines, {}, [](const auto& l) { return l.first; });
    }
    std::string out;
    for (const auto& line : lines) {
        out += line.second;
    }
    if (out.empty() && since) {
        return "nothing shared since tick " + std::to_string(*since) + "\n";
    }
    return out.empty() ? "nothing shared\n" : out;
}

std::string Shell::shares(std::optional<core::PrincipalId> only, bool by_use, std::optional<core::Instant> since,
                          std::optional<core::Instant> expiring_before, bool by_age) const {
    const auto exposed = memory_.exposure(caps_, kMemorySpace, now_);
    // With `by_use` (M2.179): least recently recalled first, never-recalled before all.
    std::vector<std::pair<std::optional<core::Instant>, std::string>> lines;
    std::size_t ended = 0;
    for (const services::Exposure& e : exposed.value_or(std::vector<services::Exposure>{})) {
        if (only && e.with != *only) {
            continue;  // one principal's grants only (M2.143)
        }
        for (const services::GrantEntry& g :
             memory_.shared_with(caps_, kMemorySpace, e.with).value_or(std::vector<services::GrantEntry>{})) {
            if (!live_grant(g.until)) {
                continue;  // ended, though not yet swept: recall no longer sees it (review of #715)
            }
            if (since && (!g.granted_at || *g.granted_at < *since)) {
                continue;  // granted before the tick asked for (M2.204)
            }
            if (expiring_before && (!g.until || *g.until >= *expiring_before)) {
                continue;  // never ends, or ends at or after the tick asked for (M2.246)
            }
            std::optional<core::Instant> key = g.last_recall;
            if (by_age) {
                key = g.granted_at;
            } else if (expiring_before) {
                key = g.until;
            }
            lines.emplace_back(
                key,
                "  claim#" + std::to_string(g.record.v) + " with principal#" + std::to_string(e.with.v) +
                    ", granted at " + (g.granted_at ? "tick " + std::to_string(*g.granted_at) : "an unknown time") +
                    (g.until ? ", until tick " + std::to_string(*g.until) : std::string{}) +
                    (g.last_recall ? ", last recalled at tick " + std::to_string(*g.last_recall) : ", never recalled") +
                    "\n");
        }
    }
    // By last recall (M2.179), soonest end first (M2.246), or oldest grant first (M2.271; an
    // unknown grant time sorts first, as the oldest possible).
    if (by_use || expiring_before || by_age) {
        std::ranges::stable_sort(lines, {}, [](const auto& l) { return l.first; });
    }
    std::string out;
    for (const auto& line : lines) {
        out += line.second;
    }
    if (out.empty() && expiring_before) {
        out = "no grant " + (only ? "to principal#" + std::to_string(only->v) + " " : std::string{}) +
              "ends before tick " + std::to_string(*expiring_before) + "\n";
    } else if (out.empty() && since) {
        out = "nothing shared since tick " + std::to_string(*since) + "\n";
    } else if (out.empty()) {
        out = only ? "nothing shared with principal#" + std::to_string(only->v) + "\n" : "nothing shared\n";
    }
    // Ended grants not yet swept are counted from the records, since exposure leaves out a
    // principal whose grants have all ended (M2.178).
    for (const services::RecordEntry& r :
         memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{})) {
        for (std::size_t i = 0; i < r.shared_with.size() && i < r.shared_until.size(); ++i) {
            if ((!only || r.shared_with[i] == *only) && !live_grant(r.shared_until[i])) {
                ++ended;
            }
        }
    }
    if (ended > 0) {  // said, not hidden silently (M2.178)
        out += "  (" + std::to_string(ended) + " grant" + (ended == 1 ? " has" : "s have") +
               std::string(ended == 1 ? " ended and awaits" : " ended and await") +
               " the expiry sweep; recall no longer sees " + (ended == 1 ? "it" : "them") + ")\n";
    }
    return out;
}

std::optional<std::string> Shell::name_taken(std::string_view name, std::optional<core::ObjectId> except) const {
    // Names stay unique among open scopes (M2.172); a closed scope's old name may be reused.
    const std::vector<services::ScopeEntry> listed = knowledge_.list_scopes(caps_);
    for (const auto& [scope, named] : scope_names_) {
        if (named.name == name && scope != except &&
            std::ranges::contains(listed, scope, &services::ScopeEntry::scope)) {
            return "knowledge scope#" + std::to_string(scope.v) + " is already named \"" + std::string(name) + "\"\n";
        }
    }
    return std::nullopt;
}

std::string Shell::make_scope(const std::string& name, core::ObjectId parent, std::optional<std::size_t> limit) {
    if (auto taken = name_taken(name, std::nullopt)) {
        return *taken;
    }
    explain_as("scope: create knowledge scope \"" + name + "\"");
    const std::uint64_t n = ++next_scope_;
    const core::ObjectId scope{kScopeBase + n};
    const auto step = [this, n](std::uint64_t k, const char* what, const core::Effect& effect) {
        return typed_step(core::StepId{kScopeSteps + (2 * n) + k}, what, effect);
    };
    auto created = step(0, "create a knowledge scope",
                        core::Effect{core::Operation::Create, parent,
                                     core::ContentRef::of(services::KnowledgeService::scope_payload(scope)),
                                     core::Reversibility::Reversible, core::kTrusted, "knowledge.create_scope"});
    if (!created) {
        return "creating a knowledge scope was refused\n";
    }
    auto root = knowledge_.create_scope(*created, table_, scope, limit);
    if (!root) {
        return "creating a knowledge scope was refused\n";
    }
    caps_.add(*root);
    scope_review_->read_with(*root);
    // The scope's name is the user's first Claim in it, so the scope is in use from now on.
    core::Claim named{};
    named.id = core::ClaimId{kScopeBase + n};
    named.subject = scope;
    named.predicate = "scope.name";
    named.object = name;
    named.valid_from = now_;
    named.recorded_at = now_;
    named.status = core::EpistemicStatus::UserAsserted;
    named.owner = kUser;
    named.label = core::kTrusted;
    auto asserted = step(1, "name the knowledge scope",
                         core::Effect{core::Operation::Create, scope,
                                      core::ContentRef::of(services::KnowledgeService::payload_for(named.id)),
                                      core::Reversibility::Reversible, core::kTrusted, "knowledge.assert"});
    if (!asserted || !knowledge_.assert_claim(*asserted, named)) {
        return "created knowledge scope#" + std::to_string(scope.v) + ", but naming it was refused\n";
    }
    scope_names_.insert_or_assign(scope, ScopeName{name, named.id});
    return "created knowledge scope#" + std::to_string(scope.v) + " \"" + name + "\"" +
           (parent == kKnowledgeRoot ? std::string{} : " under scope#" + std::to_string(parent.v)) +
           (limit ? " (limit " + std::to_string(*limit) + " claims)" : std::string{}) + "\n";
}

std::expected<core::ObjectId, std::string> Shell::scope_ref(std::string_view word) const {
    // A number is an id, even when a scope is also named by it; anything else is a name (M2.132).
    if (const auto id = number(word)) {
        return core::ObjectId{*id};
    }
    // Open scopes have unique names (M2.172), so the open one wins; closed ones keep their old
    // names and are found by name only when no open scope has it.
    const std::vector<services::ScopeEntry> listed = knowledge_.list_scopes(caps_);
    std::optional<core::ObjectId> found;
    bool ambiguous = false;
    for (const auto& [scope, named] : scope_names_) {
        if (named.name != word) {
            continue;
        }
        if (std::ranges::contains(listed, scope, &services::ScopeEntry::scope)) {
            return scope;
        }
        ambiguous = found.has_value();
        found = scope;
    }
    if (ambiguous) {
        return std::unexpected("more than one closed knowledge scope is named \"" + std::string(word) +
                               "\"; use its id (see scopes)\n");
    }
    if (!found) {
        return std::unexpected("no knowledge scope is named \"" + std::string(word) + "\"\n");
    }
    return *found;
}

std::string Shell::scope_label(core::ObjectId scope) const {
    const auto named = scope_names_.find(scope);
    return "scope#" + std::to_string(scope.v) +
           (named == scope_names_.end() || named->second.name.empty() ? std::string{}
                                                                      : " \"" + named->second.name + "\"");
}

std::optional<core::Instant> Shell::last_use(core::ObjectId scope) const {
    // The latest of a scope's asserts, retractions and reads; nullopt if never used.
    const auto activity = knowledge_.scope_activity(caps_, scope);
    std::optional<core::Instant> last;
    if (activity) {
        for (const auto& at : {activity->last_assert, activity->last_retraction, activity->last_read}) {
            if (at && (!last || *at > *last)) {
                last = at;
            }
        }
    }
    return last;
}

std::string Shell::scopes_by_age(std::optional<core::ObjectId> under, std::optional<core::Instant> since) const {
    // `scopes by age` (M2.256): the open scopes, oldest first by the tick their create_scope Step
    // was decided (ties by id); a scope the shell did not create has no known age and comes last.
    // Listing is not use.
    // `under <scope>` keeps only that scope and the open scopes below it (M2.261).
    std::set<core::ObjectId> keep;
    if (under) {
        std::ranges::copy(subtree(*under), std::inserter(keep, keep.end()));
    }
    std::vector<std::pair<std::optional<core::Instant>, core::ObjectId>> order;
    for (const services::ScopeEntry& e : knowledge_.list_scopes(caps_)) {
        const std::optional<core::Instant> made = created_at(e.scope);
        if ((!under || keep.contains(e.scope)) && (!since || made.value_or(0) >= *since)) {  // M2.264
            order.emplace_back(made, e.scope);
        }
    }
    std::ranges::stable_sort(order, [](const auto& a, const auto& b) {
        if (a.first.has_value() != b.first.has_value()) {
            return a.first.has_value();
        }
        return a < b;
    });
    std::string out;
    for (const auto& [at, scope] : order) {
        out += "  " + scope_label(scope) +
               (at ? ", created at tick " + std::to_string(*at) : std::string(", created at an unknown time")) + "\n";
    }
    if (out.empty() && since) {
        return "no knowledge scopes created since tick " + std::to_string(*since) + "\n";
    }
    return out.empty() ? "no knowledge scopes\n" : out;
}

std::string Shell::scopes_by_use(bool by_size, std::optional<core::ObjectId> under,
                                 std::optional<core::Instant> since) const {
    // Open scopes, most recently used first; never-used ones last; ties by id (M2.173).
    // Each line also gives the scope's claims and limit, as `scopes` does (M2.184).
    // `under <scope>` keeps only that scope and the open scopes below it (M2.274).
    std::set<core::ObjectId> keep;
    if (under) {
        std::ranges::copy(subtree(*under), std::inserter(keep, keep.end()));
    }
    std::vector<std::pair<std::optional<core::Instant>, services::ScopeEntry>> used;
    for (const services::ScopeEntry& e : knowledge_.list_scopes(caps_)) {
        // `since <tick>` keeps only the scopes created at or after it (M2.282).
        if ((!under || keep.contains(e.scope)) && (!since || created_at(e.scope).value_or(0) >= *since)) {
            used.emplace_back(last_use(e.scope), e);
        }
    }
    // With `by_size` (M2.209): most believed claims first instead; ties by id.
    std::ranges::sort(used, [by_size](const auto& a, const auto& b) {
        if (by_size && a.second.claims != b.second.claims) {
            return a.second.claims > b.second.claims;
        }
        if (!by_size && a.first != b.first) {
            return a.first > b.first;  // nullopt compares lowest, so never-used sort last
        }
        return a.second.scope < b.second.scope;
    });
    std::string out;
    for (const auto& [last, e] : used) {
        std::string count = std::to_string(e.claims);
        if (const std::optional<std::size_t>& limit = e.limit; limit) {
            count += " of " + std::to_string(*limit) + " claims";
        } else {
            count += e.claims == 1 ? " claim" : " claims";
        }
        out += "  " + scope_label(e.scope) + ": " + count +
               (last ? ", last used at tick " + std::to_string(*last) : ", never used") + "\n";
    }
    if (out.empty() && since) {
        return "no knowledge scopes created since tick " + std::to_string(*since) + "\n";
    }
    return out.empty() ? "no knowledge scopes\n" : out;
}

std::string Shell::scopes_empty(std::optional<core::Instant> since, std::optional<core::ObjectId> under,
                                bool by_age) const {
    // Open scopes holding no believed Claim besides their name (M2.231), by id: candidates to
    // close. The shell names every scope it creates, and the name is a believed Claim. `since`
    // keeps only scopes created at or after that tick (M2.240), `under` only one subtree (M2.244).
    std::set<core::ObjectId> in_tree;
    if (under) {
        const std::vector<core::ObjectId> tree = subtree(*under);
        in_tree.insert(tree.begin(), tree.end());
    }
    // `by age` (M2.303): oldest first by creation tick, as `scopes by age`, each with its tick;
    // a scope of unknown age comes last.
    std::vector<std::pair<std::optional<core::Instant>, core::ObjectId>> order;
    for (const services::ScopeEntry& e : knowledge_.list_scopes(caps_)) {
        const std::size_t name = scope_names_.contains(e.scope) ? 1 : 0;
        const std::optional<core::Instant> made = created_at(e.scope);
        if (e.claims <= name && (!since || made.value_or(0) >= *since) && (!under || in_tree.contains(e.scope))) {
            order.emplace_back(made, e.scope);
        }
    }
    if (by_age) {
        std::ranges::stable_sort(order, [](const auto& a, const auto& b) {
            if (a.first.has_value() != b.first.has_value()) {
                return a.first.has_value();
            }
            return a < b;
        });
    }
    std::string out;
    for (const auto& [made, scope] : order) {
        out += "  " + scope_label(scope);
        if (by_age) {
            out += made ? ", created at tick " + std::to_string(*made) : std::string(", created at an unknown time");
        }
        out += "\n";
    }
    if (out.empty() && under && since) {
        return "no empty knowledge scope under " + scope_label(*under) + " created since tick " +
               std::to_string(*since) + "\n";
    }
    if (out.empty() && under) {
        return "every open knowledge scope under " + scope_label(*under) + " holds a claim besides its name\n";
    }
    if (out.empty() && since) {
        return "no empty knowledge scope created since tick " + std::to_string(*since) + "\n";
    }
    return out.empty() ? "every open knowledge scope holds a claim besides its name\n" : out;
}

std::string Shell::scopes(std::optional<core::ObjectId> under, std::optional<core::Instant> since) const {
    // Listing is not use: list_scopes and scope_activity note no read, so `scopes` never keeps a
    // scope out of the reviews (M2.124). Names come from the shell, as `find` would note a read.
    // The open scopes come as a tree (pre-order, children by id), indented by depth (M2.127).
    const auto listed = knowledge_.list_scopes(caps_, kKnowledgeRoot);
    const auto label = [this](core::ObjectId scope) { return scope_label(scope); };
    std::map<core::ObjectId, std::size_t> depth;
    std::vector<std::size_t> depths;
    for (const services::ScopeEntry& e : listed) {
        const auto up = depth.find(e.parent);
        depths.push_back(up == depth.end() ? 0 : up->second + 1);
        depth.emplace(e.scope, depths.back());
    }
    // Pre-order keeps a subtree contiguous: `under` and the entries after it that sit deeper (M2.139).
    std::size_t begin = 0;
    std::size_t end = listed.size();
    std::size_t base = 0;
    if (under) {
        const auto at = std::ranges::find(listed, *under, &services::ScopeEntry::scope);
        if (at == listed.end()) {
            const auto named = scope_names_.find(*under);
            return named == scope_names_.end() ? "no knowledge scope#" + std::to_string(under->v) + " you can read\n"
                                               : "knowledge " + label(*under) + " is closed\n";
        }
        begin = static_cast<std::size_t>(at - listed.begin());
        base = depths[begin];
        end = begin + 1;
        while (end < listed.size() && depths[end] > base) {
            ++end;
        }
    }
    std::string out;
    std::set<core::ObjectId> open;
    for (std::size_t i = begin; i < end; ++i) {
        const services::ScopeEntry& e = listed[i];
        const std::size_t d = depths[i] - base;
        open.insert(e.scope);
        if (since && created_at(e.scope).value_or(0) < *since) {
            continue;  // created before the tick asked for (M2.203)
        }
        std::string count = std::to_string(e.claims);
        if (const std::optional<std::size_t>& limit = e.limit; limit) {
            count += " of " + std::to_string(*limit) + " claims";
            if (e.claims >= *limit) {
                count += " (full: a note there is refused)";  // M2.168
            }
        } else {
            count += e.claims == 1 ? " claim" : " claims";
        }
        // How many claims it has retracted (M2.183); reading retractions is not a use of the scope.
        if (const auto gone = knowledge_.retractions(caps_, e.scope, 0); gone && !gone->empty()) {
            count += ", " + std::to_string(gone->size()) + " retracted";
        }
        out += std::string(2 * (d + 1), ' ') + label(e.scope) + ": " + count;
        const std::optional<core::Instant> last = last_use(e.scope);
        out += last ? ", last used at tick " + std::to_string(*last) : ", never used";
        if (const auto created = created_at(e.scope)) {
            out += ", created at tick " + std::to_string(*created);  // M2.195
        }
        // As the last `reviews` sweep left it (M2.134), so this listing and `reviews` agree.
        const auto is = [&e](const sim::ScopeReview::Idle& idle) { return idle.scope == e.scope; };
        if (std::ranges::any_of(scope_review_->pending(), is)) {
            out += ", idle: in reviews";
        } else if (const auto kept = std::ranges::find_if(scope_review_->dismissed(), is);
                   kept != scope_review_->dismissed().end()) {
            // A snooze is a dismissal with an end: say when it comes back, as `reviews` does (review of #699).
            if (const auto until = scope_review_->snoozed_until(*kept)) {
                out += ", snoozed in reviews until tick " + std::to_string(*until);
            } else {
                out += ", kept in reviews";
            }
        }
        out += "\n";
    }
    // Closing a scope revokes its root, so Knowledge lists it no more; in the shell only `close`
    // (or a drop that closes) takes a named scope away, so a named scope not listed is closed.
    for (const auto& [scope, named] : scope_names_) {
        if (!under && !open.contains(scope) && (!since || created_at(scope).value_or(0) >= *since)) {
            out += "  " + label(scope) + ": closed\n";
        }
    }
    if (out.empty() && since) {
        return "no knowledge scopes created since tick " + std::to_string(*since) + "\n";
    }
    return out.empty() ? "no knowledge scopes\n" : out;
}

std::string Shell::rename(core::ObjectId scope, const std::string& name) {
    const auto named = scope_names_.find(scope);
    if (named == scope_names_.end()) {
        return "no knowledge scope#" + std::to_string(scope.v) + " named here\n";
    }
    ScopeName& current = named->second;
    if (current.name == name) {
        return "knowledge scope#" + std::to_string(scope.v) + " is already named \"" + name + "\"\n";
    }
    if (auto taken = name_taken(name, scope)) {
        return *taken;
    }
    explain_as("rename: knowledge scope#" + std::to_string(scope.v) + " to \"" + name + "\"");
    const std::uint64_t n = ++next_rename_;
    const core::ClaimId retraction{kRenames + (2 * n)};
    const core::ClaimId renamed_id{kRenames + (2 * n) + 1};
    // "scope.name" is single-valued: the old name goes first, then the new one is asserted. Skipped
    // when an earlier rename already retracted the old name but was refused the new one.
    if (!current.name.empty()) {
        auto retracted =
            typed_step(core::StepId{retraction.v}, "retract the scope's old name",
                       core::Effect{core::Operation::Write, scope,
                                    core::ContentRef::of(services::KnowledgeService::payload_for(current.claim)),
                                    core::Reversibility::Compensable, core::kTrusted, "knowledge.retract"});
        if (!retracted || !knowledge_.retract(*retracted, current.claim, retraction, now_)) {
            return "renaming knowledge scope#" + std::to_string(scope.v) + " was refused; nothing changed\n";
        }
    }
    core::Claim renamed{};
    renamed.id = renamed_id;
    renamed.subject = scope;
    renamed.predicate = "scope.name";
    renamed.object = name;
    renamed.valid_from = now_;
    renamed.recorded_at = now_;
    renamed.status = core::EpistemicStatus::UserAsserted;
    renamed.owner = kUser;
    renamed.label = core::kTrusted;
    auto asserted = typed_step(core::StepId{renamed_id.v}, "name the knowledge scope",
                               core::Effect{core::Operation::Create, scope,
                                            core::ContentRef::of(services::KnowledgeService::payload_for(renamed.id)),
                                            core::Reversibility::Reversible, core::kTrusted, "knowledge.assert"});
    if (!asserted || !knowledge_.assert_claim(*asserted, renamed)) {
        current.name.clear();  // the old name is retracted either way; say so in `scopes`
        return "knowledge scope#" + std::to_string(scope.v) + "'s old name was retracted, but naming it \"" + name +
               "\" was refused\n";
    }
    current = ScopeName{name, renamed.id};
    return "renamed knowledge scope#" + std::to_string(scope.v) + " to \"" + name + "\"\n";
}

void Shell::push_typed(Typed entry) {
    typed_.push_back(std::move(entry));
    // Only the last kMaxTyped named commands are kept, so a long session's record stays bounded;
    // history says how many were let go (M2.142). Unnamed range markers take no slot of their own
    // (M2.467), but the whole record stays under twice the bound. The audit log keeps everything.
    auto named =
        static_cast<std::size_t>(std::ranges::count_if(typed_, [](const Typed& t) { return !t.what.empty(); }));
    std::size_t cut_at = 0;
    while (cut_at + 1 < typed_.size() && (named > kMaxTyped || typed_.size() - cut_at > 2 * kMaxTyped)) {
        named -= typed_[cut_at].what.empty() ? std::size_t{0} : std::size_t{1};
        ++cut_at;
    }
    if (cut_at > 0) {
        const auto& entries = log_.entries();
        for (std::size_t i = 0; i < cut_at; ++i) {
            if (typed_[i].what.empty()) {
                continue;
            }
            ++typed_dropped_;
            const std::string command = typed_[i].what.substr(0, typed_[i].what.find(':'));
            ++typed_dropped_by_command_[command];
            typed_dropped_last_at_ = typed_[i].at;
            // A dropped entry's range ends where the next kept or dropped one starts (M2.235).
            const std::size_t to = std::min(typed_[i + 1].audit_from, entries.size());
            for (std::size_t k = typed_[i].audit_from; k < to; ++k) {
                if (entries[k].verdict == core::Verdict::Denied) {
                    ++typed_dropped_refused_;
                    ++typed_dropped_refused_by_command_[command];
                    break;
                }
            }
        }
        typed_.erase(typed_.begin(), typed_.begin() + static_cast<std::ptrdiff_t>(cut_at));
    }
}

void Shell::explain_as(std::string what) {
    // From here `explain` shows this command's decisions only, as for a goal or a drop (M2.121).
    explain_from_ = log_.entries().size();
    explain_before_.clear();
    last_context_.clear();
    push_typed(Typed{now_, what, explain_from_});
    last_proposal_ = std::move(what);
}

std::expected<core::Authorized<core::StepSpec>, core::Denial> Shell::typed_step(core::StepId id, const char* what,
                                                                                const core::Effect& effect) {
    const core::StepSpec spec{id, what, {effect}, core::Budget{1, 0, 0}};
    // Typed by the user at this console: their own approval, for this Step only.
    return governor_.authorize(core::Proposal<core::StepSpec>{spec, {}, {}, core::kTrusted, {}, core::JudgeId{}}, caps_,
                               kBudget, core::UserApproval{spec.id, kUser});
}

std::string Shell::note(core::ObjectId scope, const std::string& text) {
    explain_as("note: in knowledge scope#" + std::to_string(scope.v));
    // An exact duplicate of a believed note in that scope is refused (M2.171): the shell's notes
    // and restored claims, checked without noting a read of the scope.
    const auto same = [&](core::ClaimId id) {
        const std::optional<services::ScopedClaim> b = knowledge_.believed(caps_, id);
        return b && b->scope == scope && b->claim.predicate == "note" && b->claim.object == text;
    };
    for (std::uint64_t i = 1; i <= next_note_ + next_restore_; ++i) {
        const core::ClaimId id{i <= next_note_ ? kNotes + i : kRestores + (i - next_note_)};
        if (same(id)) {
            return "already noted in knowledge scope#" + std::to_string(scope.v) + " as claim#" + std::to_string(id.v) +
                   "\n";
        }
    }
    const std::uint64_t n = ++next_note_;
    core::Claim noted{};
    noted.id = core::ClaimId{kNotes + n};
    noted.subject = scope;
    noted.predicate = "note";
    noted.object = text;
    noted.valid_from = now_;
    noted.recorded_at = now_;
    noted.status = core::EpistemicStatus::UserAsserted;
    noted.owner = kUser;
    noted.label = core::kTrusted;
    auto auth = typed_step(core::StepId{kNotes + n}, "note in a knowledge scope",
                           core::Effect{core::Operation::Create, scope,
                                        core::ContentRef::of(services::KnowledgeService::payload_for(noted.id)),
                                        core::Reversibility::Reversible, core::kTrusted, "knowledge.assert"});
    if (!auth) {
        return "noting in knowledge scope#" + std::to_string(scope.v) + " was refused\n";
    }
    if (auto done = knowledge_.assert_claim(*auth, noted); !done) {
        if (done.error().code == services::KnowledgeError::Code::QuotaExceeded) {
            const auto listed = knowledge_.list_scopes(caps_);
            const auto entry = std::ranges::find(listed, scope, &services::ScopeEntry::scope);
            std::string full = "knowledge scope#" + std::to_string(scope.v) + " is full";
            if (entry != listed.end()) {
                if (const std::optional<std::size_t>& limit = entry->limit) {
                    full += " (limit " + std::to_string(*limit) + " claims)";
                }
            }
            return full + "\n";
        }
        return "noting in knowledge scope#" + std::to_string(scope.v) + " was refused\n";
    }
    std::string out = "noted in knowledge scope#" + std::to_string(scope.v) + " as claim#" + std::to_string(noted.id.v);
    // A limited scope says how much room it has left (M2.176).
    const auto listed = knowledge_.list_scopes(caps_);
    if (const auto entry = std::ranges::find(listed, scope, &services::ScopeEntry::scope); entry != listed.end()) {
        if (const std::optional<std::size_t>& limit = entry->limit) {
            out += " (" + std::to_string(entry->claims) + " of " + std::to_string(*limit) + " claims used)";
        }
    }
    return out + "\n";
}

std::string Shell::retractions(core::ObjectId scope, bool all, bool tree, core::Instant since) const {
    // knowledge.retractions (M2.145), newest first: the latest kShownRetractions unless `all`;
    // with `tree`, retractions_tree over the scope and those under it, closed ones too (M2.163).
    const auto listed =
        tree ? knowledge_.retractions_tree(caps_, scope, since) : knowledge_.retractions(caps_, scope, since);
    if (!listed) {
        return "reading knowledge scope#" + std::to_string(scope.v) + " was refused\n";
    }
    if (listed->empty()) {
        return "nothing was retracted in knowledge scope#" + std::to_string(scope.v) +
               (since > 0 ? " since tick " + std::to_string(since) : std::string{}) + "\n";
    }
    // Knowledge orders same-tick retractions by the retracted Claim's id, not by when they were
    // made; the Governor's audit id is that order, so newest first is by (tick, audit id) (review
    // of #710). A retraction without an audit id sorts by its own retraction id after those.
    std::vector<const services::RetractedClaim*> order;
    for (const services::RetractedClaim& r : *listed) {
        order.push_back(&r);
    }
    const auto key = [](const services::RetractedClaim* r) {
        return std::tuple{r->at, r->note.audit.has_value() ? 0 : 1,
                          r->note.audit.has_value() ? r->note.audit->v : r->note.retraction.v};
    };
    std::ranges::stable_sort(order, [&key](const auto* a, const auto* b) { return key(a) > key(b); });
    const std::size_t shown = all ? order.size() : std::min(order.size(), kShownRetractions);
    std::string out;
    for (std::size_t i = 0; i < shown; ++i) {
        const services::RetractedClaim& r = *order[i];
        out += "  tick " + std::to_string(r.at) + " claim#" + std::to_string(r.claim.id.v) + " " + r.claim.predicate +
               ": " + r.claim.object + ", retracted" + reason_text(r.note.reason) +
               (tree ? " (in scope#" + std::to_string(r.scope.v) + ")" : std::string{}) + "\n";
    }
    if (const std::size_t earlier = listed->size() - shown; earlier > 0) {
        out += "  (" + std::to_string(earlier) + " earlier; retractions " + std::to_string(scope.v) +
               (tree ? " tree" : "") + " all lists every one)\n";
    }
    return out;
}

std::optional<std::string> Shell::why_memory(core::ClaimId record) const {
    // A Memory record (M2.144): read_own and list note no recall, so asking why is not use.
    const auto own = memory_.read_own(caps_, kMemorySpace, record);
    const auto listed = memory_.list(caps_, kMemorySpace);
    if (!own || !listed) {
        return std::nullopt;
    }
    const auto entry = std::ranges::find(*listed, record, &services::RecordEntry::id);
    if (entry == listed->end()) {
        return std::nullopt;
    }
    const auto ids = [](std::span<const core::ClaimId> claims) {
        std::string out;
        for (const core::ClaimId c : claims) {
            out += " claim#" + std::to_string(c.v);
        }
        return out;
    };
    std::string out = "  memory claim#" + std::to_string(record.v) + " " + own->predicate + ": " + own->object + " (" +
                      entry->kind + ", recorded at tick " + std::to_string(entry->recorded_at);
    if (const std::optional<core::Instant>& expires = entry->expires_at; expires) {
        out += ", expires at tick " + std::to_string(*expires);
    }
    out += ")\n";
    const auto& cites = own->provenance.evidence_claims;
    out += cites.empty() ? "  cites nothing\n" : "  cites" + ids(cites) + "\n";
    // Who forgetting it takes along, as `forget` would show (cascade_of walks cited_by).
    const auto along = cascade_of(record).value_or(std::vector<core::ClaimId>{});
    out += along.empty() ? "  no record cites it\n" : "  cited by" + ids(along) + " (forgotten with it)\n";
    for (std::size_t i = 0; i < entry->shared_with.size(); ++i) {
        if (i < entry->shared_until.size() && !live_grant(entry->shared_until[i])) {
            continue;  // ended (review of #715)
        }
        out += "  shared with principal#" + std::to_string(entry->shared_with[i].v);
        if (i < entry->shared_until.size()) {
            if (const std::optional<core::Instant>& until = entry->shared_until[i]; until) {
                out += " until tick " + std::to_string(*until);
            }
        }
        out += "\n";
    }
    std::vector<core::ClaimId> copies;
    for (const auto& c : knowledge_.promoted_from(caps_, record)) {
        copies.push_back(c.claim.id);
    }
    if (!copies.empty()) {
        out += "  promoted into knowledge as" + ids(copies) + "\n";
    }
    // The typed command whose Step recorded it, if one did (M2.202): `remember` records carry
    // their Step in provenance; a goal's records were not typed and say nothing here.
    if (const auto typed = typed_for_step(own->provenance.step)) {
        out += "  recorded by the typed command " + typed->what + " at tick " + std::to_string(typed->at) + "\n";
    }
    return out;
}

std::string Shell::why(core::ClaimId claim) const {
    // knowledge.why (M2.129): read-only, each Claim of the chain once, breadth first.
    const auto chain = knowledge_.why(caps_, claim);
    if (!chain) {
        if (auto remembered = why_memory(claim)) {
            return *remembered;
        }
        // A record another principal shares with the user (M2.165): its metadata, as `shared`
        // lists it; the content only through `recall`, which counts as using the grant.
        for (const services::SharedEntry& e :
             memory_.shared_into(caps_, kMemorySpace, now_).value_or(std::vector<services::SharedEntry>{})) {
            if (e.id != claim) {
                continue;
            }
            std::string out = "  memory claim#" + std::to_string(claim.v) + " shared with you by principal#" +
                              std::to_string(e.owner.v) + " (" + e.kind + ", recorded at tick " +
                              std::to_string(e.recorded_at);
            if (const std::optional<core::Instant>& until = e.until; until) {
                out += ", until tick " + std::to_string(*until);
            }
            return out + ")\n  its content: recall " + std::to_string(claim.v) + " (counts as using the share)\n";
        }
        return "no knowledge claim#" + std::to_string(claim.v) + " you can read, and no memory claim#" +
               std::to_string(claim.v) + " in your space\n";
    }
    std::string out;
    for (const services::WhyStep& step : *chain) {
        out += "  claim#" + std::to_string(step.id.v);
        if (!step.claim) {
            out += " (not in a scope you can read)\n";
            continue;
        }
        const core::Claim& c = *step.claim;
        out += " about object#" + std::to_string(c.subject.v) + ": " + c.predicate + " = " + c.object + ", step " +
               std::to_string(c.provenance.step.v) + ", recorded at tick " + std::to_string(c.recorded_at);
        if (step.retracted) {
            out += ", retracted by claim#" + std::to_string(step.retracted->retraction.v) +
                   reason_text(step.retracted->reason);
            // The typed command that retracted it, when one did (M2.213): a typed retraction's Step
            // carries the retraction Claim's id.
            if (const auto typed = typed_for_step(core::StepId{step.retracted->retraction.v})) {
                out += " (typed command " + typed->what + " at tick " + std::to_string(typed->at) + ")";
            }
        } else if (c.valid_to && *c.valid_to == c.valid_from) {
            // A retraction is recorded as a copy with an empty valid interval: it was never believed.
            out += ", the retraction of claim#" + std::to_string(c.supersedes.value_or(core::ClaimId{}).v) +
                   ", never believed";
        } else if (knowledge_.believed(caps_, step.id)) {
            out += ", believed";
        } else {
            out += ", not believed now";
        }
        out += "\n";
        for (const core::ClaimId cited : step.cites) {
            out += "    cites claim#" + std::to_string(cited.v) + "\n";
        }
    }
    return out + written_by(claim);
}

std::string Shell::written_by(core::ClaimId claim) const {
    // The typed command whose Step wrote `claim` (M2.185): the shell's typed Steps carry the id
    // of the Claim they write, so find its audit record, then the typed range holding it.
    const auto typed = typed_for_step(core::StepId{claim.v});
    return typed ? "  written by \"" + typed->what + "\" at tick " + std::to_string(typed->at) + "\n" : std::string{};
}

std::optional<Shell::Typed> Shell::typed_for_step(core::StepId step) const {
    const auto& entries = log_.entries();
    const auto at = std::ranges::find_if(entries, [&](const core::AuditRecord& r) { return r.step == step; });
    if (at == entries.end()) {
        return std::nullopt;
    }
    const auto k = static_cast<std::size_t>(at - entries.begin());
    for (std::size_t i = typed_.size(); i-- > 0;) {
        if (typed_[i].audit_from <= k) {
            if (typed_[i].what.empty()) {
                return std::nullopt;
            }
            return typed_[i];
        }
    }
    return std::nullopt;
}

std::optional<core::Instant> Shell::created_at(core::ObjectId scope) const {
    // When the shell's create_scope Step for `scope` was decided (M2.195): its audit record's time,
    // which outlives the bounded typed-command history.
    if (scope.v <= kScopeBase) {
        return std::nullopt;
    }
    const core::StepId step{kScopeSteps + (2 * (scope.v - kScopeBase))};
    const auto& entries = log_.entries();
    const auto at = std::ranges::find_if(entries, [&](const core::AuditRecord& r) { return r.step == step; });
    return at == entries.end() ? std::nullopt : std::optional<core::Instant>{at->at};
}

std::string Shell::why_scope(std::string_view word) const {
    // `why scope <scope>` (M2.191): which typed command created it, when, and under which scope.
    const auto scope = scope_ref(word);
    if (!scope) {
        return scope.error();
    }
    std::string out = "  " + scope_label(*scope);
    for (const services::ScopeEntry& e : knowledge_.list_scopes(caps_)) {
        if (e.scope == *scope) {
            out += e.parent == kKnowledgeRoot ? ", a top-level scope" : ", under " + scope_label(e.parent);
        }
    }
    out += "\n";
    const std::uint64_t n = scope->v - kScopeBase;
    if (const auto typed = typed_for_step(core::StepId{kScopeSteps + (2 * n)})) {
        out += "  created at tick " + std::to_string(typed->at) + " by the typed command " + typed->what + "\n";
    }
    // Its renames, oldest first, each with the typed command and tick (M2.215); a rename the
    // Governor refused in part changed nothing for good and is left out. Older ones than the
    // typed history keeps are in the audit log.
    const std::string prefix = "rename: knowledge scope#" + std::to_string(scope->v) + " to ";
    const auto& entries = log_.entries();
    for (std::size_t i = 0; i < typed_.size(); ++i) {
        if (!typed_[i].what.starts_with(prefix)) {
            continue;
        }
        const std::size_t to = i + 1 < typed_.size() ? typed_[i + 1].audit_from : entries.size();
        bool allowed = to > typed_[i].audit_from;
        for (std::size_t k = typed_[i].audit_from; k < to && k < entries.size(); ++k) {
            allowed = allowed && entries[k].verdict != core::Verdict::Denied;
        }
        if (allowed) {
            out +=
                "  renamed at tick " + std::to_string(typed_[i].at) + " by the typed command " + typed_[i].what + "\n";
        }
    }
    return out;
}

std::optional<Shell::ScopedClaim> Shell::knowledge_claim(core::ClaimId claim) const {
    const auto chain = knowledge_.why(caps_, claim);
    const auto scope = knowledge_.scope_of(caps_, claim);
    if (!chain || chain->empty() || !scope) {
        return std::nullopt;
    }
    const std::optional<core::Claim>& first = chain->front().claim;
    if (!first) {
        return std::nullopt;
    }
    return ScopedClaim{*first, *scope};
}

std::string Shell::retract(core::ClaimId claim) {
    const auto found = knowledge_claim(claim);
    if (!found) {
        return "no knowledge claim#" + std::to_string(claim.v) + " you can read\n";
    }
    if (found->claim.predicate == "scope.name") {
        return "claim#" + std::to_string(claim.v) + " is a scope's name; use rename\n";
    }
    if (knowledge_.retraction(caps_, claim)) {
        return "claim#" + std::to_string(claim.v) + " is already retracted\n";
    }
    explain_as("retract: knowledge claim#" + std::to_string(claim.v));
    if (auto refused = retract_typed(claim, found->scope)) {
        return *refused;
    }
    return "retracted claim#" + std::to_string(claim.v) + "\n";
}

std::optional<std::string> Shell::retract_typed(core::ClaimId claim, core::ObjectId scope) {
    const core::ClaimId retraction{kRetracts + ++next_retract_};
    auto auth = typed_step(core::StepId{retraction.v}, "retract a knowledge claim",
                           core::Effect{core::Operation::Write, scope,
                                        core::ContentRef::of(services::KnowledgeService::payload_for(claim)),
                                        core::Reversibility::Compensable, core::kTrusted, "knowledge.retract"});
    if (!auth) {
        return "retracting claim#" + std::to_string(claim.v) + " was refused\n";
    }
    if (auto done = knowledge_.retract(*auth, claim, retraction, now_); !done) {
        return done.error().code == services::KnowledgeError::Code::DependentsLive
                   ? "claim#" + std::to_string(claim.v) + " is still cited by claim#" +
                         std::to_string(done.error().conflict.value_or(core::ClaimId{}).v) + "; retract that first\n"
                   : "retracting claim#" + std::to_string(claim.v) + " was refused\n";
    }
    return std::nullopt;
}

std::string Shell::restore(core::ClaimId claim) {
    const auto found = knowledge_claim(claim);
    if (!found) {
        return "no knowledge claim#" + std::to_string(claim.v) + " you can read\n";
    }
    // A scope's name changes only by rename, which keeps one believed name per scope; restoring an
    // old name Claim beside the current one would give the scope two (review of #696).
    if (found->claim.predicate == "scope.name") {
        return "claim#" + std::to_string(claim.v) + " is a scope's name; use rename\n";
    }
    if (!knowledge_.retraction(caps_, claim)) {
        return "claim#" + std::to_string(claim.v) + " was not retracted\n";
    }
    // A promoted copy comes back only while its Memory record does: never undo a forget (M2.135).
    if (const auto source = promoted_.find(claim); source != promoted_.end() && !cascade_of(source->second)) {
        return "claim#" + std::to_string(claim.v) + " cannot be restored: its memory source claim#" +
               std::to_string(source->second.v) + " was forgotten\n";
    }
    explain_as("restore: knowledge claim#" + std::to_string(claim.v));
    const core::ClaimId restored{kRestores + ++next_restore_};
    auto auth =
        typed_step(core::StepId{restored.v}, "restore a knowledge claim",
                   core::Effect{core::Operation::Write, found->scope,
                                core::ContentRef::of(services::KnowledgeService::restore_payload(claim, restored)),
                                core::Reversibility::Compensable, found->claim.label, "knowledge.restore"});
    if (!auth) {
        return "restoring claim#" + std::to_string(claim.v) + " was refused\n";
    }
    if (auto done = knowledge_.restore(*auth, claim, restored, now_); !done) {
        using Code = services::KnowledgeError::Code;
        switch (done.error().code) {
            case Code::NotRestorable:
                return "claim#" + std::to_string(claim.v) +
                       " cannot be restored (already restored, its scope was closed, or its evidence is gone)\n";
            case Code::Contradiction:
                return "claim#" + std::to_string(claim.v) + " contradicts claim#" +
                       std::to_string(done.error().conflict.value_or(core::ClaimId{}).v) + ", believed now\n";
            default: return "restoring claim#" + std::to_string(claim.v) + " was refused\n";
        }
    }
    // The restored copy comes from the same Memory record, so a later forget guards it too and a
    // restore of it after that forget is refused (review of #700).
    if (const auto source = promoted_.find(claim); source != promoted_.end()) {
        promoted_.insert_or_assign(restored, source->second);
    }
    return "restored claim#" + std::to_string(claim.v) + " as claim#" + std::to_string(restored.v) + "\n";
}

std::string Shell::promote(core::ClaimId record, core::ObjectId scope) {
    const std::array<core::ClaimId, 1> only{record};
    const auto recalled = memory_.recall(caps_, kMemorySpace, services::Pattern{}, now_, only);
    if (!recalled || recalled->empty() || cascade_of(record) == std::nullopt) {
        return "no memory claim#" + std::to_string(record.v) + " in your space\n";
    }
    const core::Claim& source = recalled->front();
    explain_as("promote: memory claim#" + std::to_string(record.v) + " into knowledge scope#" +
               std::to_string(scope.v));
    const core::ClaimId copy{kPromotes + ++next_promote_};
    auto auth = typed_step(core::StepId{copy.v}, "promote a memory record into knowledge",
                           core::Effect{core::Operation::Create, scope,
                                        core::ContentRef::of(services::KnowledgeService::promote_payload(record, copy)),
                                        core::Reversibility::Reversible, source.label, "knowledge.promote"});
    if (!auth) {
        return "promoting memory claim#" + std::to_string(record.v) + " was refused\n";
    }
    if (auto done = knowledge_.promote(*auth, source, copy, now_); !done) {
        return done.error().code == services::KnowledgeError::Code::QuotaExceeded
                   ? "knowledge scope#" + std::to_string(scope.v) + " is full\n"
                   : "promoting memory claim#" + std::to_string(record.v) + " was refused\n";
    }
    promoted_.insert_or_assign(copy, record);
    return "promoted memory claim#" + std::to_string(record.v) + " into knowledge scope#" + std::to_string(scope.v) +
           " as claim#" + std::to_string(copy.v) + "\n";
}

std::optional<std::string> Shell::promoted_block(core::ClaimId record, std::span<const core::ClaimId> along) const {
    // Forgetting a record whose copy Knowledge still believes would leave its content believed
    // there: the user retracts the copies first (M2.135).
    std::vector<core::ClaimId> sources{record};
    sources.insert(sources.end(), along.begin(), along.end());
    for (const core::ClaimId source : sources) {
        const auto copies = knowledge_.promoted_from(caps_, source);
        if (!copies.empty()) {
            std::string out = "memory claim#" + std::to_string(source.v) + " was promoted into knowledge as";
            for (const auto& c : copies) {
                out += " claim#" + std::to_string(c.claim.id.v);
            }
            return out + "; retract it first\n";
        }
    }
    return std::nullopt;
}

std::string Shell::ask(core::ObjectId scope, std::optional<std::string> predicate,
                       std::optional<core::Instant> since) const {
    std::string with = predicate ? " with predicate \"" + *predicate + "\"" : std::string{};
    if (since) {
        with += " recorded since tick " + std::to_string(*since);
    }
    const auto claims = knowledge_.query(caps_, scope, services::Pattern{.predicate = std::move(predicate)},
                                         services::AsOf{now_, now_});
    if (!claims) {
        return "reading knowledge scope#" + std::to_string(scope.v) + " was refused\n";
    }
    std::string out;
    for (const core::Claim& c : *claims) {
        if (since && c.recorded_at < *since) {
            continue;  // recorded before the tick asked for (M2.166)
        }
        out += "  claim#" + std::to_string(c.id.v) + " " + c.predicate + ": " + c.object + "\n";
    }
    if (out.empty()) {
        return "knowledge scope#" + std::to_string(scope.v) + " holds nothing believed now" + with + "\n";
    }
    return out;
}

std::string Shell::notes(core::ObjectId scope, std::optional<core::Instant> since, bool with_age) const {
    // `notes <scope>` (M2.210): the believed notes only, oldest first, with when each was written.
    // A query is a read of the scope, as `ask` is.
    const auto claims =
        knowledge_.query(caps_, scope, services::Pattern{.predicate = "note"}, services::AsOf{now_, now_});
    if (!claims) {
        return "reading knowledge scope#" + std::to_string(scope.v) + " was refused\n";
    }
    std::vector<const core::Claim*> order;
    for (const core::Claim& c : *claims) {
        if (!since || c.recorded_at >= *since) {
            order.push_back(&c);
        }
    }
    std::ranges::stable_sort(order, {}, [](const core::Claim* c) { return std::pair{c->recorded_at, c->id}; });
    std::string out;
    for (const core::Claim* c : order) {
        out += "  tick " + std::to_string(c->recorded_at) + " claim#" + std::to_string(c->id.v) + ": " + c->object;
        if (with_age) {  // `notes <scope> by age` (M2.286): how many ticks ago it was written
            const core::Instant age = now_ >= c->recorded_at ? now_ - c->recorded_at : 0;
            out += ", " + std::to_string(age) + " tick" + (age == 1 ? "" : "s") + " old";
        }
        out += "\n";
    }
    if (out.empty() && since) {
        return "no notes believed in " + scope_label(scope) + " written since tick " + std::to_string(*since) + "\n";
    }
    return out.empty() ? "no notes believed in " + scope_label(scope) + "\n" : out;
}

// `records ...` parsing, kept out of handle() for its size (M2.302).
std::string Shell::records_command(const std::vector<std::string_view>& w) const {
    const bool name_unused = w.size() > 4 && w.back() == "unused";  // M2.461
    const std::size_t mn = w.size() - (name_unused ? 1 : 0);
    if ((mn == 4 || (mn == 6 && (w[4] == "as" || w[4] == "since")) || (mn == 8 && w[4] == "as" && w[6] == "since")) &&
        w[1] == "count" && w[2] == "by" && w[3] == "use") {
        // `records count by use` (M2.368): how many live records the user recalled and how many
        // never, in one line; of one kind only (M2.369), only those recorded from a tick on
        // (M2.374), or both (M2.384). A trailing `unused` names the records never recalled
        // (M2.461). recall_stats and list note no recall, so this is not use.
        const bool as = mn >= 6 && w[4] == "as";
        std::optional<std::uint64_t> since{0};
        if (mn > 4 && (!as || mn == 8)) {
            since = w[mn - 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[mn - 1]);
        }
        if (!since) {
            return "usage: records count by use [as <kind>] [since <tick>]\n";
        }
        std::set<core::ClaimId> of_kind;
        if (as) {
            for (const services::RecordEntry& r :
                 memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{})) {
                if (r.kind == w[5]) {
                    of_kind.insert(r.id);
                }
            }
        }
        std::size_t used = 0;
        std::size_t unused = 0;
        std::string names;
        for (const services::RecallStat& r :
             memory_.recall_stats(caps_, kMemorySpace).value_or(std::vector<services::RecallStat>{})) {
            if ((!as || of_kind.contains(r.record)) && r.recorded_at >= core::Instant{*since}) {
                ++(r.last_recall ? used : unused);
                if (!r.last_recall) {
                    names += (names.empty() ? " (" : ", ") + std::string("claim#") + std::to_string(r.record.v);
                }
            }
        }
        const std::size_t total = used + unused;
        return std::to_string(total) + " live record" + (total == 1 ? "" : "s") +
               (as ? " of kind " + std::string(w[5]) : std::string{}) +
               (*since > 0 ? " recorded since tick " + std::to_string(*since) : std::string{}) + ": " +
               std::to_string(used) + " recalled, " + std::to_string(unused) + " never" +
               (name_unused && !names.empty() ? names + ")" : std::string{}) + "\n";
    }
    const bool unused_only = w.size() > 6 && w.back() == "unused";  // M2.451
    const std::size_t m = w.size() - (unused_only ? 1 : 0);
    if ((m == 6 || (m == 8 && w[6] == "since")) && w[1] == "count" && w[2] == "by" && w[4] == "by" &&
        ((w[3] == "kind" && w[5] == "use") || (w[3] == "use" && w[5] == "kind"))) {
        // `records count by use by kind` is the same command in the other order (M2.408).
        // A trailing `unused` lists only kinds with a live record never recalled (M2.451).
        // `records count by kind by use` (M2.391): how many of each kind's live records the user
        // recalled, in one line, kinds by name; only records recorded from a tick on (M2.395). list
        // and recall_stats note no recall, so this is not use.
        std::optional<std::uint64_t> since{0};
        if (m == 8) {
            since = w[7] == "0" ? std::optional<std::uint64_t>{0} : number(w[7]);
        }
        if (!since) {
            return "usage: records count by kind [since <tick> | by use [since <tick>]]\n";
        }
        std::map<core::ClaimId, std::string> kind_of;
        std::map<std::string, std::pair<std::size_t, std::size_t>, std::less<>> counts;  // recalled, live
        for (const services::RecordEntry& r :
             memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{})) {
            if (r.recorded_at < core::Instant{*since}) {
                continue;
            }
            kind_of.emplace(r.id, r.kind);
            ++counts[std::string(r.kind)].second;
        }
        std::size_t recalled = 0;
        for (const services::RecallStat& r :
             memory_.recall_stats(caps_, kMemorySpace).value_or(std::vector<services::RecallStat>{})) {
            if (const auto it = kind_of.find(r.record); r.last_recall && it != kind_of.end()) {
                ++counts[it->second].first;
                ++recalled;
            }
        }
        std::string out = std::to_string(kind_of.size()) + " live record" + (kind_of.size() == 1 ? "" : "s") +
                          (*since > 0 ? " recorded since tick " + std::to_string(*since) : std::string{}) + ", " +
                          std::to_string(recalled) + " recalled";
        const char* sep = ": ";
        for (const auto& [kind, n] : counts) {
            if (!unused_only || n.first < n.second) {
                out += sep + std::to_string(n.first) + " of " + std::to_string(n.second) + " " + kind;
                sep = ", ";
            }
        }
        return out + "\n";
    }
    if ((w.size() == 4 || (w.size() == 6 && w[4] == "since")) && w[1] == "count" && w[2] == "by" && w[3] == "kind") {
        // `records count by kind` (M2.345): the total and each kind's live record count, in one
        // line, kinds by name; from a tick on (M2.353). memory.list notes no recall, so this is not use.
        std::optional<std::uint64_t> since{0};
        if (w.size() == 6) {
            since = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
        }
        if (!since) {
            return "usage: records count by kind [since <tick>]\n";
        }
        std::map<std::string, std::size_t, std::less<>> counts;
        std::size_t total = 0;
        for (const services::RecordEntry& r :
             memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{})) {
            if (r.recorded_at >= core::Instant{*since}) {
                ++counts[std::string(r.kind)];
                ++total;
            }
        }
        std::string out = std::to_string(total) + " live record" + (total == 1 ? "" : "s") +
                          (*since > 0 ? " recorded since tick " + std::to_string(*since) : std::string{});
        const char* sep = ": ";
        for (const auto& [kind, n] : counts) {
            out += sep + std::to_string(n) + " " + kind;
            sep = ", ";
        }
        return out + "\n";
    }
    if ((w.size() == 2 || (w.size() == 4 && (w[2] == "as" || w[2] == "since")) ||
         (w.size() == 6 && w[2] == "as" && w[4] == "since")) &&
        w[1] == "count") {
        // Only how many live records (M2.323), of one kind (M2.323), recorded from a tick on
        // (M2.324), or both (M2.339); memory.list notes no recall, so this is not use.
        const bool as = w.size() >= 4 && w[2] == "as";
        std::optional<std::uint64_t> since{0};
        if (w.size() == 6 || (w.size() == 4 && !as)) {
            const std::string_view tick = w.back();
            since = tick == "0" ? std::optional<std::uint64_t>{0} : number(tick);
        }
        if (!since) {
            return "usage: records count [as <kind>] [since <tick>]\n";
        }
        const auto listed = memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{});
        const auto n = static_cast<std::size_t>(std::ranges::count_if(listed, [&](const services::RecordEntry& r) {
            return (!as || r.kind == w[3]) && r.recorded_at >= core::Instant{*since};
        }));
        return std::to_string(n) + " live record" + (n == 1 ? "" : "s") +
               (as ? " of kind " + std::string(w[3]) : std::string{}) +
               (*since > 0 ? " recorded since tick " + std::to_string(*since) : std::string{}) + "\n";
    }
    if (w.size() == 3 && w[1] == "by" && w[2] == "use") {
        return records(std::nullopt, true);
    }
    if (w.size() == 7 && w[1] == "by" && w[2] == "use" && w[3] == "as" && w[5] == "since") {  // M2.283
        const auto since = w[6] == "0" ? std::optional<std::uint64_t>{0} : number(w[6]);
        return since ? records(std::string(w[4]), true, core::Instant{*since})
                     : "usage: records by use [as <kind>] since <tick>\n";
    }
    if (w.size() == 5 && w[1] == "by" && w[2] == "use" && w[3] == "since") {  // M2.278
        const auto since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
        return since ? records(std::nullopt, true, core::Instant{*since})
                     : "usage: records by use [as <kind>] since <tick>\n";
    }
    if (w.size() == 4 && w[2] == "by" && w[3] == "use") {
        return records(std::string(w[1]), true);  // one kind, by use (M2.182)
    }
    if (w.size() == 4 && w[2] == "by" && w[3] == "size") {
        return records(std::string(w[1]), false, std::nullopt, false, true);  // one kind, by size (M2.219)
    }
    if (w.size() >= 3 && w[1] == "by" && w[2] == "age") {  // M2.267; `as <kind>` M2.268; `since` M2.270
        std::size_t i = 3;
        std::optional<std::string> kind;
        if (i + 1 < w.size() && w[i] == "as") {
            kind = std::string(w[i + 1]);
            i += 2;
        }
        std::optional<core::Instant> since;
        if (i + 1 < w.size() && w[i] == "since") {
            const auto tick = w[i + 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[i + 1]);
            if (tick) {
                since = core::Instant{*tick};
                i += 2;
            }
        }
        return i == w.size() ? records_by_age(kind, since) : "usage: records by age [as <kind>] [since <tick>]\n";
    }
    if (w.size() == 7 && w[1] == "by" && w[2] == "size" && w[3] == "as" && w[5] == "since") {  // M2.302
        const auto since = w[6] == "0" ? std::optional<std::uint64_t>{0} : number(w[6]);
        return since ? records(std::string(w[4]), false, core::Instant{*since}, false, true)
                     : "usage: records by size [as <kind>] since <tick>\n";
    }
    if (w.size() == 5 && w[1] == "by" && w[2] == "size" && w[3] == "since") {  // M2.298
        const auto since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
        return since ? records(std::nullopt, false, core::Instant{*since}, false, true)
                     : "usage: records by size [as <kind>] since <tick>\n";
    }
    if (w.size() == 3 && w[1] == "by" && w[2] == "size") {  // largest first (M2.199)
        return records(std::nullopt, false, std::nullopt, false, true);
    }
    if (w.size() == 2 && w[1] == "shared") {  // only those shared with someone now (M2.198)
        return records(std::nullopt, false, std::nullopt, true);
    }
    if (w.size() >= 2 && w[1] == "expiring") {  // M2.233; `as <kind>` M2.239
        const bool as = w.size() == 6 && w[4] == "as";
        const auto before = (w.size() == 4 || as) && w[2] == "before" ? number(w[3]) : std::nullopt;
        return before ? records(as ? std::optional<std::string>(w[5]) : std::nullopt, false, std::nullopt, false, false,
                                core::Instant{*before})
                      : "usage: records expiring before <tick> [as <kind>]\n";
    }
    if (w.size() == 3 && w[1] == "since") {  // M2.189
        const auto since = w[2] == "0" ? std::optional<std::uint64_t>{0} : number(w[2]);
        return since ? records(std::nullopt, false, core::Instant{*since}) : "usage: records since <tick>\n";
    }
    if (w.size() == 4 && w[2] == "since") {  // one kind, since a tick (M2.216)
        const auto since = w[3] == "0" ? std::optional<std::uint64_t>{0} : number(w[3]);
        return since ? records(std::string(w[1]), false, core::Instant{*since})
                     : "usage: records <kind> since <tick>\n";
    }
    if (w.size() > 2) {
        return "usage: records [<kind>] [by use] | records since <tick> | records by size\n";
    }
    return records(w.size() == 2 ? std::optional<std::string>(w[1]) : std::nullopt);
}

// `notes ...` parsing (M2.210; `since <tick>` M2.214), kept out of handle() for its size (M2.305).
std::string Shell::notes_command(const std::vector<std::string_view>& w) const {
    if ((w.size() == 6 || (w.size() == 8 && w[6] == "since")) && w[2] == "tree" && w[3] == "count" && w[4] == "by" &&
        w[5] == "scope") {
        // `notes <scope> tree count by scope` (M2.360): each subtree scope's believed note count in
        // one line, root first; only notes written from a tick on (M2.373). A read of each, as
        // `notes` is.
        std::optional<std::uint64_t> since{0};
        if (w.size() == 8) {
            since = w[7] == "0" ? std::optional<std::uint64_t>{0} : number(w[7]);
        }
        if (!since) {
            return "usage: notes <scope> tree count by scope [since <tick>]\n";
        }
        const auto scope = scope_ref(w[1]);
        if (!scope) {
            return scope.error();
        }
        std::size_t total = 0;
        std::string each;
        const char* sep = ": ";
        for (const core::ObjectId s : subtree(*scope)) {
            const auto claims =
                knowledge_.query(caps_, s, services::Pattern{.predicate = "note"}, services::AsOf{now_, now_});
            const auto n =
                claims ? static_cast<std::size_t>(std::ranges::count_if(
                             *claims, [&](const core::Claim& c) { return c.recorded_at >= core::Instant{*since}; }))
                       : std::size_t{0};
            each += sep + scope_label(s) + " " + std::to_string(n);
            sep = ", ";
            total += n;
        }
        return std::to_string(total) + " note" + (total == 1 ? " is" : "s are") + " believed in " +
               scope_label(*scope) + " or under it" +
               (*since > 0 ? " written since tick " + std::to_string(*since) : std::string{}) + each + "\n";
    }
    if ((w.size() == 4 || (w.size() == 6 && w[4] == "since")) && w[2] == "tree" && w[3] == "count") {
        // Only how many, in the scope and every scope under it (M2.340), written from a tick on
        // (M2.347); a read of each, as `notes` is.
        std::optional<std::uint64_t> since{0};
        if (w.size() == 6) {
            since = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
        }
        if (!since) {
            return "usage: notes <scope> tree count [since <tick>]\n";
        }
        const auto scope = scope_ref(w[1]);
        if (!scope) {
            return scope.error();
        }
        std::size_t n = 0;
        for (const core::ObjectId s : subtree(*scope)) {
            const auto claims =
                knowledge_.query(caps_, s, services::Pattern{.predicate = "note"}, services::AsOf{now_, now_});
            if (claims) {
                n += static_cast<std::size_t>(std::ranges::count_if(
                    *claims, [&](const core::Claim& c) { return c.recorded_at >= core::Instant{*since}; }));
            }
        }
        return std::to_string(n) + " note" + (n == 1 ? " is" : "s are") + " believed in " + scope_label(*scope) +
               " or under it" + (*since > 0 ? " written since tick " + std::to_string(*since) : std::string{}) + "\n";
    }
    if ((w.size() == 3 || (w.size() == 5 && w[3] == "since")) && w[2] == "count") {
        // Only how many (M2.327), from a tick on (M2.331); a read of the scope, as `notes` is.
        std::optional<std::uint64_t> since{0};
        if (w.size() == 5) {
            since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
        }
        if (!since) {
            return "usage: notes <scope> count [since <tick>]\n";
        }
        const auto scope = scope_ref(w[1]);
        if (!scope) {
            return scope.error();
        }
        const auto claims =
            knowledge_.query(caps_, *scope, services::Pattern{.predicate = "note"}, services::AsOf{now_, now_});
        if (!claims) {
            return "reading knowledge scope#" + std::to_string(scope->v) + " was refused\n";
        }
        const auto n = static_cast<std::size_t>(std::ranges::count_if(
            *claims, [&](const core::Claim& c) { return c.recorded_at >= core::Instant{*since}; }));
        return std::to_string(n) + " note" + (n == 1 ? " is" : "s are") + " believed in " + scope_label(*scope) +
               (*since > 0 ? " written since tick " + std::to_string(*since) : std::string{}) + "\n";
    }
    constexpr const char* kUsage =
        "usage: notes <scope> [tree] [since <tick>] | notes <scope> [tree] by age | notes <scope> by age since "
        "<tick>\n";
    std::optional<core::Instant> since;
    if (w.size() == 4 && w[2] == "since") {
        const auto tick = w[3] == "0" ? std::optional<std::uint64_t>{0} : number(w[3]);
        if (!tick) {
            return kUsage;
        }
        since = core::Instant{*tick};
    } else if (w.size() == 6 && w[2] == "by" && w[3] == "age" && w[4] == "since") {  // M2.305
        const auto tick = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
        if (!tick) {
            return kUsage;
        }
        const auto scope = scope_ref(w[1]);
        return scope ? notes(*scope, core::Instant{*tick}, true) : scope.error();
    } else if (w.size() == 4 && w[2] == "by" && w[3] == "age") {  // with each note's age (M2.286)
        const auto scope = scope_ref(w[1]);
        return scope ? notes(*scope, std::nullopt, true) : scope.error();
    } else if (w.size() == 7 && w[2] == "tree" && w[3] == "by" && w[4] == "age" && w[5] == "since") {  // M2.312
        const auto tick = w[6] == "0" ? std::optional<std::uint64_t>{0} : number(w[6]);
        if (!tick) {
            return kUsage;
        }
        const auto scope = scope_ref(w[1]);
        return scope ? notes_tree(*scope, core::Instant{*tick}, true) : scope.error();
    } else if (w.size() == 5 && w[2] == "tree" && w[3] == "by" && w[4] == "age") {  // M2.290
        const auto scope = scope_ref(w[1]);
        return scope ? notes_tree(*scope, std::nullopt, true) : scope.error();
    } else if (w.size() == 3 && w[2] == "tree") {  // the scope and its subtree (M2.226)
        const auto scope = scope_ref(w[1]);
        return scope ? notes_tree(*scope) : scope.error();
    } else if (w.size() == 5 && w[2] == "tree" && w[3] == "since") {  // M2.229
        const auto tick = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
        if (!tick) {
            return kUsage;
        }
        const auto scope = scope_ref(w[1]);
        return scope ? notes_tree(*scope, core::Instant{*tick}) : scope.error();
    } else if (w.size() != 2) {
        return kUsage;
    }
    const auto scope = scope_ref(w[1]);
    return scope ? notes(*scope, since) : scope.error();
}

std::string Shell::kinds_count(const std::vector<std::string_view>& w) const {
    // `kinds count [since <tick>]` (M2.333, M2.334) and `kinds count by records` (M2.349), parsed
    // apart from handle(). memory.list notes no recall, so this is not use.
    const auto listed = memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{});
    const bool unused_only = w.size() > 6 && w.back() == "unused";  // M2.453
    const std::size_t m = w.size() - (unused_only ? 1 : 0);
    if ((m == 6 || (m == 8 && w[6] == "since")) && w[2] == "by" && w[4] == "by" &&
        ((w[3] == "records" && w[5] == "use") || (w[3] == "use" && w[5] == "records"))) {
        // `kinds count by use by records` is the same command in the other order (M2.409).
        // A trailing `unused` lists only kinds with a live record never recalled (M2.453).
        // `kinds count by records by use` (M2.401): each kind's recalled-of-live record counts in
        // one line, by name; declared kinds with none included; only records recorded from a tick
        // on (M2.406). recall_stats notes no recall.
        std::optional<std::uint64_t> since{0};
        if (m == 8) {
            since = w[7] == "0" ? std::optional<std::uint64_t>{0} : number(w[7]);
        }
        if (!since) {
            return "usage: kinds count [since <tick> | by records [by use] [since <tick>] | by use [<kind>] [since "
                   "<tick>]]\n";
        }
        std::map<core::ClaimId, std::string> kind_of;
        std::map<std::string, std::pair<std::size_t, std::size_t>, std::less<>> counts;  // recalled, live
        for (const std::string& kind : declared_kinds_) {
            counts.try_emplace(kind);
        }
        for (const services::RecordEntry& r : listed) {
            if (r.recorded_at >= core::Instant{*since}) {
                kind_of.emplace(r.id, r.kind);
                ++counts[r.kind].second;
            } else {
                counts.try_emplace(r.kind);
            }
        }
        for (const services::RecallStat& r :
             memory_.recall_stats(caps_, kMemorySpace).value_or(std::vector<services::RecallStat>{})) {
            if (const auto it = kind_of.find(r.record); r.last_recall && it != kind_of.end()) {
                ++counts[it->second].first;
            }
        }
        std::string out = std::to_string(counts.size()) + " kind" + (counts.size() == 1 ? "" : "s");
        const char* sep = ": ";
        for (const auto& [kind, c] : counts) {
            if (!unused_only || c.first < c.second) {
                out += sep + kind + " " + std::to_string(c.first) + " of " + std::to_string(c.second);
                sep = ", ";
            }
        }
        return out + "\n";
    }
    const bool nonempty_only = w.size() > 4 && w.back() == "nonempty";  // M2.456
    const std::size_t mn = w.size() - (nonempty_only ? 1 : 0);
    if ((mn == 4 || (mn == 6 && w[4] == "since")) && w[2] == "by" && w[3] == "records") {
        // Each kind's live record count in one line, by name: declared kinds with none included;
        // only records recorded from a tick on (M2.363). A trailing `nonempty` lists only kinds
        // holding a live record (M2.456); the kind count stays.
        std::optional<std::uint64_t> since{0};
        if (mn == 6) {
            since = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
        }
        if (!since) {
            return "usage: kinds count [since <tick> | by records [since <tick>] | by use [<kind>] [since <tick>]]\n";
        }
        std::map<std::string, std::size_t, std::less<>> counts;
        for (const std::string& kind : declared_kinds_) {
            counts.try_emplace(kind, 0);
        }
        for (const services::RecordEntry& r : listed) {
            if (r.recorded_at >= core::Instant{*since}) {
                ++counts[r.kind];
            } else {
                counts.try_emplace(r.kind, 0);
            }
        }
        std::string out = std::to_string(counts.size()) + " kind" + (counts.size() == 1 ? "" : "s");
        const char* sep = ": ";
        for (const auto& [kind, n] : counts) {
            if (!nonempty_only || n > 0) {
                out += sep + kind + " " + std::to_string(n);
                sep = ", ";
            }
        }
        return out + "\n";
    }
    const bool name_unused_kind = w.size() > 5 && w.back() == "unused";  // M2.463
    const std::size_t mk = w.size() - (name_unused_kind ? 1 : 0);
    if ((mk == 5 || (mk == 7 && w[5] == "since")) && w[2] == "by" && w[3] == "use" && w[4] != "since") {
        // `kinds count by use <kind>` (M2.388): one kind's recalled and live record counts, in one
        // line; only records recorded from a tick on (M2.389). recall_stats notes no recall, so this
        // is not use. A trailing `unused` names that kind's records never recalled (M2.463).
        std::optional<std::uint64_t> since{0};
        if (mk == 7) {
            since = w[6] == "0" ? std::optional<std::uint64_t>{0} : number(w[6]);
        }
        if (!since) {
            return "usage: kinds count [since <tick> | by records [since <tick>] | by use [<kind>] [since <tick>]]\n";
        }
        std::set<core::ClaimId> of_kind;
        for (const services::RecordEntry& r : listed) {
            if (r.kind == w[4] && r.recorded_at >= core::Instant{*since}) {
                of_kind.insert(r.id);
            }
        }
        std::size_t recalled = 0;
        std::string names;
        for (const services::RecallStat& r :
             memory_.recall_stats(caps_, kMemorySpace).value_or(std::vector<services::RecallStat>{})) {
            if (of_kind.contains(r.record)) {
                if (r.last_recall) {
                    ++recalled;
                } else {
                    names += (names.empty() ? " (" : ", ") + std::string("claim#") + std::to_string(r.record.v);
                }
            }
        }
        return "kind " + std::string(w[4]) +
               (*since > 0 ? " recorded since tick " + std::to_string(*since) : std::string{}) + ": " +
               std::to_string(recalled) + " of " + std::to_string(of_kind.size()) + " live record" +
               (of_kind.size() == 1 ? "" : "s") + " recalled" +
               (name_unused_kind && !names.empty() ? names + ")" : std::string{}) + "\n";
    }
    if ((w.size() == 4 || (w.size() == 6 && w[4] == "since")) && w[2] == "by" && w[3] == "use") {
        // `kinds count by use` (M2.375): each kind's count of live records the user recalled, in one
        // line, by name; kinds with none included; only records recorded from a tick on (M2.380).
        // recall_stats notes no recall, so this is not use.
        std::optional<std::uint64_t> since{0};
        if (w.size() == 6) {
            since = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
        }
        if (!since) {
            return "usage: kinds count [since <tick> | by records [since <tick>] | by use [<kind>] [since <tick>]]\n";
        }
        std::map<core::ClaimId, std::string> kind_of;
        std::map<std::string, std::size_t, std::less<>> counts;
        for (const std::string& kind : declared_kinds_) {
            counts.try_emplace(kind, 0);
        }
        for (const services::RecordEntry& r : listed) {
            if (r.recorded_at >= core::Instant{*since}) {
                kind_of.emplace(r.id, r.kind);
            }
            counts.try_emplace(r.kind, 0);
        }
        for (const services::RecallStat& r :
             memory_.recall_stats(caps_, kMemorySpace).value_or(std::vector<services::RecallStat>{})) {
            if (const auto it = kind_of.find(r.record); r.last_recall && it != kind_of.end()) {
                ++counts[it->second];
            }
        }
        std::string out =
            std::to_string(counts.size()) + " kind" + (counts.size() == 1 ? "" : "s") + " by recalled records";
        const char* sep = ": ";
        for (const auto& [kind, n] : counts) {
            out += sep + kind + " " + std::to_string(n);
            sep = ", ";
        }
        return out + "\n";
    }
    std::optional<std::uint64_t> since{0};
    if (w.size() == 4 && w[2] == "since") {
        since = w[3] == "0" ? std::optional<std::uint64_t>{0} : number(w[3]);
    } else if (w.size() != 2) {
        since = std::nullopt;
    }
    if (!since) {
        return "usage: kinds count [since <tick> | by records [since <tick>] | by use [<kind>] [since <tick>]]\n";
    }
    std::set<std::string> used;
    for (const services::RecordEntry& r : listed) {
        if (r.recorded_at >= core::Instant{*since}) {
            used.insert(r.kind);
        }
    }
    return std::to_string(used.size()) + " kind" + (used.size() == 1 ? "" : "s") + " in use" +
           (*since > 0 ? " since tick " + std::to_string(*since) : std::string{}) + ", " +
           std::to_string(declared_kinds_.size()) + " declared\n";
}

std::string Shell::scopes_empty_count(const std::vector<std::string_view>& w) const {
    // Only how many empty scopes (M2.318), in one subtree (M2.319), created from a tick on
    // (M2.342); `since` and `under` in either order. Listing is not use.
    constexpr const char* kUsage = "usage: scopes empty count [since <tick>] [under <scope>]\n";
    std::optional<core::Instant> since;
    std::optional<core::ObjectId> under;
    for (std::size_t i = 3; i < w.size(); i += 2) {
        if (i + 1 >= w.size()) {
            return kUsage;
        }
        if (w[i] == "since" && !since) {
            const auto tick = w[i + 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[i + 1]);
            if (!tick) {
                return kUsage;
            }
            since = core::Instant{*tick};
        } else if (w[i] == "under" && !under) {
            const auto scope = scope_ref(w[i + 1]);
            if (!scope) {
                return scope.error();
            }
            under = *scope;
        } else {
            return kUsage;
        }
    }
    const std::string listed = scopes_empty(since, under);
    const auto n = listed.starts_with("  ") ? std::ranges::count(listed, '\n') : 0;
    const std::string from = since && *since > 0 ? " created since tick " + std::to_string(*since) : std::string{};
    return std::to_string(n) + " open knowledge scope" + (n == 1 ? "" : "s") + from + " hold" + (n == 1 ? "s" : "") +
           " nothing but " + (n == 1 ? "its" : "their") + " name\n";
}

std::string Shell::scopes_count(const std::vector<std::string_view>& w) const {
    // Only how many open scopes (M2.332), in one subtree (M2.335); listing is not use.
    const bool with_retractions = w.size() > 4 && w.back() == "retracted";  // M2.457
    const std::size_t mr = w.size() - (with_retractions ? 1 : 0);
    if ((mr == 4 || (mr == 6 && (w[4] == "under" || w[4] == "since")) ||
         (mr == 8 && w[4] == "under" && w[6] == "since")) &&
        w[2] == "by" && w[3] == "retractions") {
        // `scopes count by retractions` (M2.376): each open scope's retraction count, with its
        // believed note count beside it, in one line, in listing order; one subtree's scopes only
        // (M2.381), only retractions from a tick on (M2.387), or both (M2.441). A trailing
        // `retracted` lists only scopes with a retraction (M2.457). A read of each scope, as
        // `notes` is; reading retractions is not a use.
        std::optional<std::uint64_t> since{0};
        if ((mr == 6 && w[4] == "since") || mr == 8) {
            since = w[mr - 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[mr - 1]);
        }
        if (!since) {
            return "usage: scopes count [under <scope> | by notes [under <scope>] [since <tick>] | by retractions "
                   "[under <scope>] [since <tick>]]\n";
        }
        std::vector<core::ObjectId> scopes;
        if (mr > 4 && w[4] == "under") {
            const auto under = scope_ref(w[5]);
            if (!under) {
                return under.error();
            }
            scopes = subtree(*under);
        } else {
            std::ranges::copy(knowledge_.list_scopes(caps_) | std::views::transform(&services::ScopeEntry::scope),
                              std::back_inserter(scopes));
        }
        std::string out = std::to_string(scopes.size()) + " open knowledge scope" + (scopes.size() == 1 ? "" : "s");
        const char* sep = ": ";
        for (const core::ObjectId scope : scopes) {
            const std::size_t retracted = knowledge_.retractions(caps_, scope, core::Instant{*since})
                                              .transform(&std::vector<services::RetractedClaim>::size)
                                              .value_or(0);
            const std::size_t notes =
                knowledge_.query(caps_, scope, services::Pattern{.predicate = "note"}, services::AsOf{now_, now_})
                    .transform(&std::vector<core::Claim>::size)
                    .value_or(0);
            if (with_retractions && retracted == 0) {
                continue;
            }
            out += sep + scope_label(scope) + " " + std::to_string(retracted) + " retracted (" + std::to_string(notes) +
                   " note" + (notes == 1 ? "" : "s") + ")";
            sep = ", ";
        }
        return out + "\n";
    }
    const bool name_unread = w.size() > 4 && w.back() == "unread";  // M2.454
    const std::size_t mu = w.size() - (name_unread ? 1 : 0);
    if ((mu == 4 || (mu == 6 && (w[4] == "under" || w[4] == "since")) ||
         (mu == 8 && w[4] == "under" && w[6] == "since")) &&
        w[2] == "by" && w[3] == "use") {
        // `scopes count by use` (M2.422): how many open scopes were read and how many never, in one
        // line; one subtree's scopes only (M2.424), counting a scope as read only if it was read
        // from a tick on (M2.425), or both (M2.440). A trailing `unread` names the scopes not read
        // (M2.454). Asking for a scope's activity is not a read of it.
        std::optional<std::uint64_t> since{0};
        if ((mu == 6 && w[4] == "since") || mu == 8) {
            since = w[mu - 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[mu - 1]);
        }
        if (!since) {
            return "usage: scopes count by use [under <scope>] [since <tick>]\n";
        }
        std::vector<core::ObjectId> scopes;
        if (mu > 4 && w[4] == "under") {
            const auto under = scope_ref(w[5]);
            if (!under) {
                return under.error();
            }
            scopes = subtree(*under);
        } else {
            std::ranges::copy(knowledge_.list_scopes(caps_) | std::views::transform(&services::ScopeEntry::scope),
                              std::back_inserter(scopes));
        }
        std::size_t read = 0;
        std::size_t unread = 0;
        std::string names;
        for (const core::ObjectId scope : scopes) {
            const auto activity = knowledge_.scope_activity(caps_, scope);
            const std::optional<core::Instant> at = activity ? activity->last_read : std::nullopt;
            if (at && *at >= core::Instant{*since}) {
                ++read;
            } else {
                ++unread;
                names += (names.empty() ? " (" : ", ") + scope_label(scope);
            }
        }
        const std::size_t n = read + unread;
        return std::to_string(n) + " open knowledge scope" + (n == 1 ? "" : "s") + ": " + std::to_string(read) +
               " read" + (*since > 0 ? " since tick " + std::to_string(*since) : std::string{}) + ", " +
               std::to_string(unread) + (*since > 0 ? " not" : " never") +
               (name_unread && !names.empty() ? names + ")" : std::string{}) + "\n";
    }
    const bool never_read_only = w.size() > 6 && w.back() == "unread";  // M2.459
    const std::size_t mw = w.size() - (never_read_only ? 1 : 0);
    if ((mw == 6 || (mw == 8 && (w[6] == "under" || w[6] == "since")) ||
         (mw == 10 && w[6] == "under" && w[8] == "since")) &&
        w[2] == "by" && w[4] == "by" && ((w[3] == "notes" && w[5] == "use") || (w[3] == "use" && w[5] == "notes"))) {
        // `scopes count by use by notes` is the same command in the other order (M2.433).
        // `scopes count by notes by use` (M2.402): each open scope's believed note count beside
        // when it was last read, in one line, in listing order. The last read is taken before the
        // count, which is itself a read of each scope, as `notes` is.
        // One subtree's scopes only (M2.405), only notes written from a tick on (M2.411), or both
        // (M2.439). A trailing `unread` lists only the scopes never read before this count (M2.459).
        std::optional<std::uint64_t> since{0};
        if ((mw == 8 && w[6] == "since") || mw == 10) {
            since = w[mw - 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[mw - 1]);
        }
        if (!since) {
            return "usage: scopes count by notes by use [under <scope>] [since <tick>]\n";
        }
        std::vector<core::ObjectId> scopes;
        if (mw > 6 && w[6] == "under") {
            const auto under = scope_ref(w[7]);
            if (!under) {
                return under.error();
            }
            scopes = subtree(*under);
        } else {
            std::ranges::copy(knowledge_.list_scopes(caps_) | std::views::transform(&services::ScopeEntry::scope),
                              std::back_inserter(scopes));
        }
        std::string out;
        std::size_t n = 0;
        const char* sep = ": ";
        for (const core::ObjectId scope : scopes) {
            const auto activity = knowledge_.scope_activity(caps_, scope);
            std::string when = " (never read)";
            if (activity) {
                if (const std::optional<core::Instant>& at = activity->last_read) {
                    when = " (last read at tick " + std::to_string(*at) + ")";
                }
            }
            const auto claims =
                knowledge_.query(caps_, scope, services::Pattern{.predicate = "note"}, services::AsOf{now_, now_});
            const auto notes =
                claims ? static_cast<std::size_t>(std::ranges::count_if(
                             *claims, [&](const core::Claim& c) { return c.recorded_at >= core::Instant{*since}; }))
                       : std::size_t{0};
            ++n;
            if (never_read_only && activity && activity->last_read) {
                continue;
            }
            out += sep + scope_label(scope) + " " + std::to_string(notes) + when;
            sep = ", ";
        }
        return std::to_string(n) + " open knowledge scope" + (n == 1 ? "" : "s") + out + "\n";
    }
    const bool nonempty_only = w.size() > 4 && w.back() == "nonempty";  // M2.449
    const std::size_t m = w.size() - (nonempty_only ? 1 : 0);
    if ((m == 4 || (m == 6 && (w[4] == "under" || w[4] == "since")) ||
         (m == 8 && w[4] == "under" && w[6] == "since")) &&
        w[2] == "by" && w[3] == "notes") {
        // `scopes count by notes` (M2.350): each open scope's believed note count in one line, in
        // listing order; one subtree's scopes only (M2.358), only notes written from a tick on
        // (M2.364), or both (M2.442). A trailing `nonempty` lists only scopes holding a note
        // (M2.449). A read of each scope, as `notes` is.
        std::optional<std::uint64_t> since{0};
        if ((m == 6 && w[4] == "since") || m == 8) {
            since = w[m - 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[m - 1]);
        }
        if (!since) {
            return "usage: scopes count [under <scope> | by notes [under <scope>] [since <tick>] | by retractions "
                   "[under <scope>] [since <tick>]]\n";
        }
        std::vector<core::ObjectId> scopes;
        if (m > 4 && w[4] == "under") {
            const auto under = scope_ref(w[5]);
            if (!under) {
                return under.error();
            }
            scopes = subtree(*under);
        } else {
            std::ranges::copy(knowledge_.list_scopes(caps_) | std::views::transform(&services::ScopeEntry::scope),
                              std::back_inserter(scopes));
        }
        std::string out = std::to_string(scopes.size()) + " open knowledge scope" + (scopes.size() == 1 ? "" : "s");
        const char* sep = ": ";
        for (const core::ObjectId scope : scopes) {
            const auto claims =
                knowledge_.query(caps_, scope, services::Pattern{.predicate = "note"}, services::AsOf{now_, now_});
            const auto n =
                claims ? static_cast<std::size_t>(std::ranges::count_if(
                             *claims, [&](const core::Claim& c) { return c.recorded_at >= core::Instant{*since}; }))
                       : std::size_t{0};
            if (!nonempty_only || n > 0) {
                out += sep + scope_label(scope) + " " + std::to_string(n);
                sep = ", ";
            }
        }
        return out + "\n";
    }
    if (w.size() != 2 && (w.size() != 4 || w[2] != "under")) {
        return "usage: scopes count [under <scope> | by notes [under <scope>] [since <tick>] | by retractions [under "
               "<scope>] [since <tick>]]\n";
    }
    if (w.size() == 4) {
        const auto under = scope_ref(w[3]);
        if (!under) {
            return under.error();
        }
        const std::size_t n = subtree(*under).size();
        return std::to_string(n) + " open knowledge scope" + (n == 1 ? "" : "s") + " at or under " +
               scope_label(*under) + "\n";
    }
    const std::size_t n = knowledge_.list_scopes(caps_).size();
    return std::to_string(n) + " open knowledge scope" + (n == 1 ? "" : "s") + " you can read\n";
}

std::string Shell::retractions_command(const std::vector<std::string_view>& w) const {
    // Parsed apart from handle(), which is at its size limit.
    if ((w.size() == 6 || (w.size() == 8 && (w[6] == "since" || w[6] == "under")) ||
         (w.size() == 10 && w[6] == "under" && w[8] == "since")) &&
        w[1] == "count" && w[2] == "by" && w[4] == "by" &&
        ((w[3] == "scope" && w[5] == "reason") || (w[3] == "reason" && w[5] == "scope"))) {
        // `retractions count by reason by scope` is the same command in the other order (M2.431).
        // `retractions count by scope by reason` (M2.427): each readable open scope's retractions
        // per reason, in one line, in listing order; from a tick on (M2.430), in one subtree only,
        // or both (M2.436). Reading retractions is not a use of a scope.
        std::optional<std::uint64_t> since{0};
        if ((w.size() == 8 && w[6] == "since") || w.size() == 10) {
            since = w.back() == "0" ? std::optional<std::uint64_t>{0} : number(w.back());
        }
        if (!since) {
            return "usage: retractions count by scope by reason [since <tick> | under <scope> [since <tick>]]\n";
        }
        std::vector<core::ObjectId> scopes;
        if (w.size() > 6 && w[6] == "under") {
            const auto under = scope_ref(w[7]);
            if (!under) {
                return under.error();
            }
            scopes = subtree(*under);
        } else {
            std::ranges::copy(knowledge_.list_scopes(caps_) | std::views::transform(&services::ScopeEntry::scope),
                              std::back_inserter(scopes));
        }
        std::size_t total = 0;
        std::string each;
        const char* sep = ": ";
        for (const core::ObjectId scope : scopes) {
            std::array<std::size_t, 3> by{};  // by you, by forgetting, by closing
            for (const services::RetractedClaim& r : knowledge_.retractions(caps_, scope, core::Instant{*since})
                                                         .value_or(std::vector<services::RetractedClaim>{})) {
                switch (r.note.reason.kind()) {
                    case services::RetractionReason::Kind::User: ++by[0]; break;
                    case services::RetractionReason::Kind::SourceForgotten: ++by[1]; break;
                    case services::RetractionReason::Kind::ScopeClosed: ++by[2]; break;
                }
            }
            each += sep + scope_label(scope) + " " + std::to_string(by[0]) + " by you, " + std::to_string(by[1]) +
                    " by forgetting, " + std::to_string(by[2]) + " by closing";
            sep = "; ";
            total += by[0] + by[1] + by[2];
        }
        return std::to_string(total) + " claim" + (total == 1 ? " is" : "s are") +
               " retracted in the knowledge scopes you can read" +
               (*since > 0 ? " since tick " + std::to_string(*since) : std::string{}) + each + "\n";
    }
    const bool retracted_only = w.size() > 4 && w.back() == "retracted";  // M2.448
    const std::size_t m = w.size() - (retracted_only ? 1 : 0);
    if ((m == 4 || (m == 6 && (w[4] == "since" || w[4] == "under")) ||
         (m == 8 && w[4] == "under" && w[6] == "since")) &&
        w[1] == "count" && w[2] == "by" && w[3] == "scope") {
        // `retractions count by scope` (M2.367): each readable open scope's retraction count in one
        // line, in listing order; from a tick on (M2.370), one subtree's scopes only (M2.390), or
        // both (M2.434). A trailing `retracted` lists only scopes with a retraction (M2.448).
        // Reading retractions is not a use of a scope.
        std::optional<std::uint64_t> since{0};
        if ((m == 6 && w[4] == "since") || m == 8) {
            since = w[m - 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[m - 1]);
        }
        if (!since) {
            return "usage: retractions count by scope [since <tick> | under <scope> [since <tick>]] [retracted]\n";
        }
        std::vector<core::ObjectId> scopes;
        if (m > 4 && w[4] == "under") {
            const auto under = scope_ref(w[5]);
            if (!under) {
                return under.error();
            }
            scopes = subtree(*under);
        } else {
            std::ranges::copy(knowledge_.list_scopes(caps_) | std::views::transform(&services::ScopeEntry::scope),
                              std::back_inserter(scopes));
        }
        std::size_t total = 0;
        std::string each;
        const char* sep = ": ";
        for (const core::ObjectId scope : scopes) {
            const std::size_t n = knowledge_.retractions(caps_, scope, core::Instant{*since})
                                      .transform(&std::vector<services::RetractedClaim>::size)
                                      .value_or(0);
            if (!retracted_only || n > 0) {
                each += sep + scope_label(scope) + " " + std::to_string(n);
                sep = ", ";
            }
            total += n;
        }
        return std::to_string(total) + " claim" + (total == 1 ? " is" : "s are") +
               " retracted in the knowledge scopes you can read" +
               (*since > 0 ? " since tick " + std::to_string(*since) : std::string{}) + each + "\n";
    }
    if ((w.size() == 4 || (w.size() == 6 && (w[4] == "since" || w[4] == "under")) ||
         (w.size() == 8 && w[4] == "under" && w[6] == "since")) &&
        w[1] == "count" && w[2] == "by" && w[3] == "reason") {
        // `retractions count by reason` (M2.352): `retractions by reason` in one line, with the
        // total; from a tick on (M2.357), in one subtree only (M2.398), or both (M2.400).
        std::optional<std::uint64_t> since{0};
        if ((w.size() == 6 && w[4] == "since") || w.size() == 8) {
            since = w.back() == "0" ? std::optional<std::uint64_t>{0} : number(w.back());
        }
        if (!since) {
            return "usage: retractions count by reason [since <tick> | under <scope> [since <tick>]]\n";
        }
        std::optional<core::ObjectId> under;
        if (w.size() > 4 && w[4] == "under") {
            const auto scope = scope_ref(w[5]);
            if (!scope) {
                return scope.error();
            }
            under = *scope;
        }
        const std::string where =
            under ? " at or under " + scope_label(*under) : std::string(" in the knowledge scopes you can read");
        const std::string from = *since > 0 ? " since tick " + std::to_string(*since) : std::string{};
        const std::string listed = retractions_by_reason(core::Instant{*since}, under, under.has_value());
        if (!listed.starts_with("  ")) {
            return "0 claims are retracted" + where + from + "\n";
        }
        std::size_t total = 0;
        std::string each;
        for (std::size_t at = 0; at < listed.size();) {
            const std::size_t end = listed.find('\n', at);
            const std::string_view entry = std::string_view{listed}.substr(at + 2, end - at - 2);  // "K retracted why"
            const std::size_t space = entry.find(' ');
            total += number(entry.substr(0, space)).value_or(0);
            each += std::string(each.empty() ? ": " : ", ") + std::string(entry.substr(0, space)) +
                    std::string(entry.substr(entry.find(' ', space + 1)));
            at = end + 1;
        }
        return std::to_string(total) + " claim" + (total == 1 ? " is" : "s are") + " retracted" + where + from + each +
               "\n";
    }
    if (w.size() == 5 && w[1] == "by" && w[2] == "scope" && w[3] == "under") {  // one subtree (M2.315)
        const auto under = scope_ref(w[4]);
        return under ? retractions_by_scope(0, *under) : under.error();
    }
    if (w.size() >= 3 && w[1] == "by" && w[2] == "scope") {  // M2.289; `since <tick>` M2.292
        std::optional<std::uint64_t> since{0};
        if (w.size() != 3) {
            since = std::nullopt;
            if (w.size() == 5 && w[3] == "since") {
                since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
            }
        }
        return since ? retractions_by_scope(core::Instant{*since})
                     : "usage: retractions by scope [since <tick> | under <scope>]\n";
    }
    if (w.size() >= 3 && w.size() <= 6 && w[1] == "count") {
        // Only how many (M2.321), in the scope and every scope under it (M2.336), retracted from
        // a tick on (M2.341), or both (M2.348).
        const bool tree = w.size() >= 4 && w[3] == "tree";
        const std::size_t at = tree ? 4 : 3;  // where `since <tick>` would start
        std::optional<std::uint64_t> since{0};
        if (w.size() == at + 2 && w[at] == "since") {
            since = w[at + 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[at + 1]);
        } else if (w.size() != at) {
            since = std::nullopt;
        }
        if (!since) {
            return "usage: retractions count <scope> [tree] [since <tick>]\n";
        }
        const auto scope = scope_ref(w[2]);
        if (!scope) {
            return scope.error();
        }
        std::size_t n = 0;
        for (const core::ObjectId s : tree ? subtree(*scope) : std::vector<core::ObjectId>{*scope}) {
            n += knowledge_.retractions(caps_, s, core::Instant{*since})
                     .transform(&std::vector<services::RetractedClaim>::size)
                     .value_or(0);
        }
        return std::to_string(n) + " claim" + (n == 1 ? " is" : "s are") + " retracted in " + scope_label(*scope) +
               (tree ? " or under it" : "") + (*since > 0 ? " since tick " + std::to_string(*since) : std::string{}) +
               "\n";
    }
    if (w.size() >= 3 && w[1] == "by" && w[2] == "reason") {  // M2.287
        if (w.size() == 3) {
            return retractions_by_reason();
        }
        if ((w.size() == 5 || (w.size() == 7 && w[5] == "since")) && w[4] == "tree") {
            // A scope and every scope under it (M2.313), from a tick on (M2.314).
            std::optional<std::uint64_t> since{0};
            if (w.size() == 7) {
                since = w[6] == "0" ? std::optional<std::uint64_t>{0} : number(w[6]);
            }
            if (!since) {
                return "usage: retractions by reason [<scope> [tree]] [since <tick>]\n";
            }
            const auto scope = scope_ref(w[3]);
            return scope ? retractions_by_reason(core::Instant{*since}, *scope, true) : scope.error();
        }
        if (w.size() == 4 || (w.size() == 6 && w[3] != "since" && w[4] == "since")) {
            // One scope (M2.307), from a tick on (M2.310).
            std::optional<std::uint64_t> since{0};
            if (w.size() == 6) {
                since = w[5] == "0" ? std::optional<std::uint64_t>{0} : number(w[5]);
            }
            if (!since) {
                return "usage: retractions by reason [<scope> [tree]] [since <tick>]\n";
            }
            const auto scope = scope_ref(w[3]);
            return scope ? retractions_by_reason(core::Instant{*since}, *scope) : scope.error();
        }
        // `since <tick>` (M2.288)
        std::optional<std::uint64_t> since;
        if (w.size() == 5 && w[3] == "since") {
            since = w[4] == "0" ? std::optional<std::uint64_t>{0} : number(w[4]);
        }
        return since ? retractions_by_reason(core::Instant{*since})
                     : "usage: retractions by reason [<scope> [tree]] [since <tick>]\n";
    }
    // retractions <scope> [tree] [all] [since <tick>]: `tree` takes in the scopes under it too
    // (M2.163); `since` keeps only retractions made at or after that tick (M2.205).
    constexpr const char* kUsage = "usage: retractions <scope> [tree] [all] [since <tick>]\n";
    std::size_t end = w.size();
    core::Instant since = 0;
    if (end >= 4 && w[end - 2] == "since") {
        const auto tick = w[end - 1] == "0" ? std::optional<std::uint64_t>{0} : number(w[end - 1]);
        if (!tick) {
            return kUsage;
        }
        since = core::Instant{*tick};
        end -= 2;
    }
    bool all = false;
    bool tree = false;
    for (std::size_t i = 2; i < end; ++i) {
        bool& flag = w[i] == "all" ? all : tree;
        if ((w[i] != "all" && w[i] != "tree") || flag) {
            return kUsage;
        }
        flag = true;
    }
    if (end < 2) {
        return kUsage;
    }
    const auto scope = scope_ref(w[1]);
    return scope ? retractions(*scope, all, tree, since) : scope.error();
}

std::string Shell::retractions_by_scope(core::Instant since, std::optional<core::ObjectId> under) const {
    // `retractions by scope` (M2.289): how many retractions each open scope the user can read
    // holds, most first (ties by id). Reading retractions is not a use of a scope.
    // `under <scope>` (M2.315) counts only that scope and the open scopes below it.
    std::set<core::ObjectId> keep;
    if (under) {
        std::ranges::copy(subtree(*under), std::inserter(keep, keep.end()));
    }
    std::vector<std::pair<std::size_t, core::ObjectId>> counts;
    for (const services::ScopeEntry& e : knowledge_.list_scopes(caps_)) {
        if (under && !keep.contains(e.scope)) {
            continue;
        }
        const std::size_t n = knowledge_.retractions(caps_, e.scope, since)
                                  .transform(&std::vector<services::RetractedClaim>::size)
                                  .value_or(0);
        if (n > 0) {
            counts.emplace_back(n, e.scope);
        }
    }
    std::ranges::sort(counts, [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    std::string out;
    for (const auto& [n, scope] : counts) {
        out += "  " + scope_label(scope) + ": " + std::to_string(n) + " retracted\n";
    }
    if (out.empty() && under) {
        return "nothing was retracted in " + scope_label(*under) + " or under it\n";
    }
    if (out.empty()) {
        return "nothing was retracted in the knowledge scopes you can read" +
               (since > 0 ? " since tick " + std::to_string(since) : std::string{}) + "\n";
    }
    return out;
}

std::string Shell::retractions_by_reason(core::Instant since, std::optional<core::ObjectId> scope, bool tree) const {
    // `retractions by reason` (M2.287): how many retractions every open scope the user can read
    // holds, per reason. Reading retractions is not a use of a scope, so the reviews are not moved.
    std::size_t by_user = 0;
    std::size_t by_forgetting = 0;
    std::size_t by_closing = 0;
    // `<scope>` (M2.307) counts that one scope only.
    // `tree` (M2.313) takes in every open scope under it too.
    std::vector<core::ObjectId> scopes;
    if (scope && tree) {
        scopes = subtree(*scope);
    } else if (scope) {
        scopes.push_back(*scope);
    } else {
        std::ranges::copy(knowledge_.list_scopes(caps_) | std::views::transform(&services::ScopeEntry::scope),
                          std::back_inserter(scopes));
    }
    for (const core::ObjectId s : scopes) {
        for (const services::RetractedClaim& r :
             knowledge_.retractions(caps_, s, since).value_or(std::vector<services::RetractedClaim>{})) {
            switch (r.note.reason.kind()) {
                case services::RetractionReason::Kind::User: ++by_user; break;
                case services::RetractionReason::Kind::SourceForgotten: ++by_forgetting; break;
                case services::RetractionReason::Kind::ScopeClosed: ++by_closing; break;
            }
        }
    }
    if (by_user + by_forgetting + by_closing == 0 && scope) {
        return "nothing was retracted in " + scope_label(*scope) + (tree ? " or under it" : "") +
               (since > 0 ? " since tick " + std::to_string(since) : std::string{}) + "\n";
    }
    if (by_user + by_forgetting + by_closing == 0) {
        return "nothing was retracted in the knowledge scopes you can read" +
               (since > 0 ? " since tick " + std::to_string(since) : std::string{}) + "\n";
    }
    std::string out;
    const auto line = [&out](std::size_t n, const char* why) {
        if (n > 0) {
            out += "  " + std::to_string(n) + " retracted" + why + "\n";
        }
    };
    line(by_user, " by you");
    line(by_forgetting, " when their source was forgotten");
    line(by_closing, " when their scope was closed");
    return out;
}

std::vector<core::ObjectId> Shell::subtree(core::ObjectId root) const {
    // The open scopes at or below `root`, root first, then the rest in listing order (M2.225).
    const std::vector<services::ScopeEntry> listed = knowledge_.list_scopes(caps_);
    std::set<core::ObjectId> keep{root};
    for (bool grew = true; grew;) {
        grew = false;
        for (const services::ScopeEntry& e : listed) {
            if (keep.contains(e.parent) && keep.insert(e.scope).second) {
                grew = true;
            }
        }
    }
    std::vector<core::ObjectId> out{root};
    for (const services::ScopeEntry& e : listed) {
        if (e.scope != root && keep.contains(e.scope)) {
            out.push_back(e.scope);
        }
    }
    return out;
}

std::string Shell::notes_tree(core::ObjectId root, std::optional<core::Instant> since, bool with_age) const {
    // `notes <scope> tree` (M2.226): each scope of the subtree under its own heading, in
    // pre-order (children by id, right under their parent) and indented by depth, as `scopes`
    // shows the tree (M2.242).
    const std::vector<core::ObjectId> open = subtree(root);
    std::map<core::ObjectId, std::vector<core::ObjectId>> children;
    for (const services::ScopeEntry& e : knowledge_.list_scopes(caps_)) {
        if (e.scope != root && std::ranges::find(open, e.scope) != open.end()) {
            children[e.parent].push_back(e.scope);
        }
    }
    std::string out;
    std::vector<std::pair<core::ObjectId, std::size_t>> todo{{root, 0}};
    while (!todo.empty()) {
        const auto [scope, depth] = todo.back();
        todo.pop_back();
        const std::string indent(2 * depth, ' ');
        out += indent + scope_label(scope) + ":\n";
        const std::string listed = notes(scope, since, with_age);  // ages: M2.290
        for (std::size_t at = 0; at < listed.size();) {
            const std::size_t end = std::min(listed.find('\n', at), listed.size());
            out += indent + listed.substr(at, end - at) + "\n";
            at = end + 1;
        }
        if (const auto it = children.find(scope); it != children.end()) {
            for (const core::ObjectId child : std::views::reverse(it->second)) {
                todo.emplace_back(child, depth + 1);
            }
        }
    }
    return out;
}

std::optional<std::vector<core::ClaimId>> Shell::cascade_of(core::ClaimId record) const {
    const auto stats = memory_.recall_stats(caps_, kMemorySpace);
    if (!stats) {
        return std::nullopt;
    }
    std::map<core::ClaimId, const std::vector<core::ClaimId>*> cited_by;
    for (const services::RecallStat& s : *stats) {
        cited_by.emplace(s.record, &s.cited_by);
    }
    if (!cited_by.contains(record)) {
        return std::nullopt;
    }
    std::set<core::ClaimId> along;
    std::vector<core::ClaimId> todo{record};
    while (!todo.empty()) {
        const core::ClaimId at = todo.back();
        todo.pop_back();
        if (const auto it = cited_by.find(at); it != cited_by.end()) {
            for (const core::ClaimId c : *it->second) {
                if (along.insert(c).second) {
                    todo.push_back(c);
                }
            }
        }
    }
    return std::vector<core::ClaimId>(along.begin(), along.end());
}

std::string Shell::forget(core::ClaimId record) {
    if (auto busy = refuse_if_waiting()) {
        return *busy;
    }
    auto along = cascade_of(record);
    if (!along) {
        return "no memory claim#" + std::to_string(record.v) + " in your space\n";
    }
    // Copies promoted into Knowledge are retracted first, in the same approval, so the content is
    // not left believed there (M2.138); each retraction can be restored, the forget cannot.
    auto copies = promoted_copies(record, *along);
    std::string out = "plan:";
    for (const core::ClaimId c : copies) {
        out += "\n  retract knowledge claim#" + std::to_string(c.v) + " (promoted from your memory)";
    }
    out += "\n  forget memory claim#" + std::to_string(record.v);
    if (!along->empty()) {
        out += ", and the records citing it:";
        for (const core::ClaimId c : *along) {
            out += " claim#" + std::to_string(c.v);
        }
    }
    waiting_ = PendingForget{record, std::move(*along), core::StepId{kForgetSteps + ++next_forget_}, std::move(copies)};
    return out + "\nThe forget cannot be undone. Type approve to go ahead, or cancel.\n";
}

std::optional<std::string> Shell::forget_changed(const PendingForget& f) const {
    // The user approved the cascade and copies they were shown; check they still stand.
    if (cascade_of(f.record) != std::optional{f.along}) {
        return "what forgetting claim#" + std::to_string(f.record.v) + " takes changed; nothing ran\n";
    }
    if (promoted_copies(f.record, f.along) != f.copies) {
        return "the knowledge copies of claim#" + std::to_string(f.record.v) + " changed; nothing ran\n";
    }
    return std::nullopt;
}

std::optional<std::string> Shell::run_forget(const PendingForget& f, std::string& out) {
    // Retracts the believed copies, then forgets the record; nullopt once forgotten, else why not.
    for (const core::ClaimId copy : f.copies) {
        const auto found = knowledge_claim(copy);
        if (!found) {
            return " claim#" + std::to_string(copy.v) + " is gone; nothing more was forgotten\n";
        }
        if (auto refused = retract_typed(copy, found->scope)) {
            // Retractions already done stay done: each one can be restored (M2.130).
            return " " + *refused + "nothing more was forgotten\n";
        }
        out += " retracted claim#" + std::to_string(copy.v) + ",";
    }
    if (auto copied = promoted_block(f.record, f.along)) {
        return " " + *copied;
    }
    // The Effect memory.forget checks; its Irreversible floor makes the Governor want the
    // user's approval, which typing approve gives for this Step only.
    auto auth = typed_step(f.step, "forget a memory record",
                           core::Effect{core::Operation::Delete, kMemorySpace,
                                        core::ContentRef::of(services::MemoryService::payload_for(f.record)),
                                        core::Reversibility::Irreversible, core::kTrusted, "memory.forget"});
    if (!auth || !memory_.forget(*auth, f.record)) {
        return " the governor refused to forget claim#" + std::to_string(f.record.v) + "\n";
    }
    out += " forgot memory claim#" + std::to_string(f.record.v);
    return std::nullopt;
}

std::string Shell::approve_forget(const PendingForget& f) {
    if (auto changed = forget_changed(f)) {
        return *changed;
    }
    explain_as("forget: memory claim#" + std::to_string(f.record.v));
    std::string out = "approved;";
    if (auto refused = run_forget(f, out)) {
        return out + *refused;
    }
    return out + "\n";
}

std::vector<Shell::PendingForget> Shell::forget_all_items(const std::string& kind, std::optional<core::Instant> since) {
    // One forget per record of the kind (or, with `since`, per record recorded from that tick on,
    // M2.212), leaving out records another one's cascade takes (M2.164).
    std::vector<core::ClaimId> records;
    for (const services::RecordEntry& r :
         memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{})) {
        if (since ? r.recorded_at >= *since : r.kind == kind) {
            records.push_back(r.id);
        }
    }
    std::set<core::ClaimId> taken;
    std::vector<std::vector<core::ClaimId>> alongs;
    for (const core::ClaimId r : records) {
        alongs.push_back(cascade_of(r).value_or(std::vector<core::ClaimId>{}));
        taken.insert(alongs.back().begin(), alongs.back().end());
    }
    std::vector<PendingForget> items;
    for (std::size_t i = 0; i < records.size(); ++i) {
        if (!taken.contains(records[i])) {
            auto copies = promoted_copies(records[i], alongs[i]);
            items.push_back(PendingForget{records[i], std::move(alongs[i]), core::StepId{}, std::move(copies)});
        }
    }
    return items;
}

std::string Shell::forget_all(const std::string& kind, std::optional<core::Instant> since) {
    if (auto busy = refuse_if_waiting()) {
        return *busy;
    }
    auto items = forget_all_items(kind, since);
    const std::string which = since ? "recorded since tick " + std::to_string(*since) : "of kind \"" + kind + "\"";
    if (items.empty()) {
        return "no memory records " + which + "\n";
    }
    const auto last = last_recalls();  // shown per record, so the user sees what is still in use (M2.175)
    std::string out = "plan: forget every memory record " + which;
    for (PendingForget& f : items) {
        f.step = core::StepId{kForgetSteps + ++next_forget_};
        for (const core::ClaimId c : f.copies) {
            out += "\n  retract knowledge claim#" + std::to_string(c.v) + " (promoted from your memory)";
        }
        out += "\n  forget memory claim#" + std::to_string(f.record.v);
        if (const auto it = last.find(f.record); it != last.end()) {
            const std::optional<core::Instant>& at = it->second;
            out += at ? " (last recalled at tick " + std::to_string(*at) + ")" : std::string(" (never recalled)");
        }
        if (!f.along.empty()) {
            out += ", and the records citing it:";
            for (const core::ClaimId c : f.along) {
                out += " claim#" + std::to_string(c.v);
            }
        }
    }
    waiting_ = PendingForgetAll{kind, std::move(items), since};
    return out + "\nThe forgets cannot be undone. Type approve to go ahead, or cancel.\n";
}

std::string Shell::approve_forget_all(const PendingForgetAll& a) {
    const auto now = forget_all_items(a.kind, a.since);
    const auto same = [](const PendingForget& x, const PendingForget& y) {
        return x.record == y.record && x.along == y.along && x.copies == y.copies;
    };
    if (!std::ranges::equal(now, a.items, same)) {
        return (a.since ? "the records recorded since tick " + std::to_string(*a.since)
                        : "the records of kind \"" + a.kind + "\"") +
               " changed since you saw them; nothing ran\n";
    }
    explain_as(a.since ? "forget since: memory recorded since tick " + std::to_string(*a.since)
                       : "forget all: memory kind \"" + a.kind + "\"");
    std::string out = "approved;";
    for (const PendingForget& f : a.items) {
        if (auto refused = run_forget(f, out)) {
            return out + *refused;
        }
        out += ",";
    }
    out.pop_back();
    return out + "\n";
}

std::vector<core::ClaimId> Shell::promoted_copies(core::ClaimId record, std::span<const core::ClaimId> along) const {
    std::vector<core::ClaimId> sources{record};
    sources.insert(sources.end(), along.begin(), along.end());
    std::vector<core::ClaimId> copies;
    for (const core::ClaimId source : sources) {
        for (const auto& c : knowledge_.promoted_from(caps_, source)) {
            copies.push_back(c.claim.id);
        }
    }
    std::ranges::sort(copies);
    const auto [first, last] = std::ranges::unique(copies);
    copies.erase(first, last);
    return copies;
}

std::string Shell::run_close(core::ObjectId scope, core::GoalId goal, core::StepId first, core::ClaimId retractions) {
    const std::string name = "knowledge scope#" + std::to_string(scope.v);
    sim::CloseTreeRunner runner{governor_, contracts_, knowledge_, table_, {caps_, retractions}};
    if (!runner.start(scope, goal, first)) {
        return "the governor refused to close " + name + "\n";
    }
    // One approved Step at a time; each is the user's own approval for that Step only.
    while (const auto step = runner.next_step()) {
        if (!runner.approve(core::UserApproval{*step, kUser}, now_)) {
            return "closing " + name + " was refused part way\n";
        }
    }
    return "approved; closed " + name + "\n";
}

std::string Shell::close(core::ObjectId scope) {
    if (auto busy = refuse_if_waiting()) {
        return *busy;
    }
    const core::GoalId goal{next_goal_++};
    const core::StepId first{kCloseSteps + (++next_close_ << 8)};
    const auto plan = knowledge_.close_tree_plan(caps_, scope, goal, first);
    if (!plan) {
        return "closing knowledge scope#" + std::to_string(scope.v) + " was refused\n";
    }
    std::size_t claims = 0;
    std::string out = "plan for goal #" + std::to_string(goal.v) + ": close knowledge scope#" + std::to_string(scope.v);
    for (const auto& closing : plan->closings) {
        claims += closing.targets.size();
        if (closing.scope != scope) {
            out += ", scope#" + std::to_string(closing.scope.v);
        }
    }
    waiting_ = PendingClose{scope, goal, first, core::plan_digest(plan->plan)};
    return out + ", retracting " + std::to_string(claims) +
           " claim(s)\nThis cannot be undone. Type approve to go ahead, or cancel.\n";
}

std::string Shell::recall(core::ClaimId record) const {
    // memory.recall of one record (M2.149): unlike records and why, this is a use, so a record
    // the user still wants leaves the Retention review at its next sweep.
    const std::array<core::ClaimId, 1> only{record};
    const auto recalled = memory_.recall(caps_, kMemorySpace, services::Pattern{}, now_, only);
    if (!recalled || recalled->empty()) {
        return "no memory claim#" + std::to_string(record.v) + " you can recall\n";
    }
    const core::Claim& c = recalled->front();
    return "  claim#" + std::to_string(c.id.v) + " " + c.predicate + ": " + c.object + " (recalled at tick " +
           std::to_string(now_) + ")\n";
}

std::string Shell::remember_text(const std::string& text, const std::string& kind, std::optional<core::Instant> until) {
    if (until && *until <= now_) {
        return "tick " + std::to_string(*until) + " has passed; the clock is at tick " + std::to_string(now_) + "\n";
    }
    // memory.record of a user-asserted note (M2.152), so the user can keep something without
    // stating an intent; the typed Step is their own approval for this record only.
    // An exact duplicate of a note the user already keeps adds nothing (M2.154): name the one
    // they have. read_own and list note no recall, so checking is not use.
    for (const services::RecordEntry& r :
         memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{})) {
        if (r.kind != kind) {
            continue;
        }
        // Only a note the user kept with `remember` is a duplicate: an intent recorded by `do` can
        // share its kind and text but is not a note (review of #724).
        if (const auto own = memory_.read_own(caps_, kMemorySpace, r.id);
            own && own->predicate == "note" && own->subject == kMemorySpace && own->object == text) {
            return "already remembered as memory claim#" + std::to_string(r.id.v) + "\n";
        }
    }
    explain_as("remember: a note in your memory");
    const core::ClaimId id{kRemembers + ++next_remember_};
    core::Claim kept{};
    kept.id = id;
    kept.subject = kMemorySpace;
    kept.predicate = "note";
    kept.object = text;
    kept.valid_from = now_;
    kept.valid_to = until;  // Memory erases it then (M2.180)
    kept.recorded_at = now_;
    kept.status = core::EpistemicStatus::UserAsserted;
    kept.owner = kUser;
    kept.label = core::kTrusted;
    kept.provenance.step = core::StepId{id.v};
    auto auth = typed_step(core::StepId{id.v}, "remember a note",
                           core::Effect{core::Operation::Create, kMemorySpace,
                                        core::ContentRef::of(services::MemoryService::payload_for(id)),
                                        core::Reversibility::Reversible, core::kTrusted, "memory.record"});
    if (!auth) {
        return "remembering was refused\n";
    }
    if (auto done = memory_.record(*auth, kept, kind); !done) {
        // Kinds declared with `declare` (M2.158) bind notes too: say which rule refused it.
        using Code = services::MemoryError::Code;
        switch (done.error().code) {
            case Code::UndeclaredKind:
                return "remembering was refused: kind \"" + kind + "\" is not declared (declare " + kind + ")\n";
            case Code::KindViolation:
                return "remembering was refused: it breaks the rules of kind \"" + kind + "\" (see kinds)\n";
            default: return "remembering was refused\n";
        }
    }
    return "remembered as memory claim#" + std::to_string(id.v) +
           (until ? ", until tick " + std::to_string(*until) : std::string{}) + "\n";
}

std::string Shell::declare(const std::string& kind, const services::MemoryKind& rules) {
    // memory.declare_kind as the user's typed Step (M2.158). Once a space declares any kind,
    // records of undeclared kinds are refused; the shell records every intent the user states,
    // so the first declaration also declares "intent" with no rules, in its own Step.
    explain_as("declare: memory kind \"" + kind + "\"");
    const auto step = [this](const std::string& name, const services::MemoryKind& r) -> bool {
        auto auth = typed_step(core::StepId{kDeclares + ++next_declare_}, "declare a memory kind",
                               core::Effect{core::Operation::Write, kMemorySpace,
                                            core::ContentRef::of(services::MemoryService::kind_payload(name, r)),
                                            core::Reversibility::Reversible, core::kTrusted, "memory.declare_kind"});
        if (!auth || !memory_.declare_kind(*auth, name, r)) {
            return false;
        }
        declared_kinds_.insert(name);
        declared_at_.try_emplace(name, now_);  // the first declaration's tick (M2.304)
        return true;
    };
    std::string out;
    if (kind != "intent" && !memory_.kind(kMemorySpace, "intent")) {
        if (!step("intent", services::MemoryKind{})) {
            return "declaring memory kinds was refused\n";
        }
        out += "declared memory kind \"intent\" with no rules, so your intents are still kept\n";
    }
    if (!step(kind, rules)) {
        return out + "declaring memory kind \"" + kind + "\" was refused\n";
    }
    return out + "declared memory kind \"" + kind + "\"; records of kinds not declared are refused from now on\n";
}

std::string Shell::records_by_age(const std::optional<std::string>& kind, std::optional<core::Instant> since) const {
    // `records by age [as <kind>]` (M2.267, M2.268): the user's live records (or one kind's),
    // oldest first (ties by id), each with how many ticks ago it was recorded. memory.list notes
    // no recall, so this is not use.
    auto listed = memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{});
    if (kind) {
        std::erase_if(listed, [&kind](const services::RecordEntry& r) { return r.kind != *kind; });
    }
    if (since) {  // M2.270
        std::erase_if(listed, [since](const services::RecordEntry& r) { return r.recorded_at < *since; });
    }
    std::ranges::sort(listed, {}, [](const services::RecordEntry& r) { return std::pair{r.recorded_at, r.id}; });
    std::string out;
    for (const services::RecordEntry& r : listed) {
        const core::Instant age = now_ >= r.recorded_at ? now_ - r.recorded_at : 0;
        out += "  claim#" + std::to_string(r.id.v) + " " + r.kind + ", recorded at tick " +
               std::to_string(r.recorded_at) + ", " + std::to_string(age) + " tick" + (age == 1 ? "" : "s") + " old\n";
    }
    if (out.empty()) {
        return kind ? "no memory records of kind \"" + *kind + "\"\n" : "no memory records\n";
    }
    return out;
}

std::string Shell::kinds_by_age(std::optional<core::Instant> since) const {
    // `kinds by age` (M2.259): the kinds in use, by their oldest live record's tick, oldest first
    // (ties by name). memory.list notes no recall, so this is not use.
    std::map<std::string, core::Instant> oldest;
    for (const services::RecordEntry& r :
         memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{})) {
        if (since && r.recorded_at < *since) {
            continue;  // `since <tick>` (M2.263)
        }
        const auto [it, fresh] = oldest.try_emplace(r.kind, r.recorded_at);
        if (!fresh) {
            it->second = std::min(it->second, r.recorded_at);
        }
    }
    std::vector<std::pair<core::Instant, std::string>> order;
    order.reserve(oldest.size());
    for (const auto& [kind, at] : oldest) {
        order.emplace_back(at, kind);
    }
    std::ranges::sort(order);
    std::string out;
    for (const auto& [at, kind] : order) {
        out += "  " + kind + ": oldest record from tick " + std::to_string(at) + "\n";
    }
    if (out.empty() && since) {
        return "no memory records recorded since tick " + std::to_string(*since) + "\n";
    }
    return out.empty() ? "no memory records, so no kinds in use\n" : out;
}

std::string Shell::kind_size(const std::string& kind, core::Instant since) const {
    // `kinds by size as <kind>` (M2.299): how many live records one kind has and the bytes they
    // take together. memory.list notes no recall, so this is not use.
    std::size_t n = 0;
    std::uint64_t bytes = 0;
    for (const services::RecordEntry& r :
         memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{})) {
        if (r.kind == kind && r.recorded_at >= since) {  // `since <tick>` (M2.300)
            ++n;
            bytes += r.bytes;
        }
    }
    if (n == 0) {
        return "no memory records of kind \"" + kind + "\"" +
               (since > 0 ? " recorded since tick " + std::to_string(since) : std::string{}) + "\n";
    }
    return "  " + kind + ": " + std::to_string(n) + " record" + (n == 1 ? "" : "s") + ", " + std::to_string(bytes) +
           " bytes\n";
}

std::string Shell::kind_age(const std::string& kind) const {
    // `kinds by age as <kind>` (M2.294): one kind's live records, the tick of the oldest and of the
    // newest. memory.list notes no recall, so this is not use.
    std::optional<std::pair<core::Instant, core::Instant>> span;
    std::size_t n = 0;
    for (const services::RecordEntry& r :
         memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{})) {
        if (r.kind != kind) {
            continue;
        }
        ++n;
        span = span ? std::pair{std::min(span->first, r.recorded_at), std::max(span->second, r.recorded_at)}
                    : std::pair{r.recorded_at, r.recorded_at};
    }
    if (!span) {
        return "no memory records of kind \"" + kind + "\"\n";
    }
    return "  " + kind + ": " + std::to_string(n) + " record" + (n == 1 ? "" : "s") + ", oldest from tick " +
           std::to_string(span->first) + ", newest from tick " + std::to_string(span->second) + "\n";
}

std::string Shell::kinds_empty(std::optional<core::Instant> since, bool by_age) const {
    // The declared kinds no live record has (M2.245), by name: rules nothing uses yet, or any more.
    // `since` counts only records recorded from that tick on (M2.252). memory.list notes no
    // recall, so this is not use.
    std::set<std::string> used;
    for (const services::RecordEntry& r :
         memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{})) {
        if (!since || r.recorded_at >= *since) {
            used.insert(r.kind);
        }
    }
    // `by age` (M2.304): the earliest declared first (ties by name), each with its declaration tick.
    std::vector<std::pair<core::Instant, std::string>> order;
    for (const std::string& declared : declared_kinds_) {
        if (!used.contains(declared)) {
            const auto at = declared_at_.find(declared);
            order.emplace_back(at == declared_at_.end() ? core::Instant{0} : at->second, declared);
        }
    }
    if (by_age) {
        std::ranges::sort(order);
    }
    std::string out;
    for (const auto& [at, declared] : order) {
        out += "  " + declared + (by_age ? ", declared at tick " + std::to_string(at) : std::string{}) + "\n";
    }
    return out.empty() ? "every declared memory kind holds a record\n" : out;
}

std::string Shell::kinds(bool by_size, bool by_use, std::optional<core::Instant> since) const {
    // The kinds the user's records use (M2.157), with how many of each and the rules the space
    // declares for it (MemoryService::kind). memory.list notes no recall, so this is not use.
    std::map<std::string, std::size_t> counts;
    std::map<std::string, std::uint64_t> bytes;  // what each kind takes together (M2.194)
    // When a record of each kind was last recalled (M2.218); recall_stats notes no recall.
    std::map<std::string, core::Instant> last_recalled;
    const auto last = last_recalls();
    for (const std::string& declared : declared_kinds_) {
        if (!since) {
            counts.emplace(declared, 0);  // a declared kind shows its rules before any record has it (review of #723)
        }
    }
    for (const services::RecordEntry& r :
         memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{})) {
        if (since && r.recorded_at < *since) {
            continue;  // `kinds since <tick>` (M2.228): only records recorded from that tick on
        }
        ++counts[r.kind];
        bytes[r.kind] += r.bytes;
        if (const auto it = last.find(r.id); it != last.end()) {
            if (const std::optional<core::Instant>& at = it->second; at) {
                core::Instant& latest = last_recalled[r.kind];
                latest = std::max(latest, *at);
            }
        }
    }
    if (counts.empty() && since) {
        return "no memory records recorded since tick " + std::to_string(*since) + "\n";
    }
    if (counts.empty()) {
        return "no memory records, so no kinds in use\n";
    }
    // With `by_size` (M2.200): the kinds whose records take the most bytes first; ties by name.
    std::vector<std::pair<std::string, std::size_t>> order(counts.begin(), counts.end());
    if (by_size) {
        std::ranges::stable_sort(order, std::greater<>{}, [&bytes](const auto& kc) {
            return bytes.contains(kc.first) ? bytes.at(kc.first) : 0;
        });
    } else if (by_use) {
        // Least recently recalled first, never-recalled first of all (M2.220); ties by name.
        std::ranges::stable_sort(order, {}, [&last_recalled](const auto& kc) {
            const auto it = last_recalled.find(kc.first);
            return it == last_recalled.end() ? std::optional<core::Instant>{}
                                             : std::optional<core::Instant>{it->second};
        });
    }
    std::string out;
    for (const auto& [name, count] : order) {
        out += "  " + name + ": " + std::to_string(count) + " record" + (count == 1 ? "" : "s");
        if (count > 0) {
            out += ", " + std::to_string(bytes[name]) + " bytes";
            const auto at = last_recalled.find(name);
            out += at == last_recalled.end() ? std::string(", never recalled")
                                             : ", last recalled at tick " + std::to_string(at->second);
        }
        if (const std::optional<core::Instant> ttl = memory_.retention(name); ttl) {
            out += ", expires " + std::to_string(*ttl) + " ticks after recording";  // M2.186
        }
        const auto rules = memory_.kind(kMemorySpace, name);
        if (!rules) {
            out += ", no declared rules\n";
            continue;
        }
        if (const std::optional<std::uint64_t>& most = rules->max_bytes; most) {
            out += ", at most " + std::to_string(*most) + " bytes each";
        }
        if (!rules->predicates.empty()) {
            out += ", predicates:";
            for (const std::string& p : rules->predicates) {
                out += " " + p;
            }
        }
        out += "\n";
    }
    return out;
}

std::string Shell::export_memory(std::optional<core::Instant> since, std::optional<std::string> kind) {
    // memory.export as a typed Step (M2.156): the Governor audits it, and it exports once. Every
    // record of the user's own, with kind, expiry and grants, so they can take their memory along.
    explain_as("export: your memory");
    auto auth = typed_step(core::StepId{kExports + ++next_export_}, "export your memory",
                           core::Effect{core::Operation::Read, kMemorySpace,
                                        core::ContentRef::of(services::MemoryService::export_payload(kMemorySpace)),
                                        core::Reversibility::Reversible, core::kTrusted, "memory.export"});
    if (!auth) {
        return "exporting your memory was refused\n";
    }
    const auto exported = memory_.export_space(*auth, kMemorySpace);
    if (!exported) {
        return "exporting your memory was refused\n";
    }
    // With `since` (M2.211): only records recorded at or after that tick are printed; the audited
    // Step is the same memory.export of the space.
    std::vector<const services::ExportedRecord*> shown;
    for (const services::ExportedRecord& r : *exported) {
        if ((!since || r.claim.recorded_at >= *since) && (!kind || r.kind == *kind)) {
            shown.push_back(&r);
        }
    }
    std::string out = "exported " + std::to_string(shown.size()) + " record" + (shown.size() == 1 ? "" : "s");
    if (since) {
        out += " recorded since tick " + std::to_string(*since);
    }
    if (kind) {
        out += " of kind " + *kind;  // M2.223: the audited Step is still the whole space's export
    }
    if (since || kind) {
        out += " (of " + std::to_string(exported->size()) + ")";
    }
    out += "\n";
    for (const services::ExportedRecord* rp : shown) {
        const services::ExportedRecord& r = *rp;
        // The content is quoted and escaped, so text that looks like ", shared with ..." can never
        // read as a grant: everything after the closing quote is metadata (review of #721).
        out += "  claim#" + std::to_string(r.claim.id.v) + " " + r.kind + " " + r.claim.predicate + ": " +
               quoted(r.claim.object);
        if (const std::optional<core::Instant>& expires = r.expires_at; expires) {
            out += ", expires at tick " + std::to_string(*expires);
        }
        for (const services::ExportedGrant& g : r.shares) {
            out += ", shared with principal#" + std::to_string(g.with.v);
            if (const std::optional<core::Instant>& until = g.until; until) {
                out += " until tick " + std::to_string(*until);
            }
        }
        out += "\n";
    }
    return out;
}

std::string Shell::find_word(const std::string& word, std::optional<core::ObjectId> in, bool under, bool memory_only,
                             const std::optional<std::string>& kind, std::optional<core::Instant> since) const {
    // The user's records whose content has the word (M2.155). Matching reads with list + read_own,
    // which note no recall; then only the matches are recalled, so only they count as used.
    const std::string want = lower(word);
    std::vector<core::ClaimId> matches;
    for (const services::RecordEntry& r :
         memory_.list(caps_, kMemorySpace).value_or(std::vector<services::RecordEntry>{})) {
        if (kind && r.kind != *kind) {
            continue;  // `in memory as <kind>` (M2.237)
        }
        if (since && r.recorded_at < *since) {
            continue;  // `since <tick>` (M2.251)
        }
        if (const auto own = memory_.read_own(caps_, kMemorySpace, r.id);
            own && lower(own->object).find(want) != std::string::npos) {
            matches.push_back(r.id);
        }
    }
    std::string out;
    if (!matches.empty()) {
        const auto recalled = memory_.recall(caps_, kMemorySpace, services::Pattern{}, now_, matches);
        if (!recalled) {
            return "recalling your memory was refused\n";
        }
        for (const core::Claim& c : *recalled) {
            out += "  claim#" + std::to_string(c.id.v) + " " + c.predicate + ": " + c.object + "\n";
        }
        out += "(recalled at tick " + std::to_string(now_) + ": these count as used)\n";
    }
    if (memory_only) {
        const std::string when = since ? " recorded since tick " + std::to_string(*since) : std::string{};
        return out.empty() ? "no " + (kind ? *kind + " " : std::string{}) + "memory record" + when + " mentions \"" +
                                 word + "\"\n"
                           : out;
    }
    // Then the believed knowledge notes that mention it (M2.192), scope by scope; a query is a
    // read of the scope, so it counts as using the scope, as `ask` does.
    // `in <scope>` (M2.221) keeps only that scope's notes; memory is still searched.
    std::string notes;
    const std::vector<services::ScopeEntry> listed = knowledge_.list_scopes(caps_);
    if (in && !std::ranges::contains(listed, *in, &services::ScopeEntry::scope)) {
        return scope_label(*in) + " is not an open knowledge scope\n";
    }
    // `under <scope>` (M2.225) keeps the scope and every open scope below it.
    std::set<core::ObjectId> keep;
    if (in && under) {
        std::ranges::copy(subtree(*in), std::inserter(keep, keep.end()));
    } else if (in) {
        keep.insert(*in);
    }
    for (const services::ScopeEntry& e : listed) {
        if (in && !keep.contains(e.scope)) {
            continue;
        }
        const auto claims =
            knowledge_.query(caps_, e.scope, services::Pattern{.predicate = "note"}, services::AsOf{now_, now_});
        for (const core::Claim& c : claims.value_or(std::vector<core::Claim>{})) {
            if (lower(c.object).find(want) != std::string::npos && (!since || c.recorded_at >= *since)) {
                notes += "  claim#" + std::to_string(c.id.v) + " in " + scope_label(e.scope) + ": " + c.object + "\n";
            }
        }
    }
    if (!notes.empty()) {
        out += "knowledge notes:\n" + notes;
    }
    if (out.empty() && since) {
        return "nothing recorded since tick " + std::to_string(*since) + " mentions \"" + word + "\"\n";
    }
    if (out.empty()) {
        return "no memory record or knowledge note mentions \"" + word + "\"\n";
    }
    return out;
}

std::string Shell::usage() const {
    // What the user holds against their limits (M2.151): the memory space's bytes against its
    // quota, then each open scope's believed Claims against its limit. Reading counts is not use.
    std::string out;
    if (const auto space = memory_.usage(caps_, kMemorySpace)) {
        out += "  memory: " + std::to_string(space->records) + " record" + (space->records == 1 ? "" : "s") + ", " +
               std::to_string(space->bytes) + " bytes";
        if (const std::optional<std::uint64_t>& quota = space->quota; quota) {
            out += " of " + std::to_string(*quota) + " allowed";
        } else {
            out += ", no quota";
        }
        out += "\n";
    } else {
        out += "  memory: reading it was refused\n";
    }
    for (const services::ScopeEntry& e : knowledge_.list_scopes(caps_, kKnowledgeRoot)) {
        const auto named = scope_names_.find(e.scope);
        out += "  scope#" + std::to_string(e.scope.v) +
               (named == scope_names_.end() ? std::string{} : " \"" + named->second.name + "\"") + ": " +
               std::to_string(e.claims);
        if (const std::optional<std::size_t>& limit = e.limit; limit) {
            out += " of " + std::to_string(*limit) + " claims allowed\n";
        } else {
            out += std::string(e.claims == 1 ? " claim" : " claims") + ", no limit\n";
        }
    }
    return out;
}

std::map<core::ClaimId, std::optional<core::Instant>> Shell::last_recalls() const {
    // The user's own last recall of each record (M2.170); reading stats is not a recall either.
    std::map<core::ClaimId, std::optional<core::Instant>> last;
    for (const services::RecallStat& st :
         memory_.recall_stats(caps_, kMemorySpace).value_or(std::vector<services::RecallStat>{})) {
        last.emplace(st.record, st.last_recall);
    }
    return last;
}

std::string Shell::records(const std::optional<std::string>& kind, bool by_use, std::optional<core::Instant> since,
                           bool only_shared, bool by_size, std::optional<core::Instant> expiring_before) const {
    // memory.list (M2.148): the user's own records without content; listing is not recall, so it
    // never keeps a record out of the Retention review.
    const auto listed = memory_.list(caps_, kMemorySpace);
    if (!listed) {
        return "reading your memory was refused\n";
    }
    const auto last = last_recalls();
    // With `by_use` (M2.174): least recently recalled first, never-recalled before all; ties by id.
    // With `by_size` (M2.199): largest first; ties by id.
    struct Line {
        std::optional<core::Instant> last;
        core::ClaimId id;
        std::uint64_t bytes;
        std::string text;
        std::optional<core::Instant> expires;
    };
    std::vector<Line> lines;
    for (const services::RecordEntry& r : *listed) {
        if (kind && r.kind != *kind) {
            continue;  // one kind only (M2.153)
        }
        if (since && r.recorded_at < *since) {
            continue;  // recorded at or after `since` only (M2.189)
        }
        if (expiring_before && (!r.expires_at || *r.expires_at >= *expiring_before)) {
            continue;  // what retention erases before that tick (M2.233)
        }
        std::string out =
            "  claim#" + std::to_string(r.id.v) + " " + r.kind + ", recorded at tick " + std::to_string(r.recorded_at);
        out += ", " + std::to_string(r.bytes) + " bytes";  // what it counts against the quota (M2.193)
        if (const std::optional<core::Instant>& expires = r.expires_at; expires) {
            out += ", expires at tick " + std::to_string(*expires);
        }
        std::size_t shared = 0;
        for (std::size_t i = 0; i < r.shared_with.size(); ++i) {
            if (i >= r.shared_until.size() || live_grant(r.shared_until[i])) {
                ++shared;
            }
        }
        if (only_shared && shared == 0) {
            continue;
        }
        out += shared == 0 ? ", not shared"
                           : ", shared with " + std::to_string(shared) + " principal" + (shared == 1 ? "" : "s");
        if (const auto it = last.find(r.id); it != last.end()) {
            const std::optional<core::Instant>& at = it->second;
            out += at ? ", last recalled at tick " + std::to_string(*at) : std::string(", never recalled");
        }
        const auto it = last.find(r.id);
        lines.push_back(Line{it == last.end() ? std::nullopt : it->second, r.id, r.bytes, out + "\n", r.expires_at});
    }
    if (by_use) {
        std::ranges::stable_sort(lines, {}, [](const Line& l) { return std::pair{l.last, l.id}; });
    } else if (by_size) {
        std::ranges::stable_sort(lines, std::greater<>{}, &Line::bytes);
    } else if (expiring_before) {
        // Soonest expiry first; ties by id (M2.234). Every listed record has an expiry.
        std::ranges::stable_sort(lines, {}, [](const Line& l) { return std::pair{l.expires, l.id}; });
    }
    std::string out;
    for (const Line& line : lines) {
        out += line.text;
    }
    if (out.empty()) {
        if (only_shared) {
            return "none of your memory records is shared now\n";
        }
        if (expiring_before) {
            return "no memory records" + (kind ? " of kind \"" + *kind + "\"" : std::string{}) +
                   " expire before tick " + std::to_string(*expiring_before) + "\n";
        }
        if (since) {
            return "no memory records" + (kind ? " of kind \"" + *kind + "\"" : std::string{}) + " since tick " +
                   std::to_string(*since) + "\n";
        }
        return kind ? "no memory records of kind \"" + *kind + "\"\n" : "no memory records\n";
    }
    return out;
}

std::string Shell::unshare_all(core::PrincipalId with) {
    if (auto busy = refuse_if_waiting()) {
        return *busy;
    }
    // memory.unshare_all_plan (M2.147): every grant to `with`, a few records to a Step. Shown in
    // full; approve runs it only if the plan is still the one shown.
    const core::GoalId goal{next_goal_++};
    const core::StepId first{kUnshareAllSteps + (++next_unshare_all_ << 8)};
    const auto plan = memory_.unshare_all_plan(caps_, kMemorySpace, with, goal, first);
    const std::string whom = "principal#" + std::to_string(with.v);
    if (!plan) {
        return "unsharing with " + whom + " was refused\n";
    }
    if (plan->plan.steps.empty()) {
        return "nothing shared with " + whom + "\n";
    }
    // Each grant's last recall, so the user sees what is still in use (M2.169).
    std::map<core::ClaimId, std::optional<core::Instant>> last;
    for (const services::GrantEntry& g :
         memory_.shared_with(caps_, kMemorySpace, with).value_or(std::vector<services::GrantEntry>{})) {
        last.emplace(g.record, g.last_recall);
    }
    std::string out = "plan for goal #" + std::to_string(goal.v) + ": stop sharing with " + whom;
    for (const auto& records : plan->records) {
        out += "\n  one Step:";
        for (const core::ClaimId r : records) {
            out += " memory claim#" + std::to_string(r.v);
            const auto it = last.find(r);
            if (it == last.end()) {
                continue;
            }
            const std::optional<core::Instant>& at = it->second;
            out += at ? " (last recalled at tick " + std::to_string(*at) + ")" : std::string(" (never recalled)");
        }
    }
    waiting_ = PendingUnshareAll{with, goal, first, core::plan_digest(plan->plan)};
    return out + "\nType approve to go ahead, or cancel. Sharing again undoes it.\n";
}

void Shell::grants_changed(core::PrincipalId with) {
    if (auto* waiting = std::get_if<PendingUnshareAll>(&waiting_); waiting != nullptr && waiting->with == with) {
        waiting->changed = true;
    }
}

std::string Shell::approve_unshare_all(const PendingUnshareAll& u) {
    const std::string whom = "principal#" + std::to_string(u.with.v);
    const auto plan = memory_.unshare_all_plan(caps_, kMemorySpace, u.with, u.goal, u.first);
    if (u.changed || !plan || core::plan_digest(plan->plan) != u.shown) {
        return "what you share with " + whom + " changed since you saw it; nothing ran\n";
    }
    explain_as("unshare all: with " + whom);
    sim::UnshareAllRunner runner{governor_, contracts_, memory_, caps_};
    if (!runner.start(kMemorySpace, u.with, u.goal, u.first)) {
        return "the governor refused to stop sharing with " + whom + "\n";
    }
    // One approved Step at a time; each is the user's own approval for that Step only.
    while (const auto step = runner.next_step()) {
        if (!runner.run_next(core::UserApproval{*step, kUser})) {
            return "stopping sharing with " + whom + " was refused part way; see shares " + std::to_string(u.with.v) +
                   "\n";
        }
    }
    return "approved; stopped sharing with " + whom + "\n";
}

std::string Shell::outbox() const {
    if (outbox_.sent.empty()) {
        return "outbox empty\n";
    }
    std::string out;
    for (const auto& e : outbox_.sent) {
        out += "  " + e.contract + " object#" + std::to_string(e.target.v) + " \"" +
               std::string(store_.content().get(e.payload).value_or("<content missing>")) + "\"\n";
    }
    return out;
}

}  // namespace aios::shell
