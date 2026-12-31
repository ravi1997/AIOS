#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "aios/core/audit.hpp"
#include "aios/core/cap_table.hpp"
#include "aios/core/goal.hpp"
#include "aios/core/governor.hpp"
#include "aios/core/intent.hpp"
#include "aios/core/plan.hpp"
#include "aios/core/service_contract.hpp"
#include "aios/nn/command_completer.hpp"
#include "aios/nn/governed_registry.hpp"
#include "aios/nn/model_registry.hpp"
#include "aios/planning/ask_user.hpp"
#include "aios/planning/intent_resolver.hpp"
#include "aios/planning/rule_planner.hpp"
#include "aios/services/context.hpp"
#include "aios/services/knowledge.hpp"
#include "aios/services/memory.hpp"
#include "aios/sim/event_queue.hpp"
#include "aios/sim/executor.hpp"
#include "aios/sim/object_store.hpp"
#include "aios/sim/retention_review.hpp"
#include "aios/sim/review_inbox.hpp"
#include "aios/sim/scope_review.hpp"
#include "aios/sim/share_review.hpp"

namespace aios::shell {

/// The v0.1 text shell (roadmap M9.1a), over the simulator. One user states intents, sees the
/// plan, approves what needs approval, and asks why. Every action goes through the same
/// Governor as any agent; the shell holds no authority the user did not delegate to it.
///
/// Commands: help [command], ls, do <verb> <object>, say <request>, complete <prefix>, models, model use, shadow, yes,
/// no, approve, cancel, history, explain, audit [contract], outbox, share <claim> <principal>, unshare <claim>
/// <principal>, shares, scope <name> [under <scope>] [limit <n>], scopes, rename <scope> <name>, note <scope> <text>,
/// ask <scope> [<predicate>], why <claim>, forget <claim>, close <scope>, reviews, keep <n>, snooze <n> <ticks>, drop
/// <n>, quit. `say` lets the nn IntentParser propose a reading of free text (M5.32b2); the resolver turns it into a
/// question, and only the user's `yes` records the intent or runs the command. `complete` shows the nn
/// CommandCompleter's suggestion for a line (M5.38b) and never runs it; candidate completers run beside it in shadow
/// and `shadow` lists where they disagreed (M5.44b). `reviews` lists what the review sweeps suggest (idle grants,
/// unused scopes, intents not used for a while) and `keep <n>` dismisses one (M2.100); `drop <n>` shows the Step that
/// acts on one and runs it only after `approve`: forgetting a record (M2.106a), or stopping a grant or closing a scope
/// through UnshareAllRunner and CloseTreeRunner (M2.106b). Nothing there is ever done without its own approved Step.
/// TODO(roadmap M9.1b): the same shell on the kernel's serial console.
class Shell {
public:
    static constexpr core::PrincipalId kUser{1};
    /// How many command ranges `history` keeps for its typed-commands section (M2.142).
    static constexpr std::size_t kMaxTyped = 256;
    /// The object that names the shell's model registry; model.activate Steps write to it.
    static constexpr core::ObjectId kModelsObject{1000};

    Shell();
    Shell(const Shell&) = delete;
    Shell& operator=(const Shell&) = delete;
    Shell(Shell&&) = delete;
    Shell& operator=(Shell&&) = delete;
    ~Shell() = default;

    /// Runs one command line and returns what to print (empty for a blank line).
    std::string handle(std::string_view line);

    [[nodiscard]] bool done() const noexcept { return done_; }

    /// The shell's judges by name and version (M5.41a). "completer" v1 is the built-in CommandCompleter.
    [[nodiscard]] const nn::ModelRegistry<std::string>& models() const noexcept { return models_.registry(); }

    /// Registers a native completer model file as `version` of "completer". It is only a candidate:
    /// the active version changes only by `model use completer <version>`, a Governor-authorised,
    /// audited model.activate Step (M5.41b).
    std::expected<core::JudgeId, nn::ModelFileRegistration> add_completer_file(std::uint32_t version,
                                                                               std::span<const std::uint8_t> file);

private:
    friend struct ShellTestAccess;  ///< Tests act as another principal through it (M2.141).
    static core::ContractRegistry registry();
    static std::string help();
    /// The words the help lines allow after a prefix ending in a space (M2.509).
    static std::string next_words_from_help(std::string_view prefix);
    /// `help [<command>] count headings [<words>]` (M2.514, M2.519, M2.535).
    static std::string help_count_headings_command(const std::vector<std::string_view>& w);
    /// The lines under one heading of the full help, the heading too (M2.500).
    static std::string help_section(std::string_view heading);
    /// `help headings` / `help count headings` (M2.501, M2.514).
    static std::string help_headings(bool count_forms, std::string_view command = {}, std::string_view holding = {});
    /// A help form read with and without each optional `[...]` part (M2.512).
    static std::vector<std::string> help_form_variants(std::string_view form);
    /// `help <command>` (M2.137): usage, what it changes and its contracts, or its help line.
    static std::string help(std::string_view command, std::string_view words = {});
    /// `help [<command>] count` (M2.413, M2.415): the count commands' help lines.
    static std::string help_count(std::string_view command, std::string_view words = {});
    std::string list() const;
    std::string run(std::string_view verb, std::string_view object);
    /// Plans and runs an intent already recorded in intents_ as the user's own.
    std::string run_recorded(core::ClaimId recorded);
    std::string say(std::string_view request);
    std::string complete(std::string_view prefix);
    std::string list_models() const;
    /// `shadow`: where candidate models disagreed with the active one (M5.44b).
    std::string shadow() const;
    /// `model use <name> <version>`: the user's typed command, proposed as a model.activate Step.
    std::string use_model(std::string_view name, std::uint32_t version);
    std::string answer(bool yes);
    /// Objects whose content is `name` or ends with " name" (any case), or "object#N" / "N" if it exists.
    std::vector<core::ObjectId> lookup(std::string_view name) const;
    std::string approve();
    std::string cancel();
    /// `history [<n>]`: with n, only the last n typed commands (M2.146).
    /// `only`: one typed command's entries (M2.177).
    /// `since`: typed commands from that tick on (M2.181).
    /// `refused`: only typed commands with at least one Denied decision (M2.196).
    /// "; K earlier let go: A allowed, R refused (audit has them)" for `history count by verdict` (M2.469).
    [[nodiscard]] std::string let_go_by_verdict(const std::optional<std::string>& only, bool since) const;
    /// `history by verdict` (M2.484): kept typed commands, allowed then refused.
    /// Kept refused typed commands per denial reason, most first (M2.495, M2.502).
    [[nodiscard]] std::vector<std::pair<std::string, std::size_t>> refused_reasons(
        const std::optional<std::string>& only, std::optional<core::Instant> since = std::nullopt) const;
    /// `history refused by reason` (M2.495).
    [[nodiscard]] std::string history_refused_by_reason(const std::vector<std::string_view>& w) const;
    /// `history names` (M2.508).
    [[nodiscard]] std::string history_names(bool refused_only = false,
                                            std::optional<core::Instant> since = std::nullopt) const;
    [[nodiscard]] std::string history_names_command(const std::vector<std::string_view>& words) const;
    /// The command names history holds, as " a, b," (M2.504).
    [[nodiscard]] std::string command_names() const;
    /// Parses `history by verdict ...` apart from handle().
    [[nodiscard]] std::string history_by_verdict_command(const std::vector<std::string_view>& w) const;
    [[nodiscard]] std::string history_by_verdict(std::optional<core::Instant> since,
                                                 const std::optional<std::string>& only = std::nullopt,
                                                 bool refused_only = false,
                                                 std::optional<std::size_t> last = std::nullopt) const;
    [[nodiscard]] std::string history_count_command(const std::vector<std::string_view>& w) const;
    [[nodiscard]] std::string history_count(bool refused_only, core::Instant since = 0,
                                            const std::optional<std::string>& only = std::nullopt) const;
    /// Per command name: (typed commands that reached the Governor, how many it refused).
    [[nodiscard]] std::map<std::string, std::pair<std::size_t, std::size_t>> command_counts(
        std::optional<core::Instant> since) const;
    [[nodiscard]] std::string history_by_command(std::optional<core::Instant> since = std::nullopt,
                                                 const std::optional<std::string>& only = std::nullopt,
                                                 bool refused_only = false) const;
    std::string history(std::optional<std::size_t> last = std::nullopt,
                        const std::optional<std::string>& only = std::nullopt,
                        std::optional<core::Instant> since = std::nullopt, bool refused = false) const;
    std::string explain() const;
    std::string audit(std::string_view arg, std::optional<core::Instant> since = std::nullopt) const;
    std::string audit_since(core::Instant since) const;  ///< M2.206
    /// `audit refused` (M2.232): only the Denied decisions; `since <tick>` from a tick on (M2.236).
    [[nodiscard]] std::string audit_denied_by_contract(core::Instant since = 0) const;
    [[nodiscard]] std::string audit_by_verdict(std::optional<core::Instant> since = std::nullopt,
                                               const std::optional<std::string>& contract = std::nullopt) const;
    [[nodiscard]] std::string audit_by_contract(std::optional<core::Instant> since = std::nullopt) const;
    [[nodiscard]] std::string audit_refused_by(bool by_contract, std::optional<core::Instant> since = std::nullopt,
                                               std::string_view contract = {}) const;
    [[nodiscard]] std::string audit_refused(std::optional<core::Instant> since = std::nullopt,
                                            std::string_view contract = {}) const;
    std::string outbox() const;
    /// `share <claim> <principal>`: shares one of the user's memory records with a principal, as
    /// the user's own memory.share Step (M2.111). Unused grants then show up in `reviews`.
    /// `share <claim> <principal> [until <tick>]`; with an end, the grant lapses then (M2.150).
    std::string share(core::ClaimId record, core::PrincipalId with, std::optional<core::Instant> until = std::nullopt);
    /// `unshare <claim> <principal>`: drops one grant as the user's own memory.unshare Step (M2.120).
    std::string unshare(core::ClaimId record, core::PrincipalId with);
    /// Ends every grant of `record` in one typed Step (M2.190).
    std::string unshare_everyone(core::ClaimId record);
    /// `shares`: every grant of the user's space, by grantee then record, with when it was made.
    /// `shares [<principal>]`: every grant, or only those to `only` (M2.143).
    /// Whether a grant ending at `until` still holds now (review of #715): what recall enforces.
    /// `shared` (M2.161): what others share with the user (memory.shared_into), without content.
    std::string shared(bool by_use = false, std::optional<core::PrincipalId> from = std::nullopt,
                       std::optional<core::Instant> since = std::nullopt) const;
    [[nodiscard]] bool live_grant(const std::optional<core::Instant>& until) const;
    /// `by_use`: least recently recalled first (M2.179).
    [[nodiscard]] std::string shares_count_command(const std::vector<std::string_view>& w) const;
    [[nodiscard]] std::string shares_count(std::optional<core::PrincipalId> only = std::nullopt,
                                           core::Instant since = 0) const;
    [[nodiscard]] std::string shares_by_principal(std::optional<core::Instant> since = std::nullopt,
                                                  bool by_use = false) const;
    std::string shares(std::optional<core::PrincipalId> only = std::nullopt, bool by_use = false,
                       std::optional<core::Instant> since = std::nullopt,
                       std::optional<core::Instant> expiring_before = std::nullopt, bool by_age = false) const;
    /// `scope <name>`: creates a Knowledge scope and asserts its name in it, as the user's own
    /// Steps (M2.111). The scope review reads it from then on, so an unused scope shows in `reviews`.
    std::string make_scope(const std::string& name, core::ObjectId parent, std::optional<std::size_t> limit);
    /// `scopes` (M2.124): each Knowledge scope the user can read, its name, believed Claims and last use.
    /// `scopes [<scope>]`: every open scope as a tree, or `under` and its subtree only (M2.139).
    std::string scopes(std::optional<core::ObjectId> under = std::nullopt,
                       std::optional<core::Instant> since = std::nullopt) const;
    /// `scopes by use` (M2.173): open scopes, most recently used first.
    [[nodiscard]] std::string scopes_by_use(bool by_size = false, std::optional<core::ObjectId> under = std::nullopt,
                                            std::optional<core::Instant> since = std::nullopt) const;
    /// `scopes empty` (M2.231): open scopes with no believed Claim besides their name.
    [[nodiscard]] std::string scopes_by_age(std::optional<core::ObjectId> under = std::nullopt,
                                            std::optional<core::Instant> since = std::nullopt) const;
    [[nodiscard]] std::string scopes_empty(std::optional<core::Instant> since = std::nullopt,
                                           std::optional<core::ObjectId> under = std::nullopt,
                                           bool by_age = false) const;
    /// The latest of a scope's asserts, retractions and reads.
    [[nodiscard]] std::optional<core::Instant> last_use(core::ObjectId scope) const;
    /// "scope#N" and its name, if it has one.
    [[nodiscard]] std::string scope_label(core::ObjectId scope) const;
    /// A scope by id, or by the name `scope` or `rename` gave it (M2.132); the refusal to show otherwise.
    [[nodiscard]] std::expected<core::ObjectId, std::string> scope_ref(std::string_view word) const;
    /// "written by <typed command> at tick T" for a Claim a typed Step wrote, else empty (M2.185).
    [[nodiscard]] std::string written_by(core::ClaimId claim) const;
    /// `why scope <scope>`: who created it, when, and its parent (M2.191).
    [[nodiscard]] std::string why_scope(std::string_view word) const;
    /// `notes <scope>`: the believed notes, oldest first (M2.210).
    [[nodiscard]] std::string retractions_by_reason(core::Instant since = 0,
                                                    std::optional<core::ObjectId> scope = std::nullopt,
                                                    bool tree = false) const;
    [[nodiscard]] std::string retractions_by_scope(core::Instant since = 0,
                                                   std::optional<core::ObjectId> under = std::nullopt) const;
    /// `retractions ...`: the command's parsing, apart from handle().
    [[nodiscard]] std::string records_command(const std::vector<std::string_view>& w) const;
    [[nodiscard]] std::string notes_command(const std::vector<std::string_view>& w) const;
    [[nodiscard]] std::string audit_count(const std::vector<std::string_view>& w) const;
    [[nodiscard]] std::string kinds_count(const std::vector<std::string_view>& w) const;
    [[nodiscard]] std::string scopes_empty_count(const std::vector<std::string_view>& w) const;
    [[nodiscard]] std::string scopes_count(const std::vector<std::string_view>& w) const;
    [[nodiscard]] std::string retractions_command(const std::vector<std::string_view>& w) const;
    [[nodiscard]] std::string notes(core::ObjectId scope, std::optional<core::Instant> since = std::nullopt,
                                    bool with_age = false) const;
    /// `notes <scope> tree` (M2.226): the notes of the scope and of every open scope under it.
    /// With `since` (M2.229), only the notes written at or after it.
    [[nodiscard]] std::string notes_tree(core::ObjectId root, std::optional<core::Instant> since = std::nullopt,
                                         bool with_age = false) const;
    /// The open scopes at or below `root`, root first.
    [[nodiscard]] std::vector<core::ObjectId> subtree(core::ObjectId root) const;
    /// The tick the shell created `scope` at, from its create_scope audit record (M2.195).
    [[nodiscard]] std::optional<core::Instant> created_at(core::ObjectId scope) const;
    /// Why `name` cannot name a scope: an open scope other than `except` has it (M2.172).
    [[nodiscard]] std::optional<std::string> name_taken(std::string_view name,
                                                        std::optional<core::ObjectId> except) const;
    /// `rename <scope> <name>` (M2.126): retracts the scope's "scope.name" Claim and asserts the new one.
    std::string rename(core::ObjectId scope, const std::string& name);
    /// `note <scope> <text>`: asserts the user's text as a Claim in one of their scopes (M2.117).
    std::string note(core::ObjectId scope, const std::string& text);
    /// `ask <scope>`: lists the Claims believed in a scope now; a read the scope review counts.
    /// With a predicate, only the Claims that have it (M2.140).
    std::string ask(core::ObjectId scope, std::optional<std::string> predicate = std::nullopt,
                    std::optional<core::Instant> since = std::nullopt) const;  ///< M2.166: since a tick
    /// `why <claim>` (M2.129): the Claim's evidence chain (knowledge.why) and any retraction's reason.
    std::string why(core::ClaimId claim) const;
    /// `why <claim>` for one of the user's Memory records (M2.144): content, kind, what it cites,
    /// what cites it, its grants and promoted copies; nullopt if the space has no such record.
    std::optional<std::string> why_memory(core::ClaimId record) const;
    /// `retractions <scope> [all]` (M2.145): the scope's retractions, newest first, with why; the
    /// latest kShownRetractions only unless `all`.
    /// M2.163: tree; M2.205: only retractions made at or after `since`.
    std::string retractions(core::ObjectId scope, bool all, bool tree = false, core::Instant since = 0) const;
    static constexpr std::size_t kShownRetractions = 10;
    /// A Knowledge Claim the user can read, as `why` shows it, and its scope; nullopt otherwise.
    using ScopedClaim = services::ScopedClaim;
    std::optional<ScopedClaim> knowledge_claim(core::ClaimId claim) const;
    /// `retract <claim>` and `restore <claim>` (M2.130): Compensable knowledge.retract and
    /// knowledge.restore, each the user's own typed Step. A scope's name changes only by rename.
    std::string retract(core::ClaimId claim);
    std::string restore(core::ClaimId claim);
    /// `promote <memory claim> <scope>` (M2.135): knowledge.promote of one of the user's records.
    std::string promote(core::ClaimId record, core::ObjectId scope);
    /// The refusal for forgetting `record` (and `along`) while Knowledge believes a promoted copy
    /// of any of them; nullopt if none is.
    [[nodiscard]] std::optional<std::string> promoted_block(core::ClaimId record,
                                                            std::span<const core::ClaimId> along) const;
    /// Starts `explain`'s window at this command, titled `what` (M2.121).
    void explain_as(std::string what);
    /// A Step the user typed at this console, authorised with their own approval for it only.
    std::expected<core::Authorized<core::StepSpec>, core::Denial> typed_step(core::StepId id, const char* what,
                                                                             const core::Effect& effect);
    /// `reviews`: sweeps the reviews at the shell's clock and lists the inbox, numbered (M2.100).
    std::string reviews();
    /// `keep <n>`: dismisses item n of the last `reviews` listing. Refused when the clock moved
    /// since that listing (M2.104): the user decided on what was true then, so they list again.
    std::string keep(std::size_t n);
    /// `kept`: sweeps the reviews and lists, numbered, what the user kept or snoozed (M2.116).
    std::string kept();
    /// `reconsider <n>`: takes back the keep or snooze of item n of the last `kept` listing
    /// (ReviewInbox::reconsider); the next `reviews` suggests it again if still unused. Refused,
    /// like `keep`, when the clock moved since that listing.
    std::string reconsider(std::size_t n);
    /// `snooze <n> <ticks>`: dismisses item n of the last `reviews` listing until `ticks` from now
    /// (ReviewInbox::snooze, M2.112). Same freshness rule as `keep`.
    std::string snooze(std::size_t n, core::Instant ticks);
    /// `drop <n>`: shows the Plan that acts on item n of the last `reviews` listing
    /// (ReviewInbox::propose) and waits for approve or cancel. Same freshness rule as `keep`.
    std::string drop(std::size_t n);
    /// Why item n of the last listing cannot be acted on now, or nullopt if it can: the clock
    /// moved, or, swept again now, exactly that suggestion no longer stands.
    std::optional<std::string> stale_item(std::size_t n);
    /// Sweeps the three reviews at the shell's clock.
    void sweep_reviews();
    /// Records a typed intent into the user's Memory space (an authorized memory.record).
    bool remember(const core::Claim& intent);
    /// The view a Judge sees for one intent: assembled by the Context service from Memory.
    std::optional<core::ContextView> view_of(core::ClaimId intent, core::GoalId goal);
    /// The user's destination Claim for an intent in intents_ (record_destination), or nullptr.
    const core::Claim* destination_of(core::ClaimId intent) const;

    /// A `drop` waiting for approve or cancel (M2.106a).
    struct PendingDrop {
        sim::ReviewInbox::Item item;
        core::GoalId goal;
        core::StepId first;
        core::ClaimId record;              ///< The record it forgets (Retention only).
        std::vector<core::ClaimId> along;  ///< The records citing it, forgotten with it, as shown.
        core::Digest shown;                ///< Digest of the Plan the user was shown.
    };
    /// `approve` for a waiting drop: proposes the item again, runs it only if it is still the
    /// Plan the user was shown, each Step with the user's own approval.
    std::string approve_drop(const PendingDrop& d);

    /// A `forget <claim>` waiting for approve or cancel (M2.122).
    struct PendingForget {
        core::ClaimId record;
        std::vector<core::ClaimId> along;  ///< The records citing it, forgotten with it, as shown.
        core::StepId step;
        std::vector<core::ClaimId> copies;  ///< Believed promoted copies, retracted first, as shown (M2.138).
    };
    /// `forget <claim>`: shows what forgetting one of the user's records takes with it and waits
    /// for approve or cancel. Nothing is forgotten until then.
    std::string forget(core::ClaimId record);
    /// A `close <scope>` waiting for approve or cancel (M2.123).
    struct PendingClose {
        core::ObjectId scope;
        core::GoalId goal;
        core::StepId first;
        core::Digest shown;  ///< Digest of the close_tree_plan the user was shown.
    };
    /// An `unshare all <principal>` waiting for approve or cancel (M2.147).
    struct PendingUnshareAll {
        core::PrincipalId with;
        core::GoalId goal;
        core::StepId first;
        core::Digest shown;  ///< Digest of the unshare_all_plan the user was shown.
        /// Set when the user shares or unshares with `with` while this waits: a regrant of the
        /// same record keeps the plan's digest but is a new grant, never the one approved.
        bool changed{false};
    };
    /// Marks a waiting `unshare all` for `with` as changed (review of #712).
    void grants_changed(core::PrincipalId with);
    /// `unshare all <principal>`: shows every grant to `with` as unshare Steps and waits.
    std::string unshare_all(core::PrincipalId with);
    /// `records` (M2.148): the user's Memory records without content (memory.list), not a recall.
    /// The user's own last recall of each of their records (M2.170, M2.175).
    [[nodiscard]] std::map<core::ClaimId, std::optional<core::Instant>> last_recalls() const;
    /// M2.153: one kind; M2.174: `by_use` sorts least recently recalled first.
    std::string records(const std::optional<std::string>& kind = std::nullopt, bool by_use = false,
                        std::optional<core::Instant> since = std::nullopt, bool only_shared = false,
                        bool by_size = false, std::optional<core::Instant> expiring_before = std::nullopt) const;
    /// `remember <text>` (M2.152): records a user-asserted note in Memory through a typed Step.
    /// M2.159: any kind; M2.180: `until` ends the note's validity, and Memory erases it then.
    std::string remember_text(const std::string& text, const std::string& kind = "note",
                              std::optional<core::Instant> until = std::nullopt);
    std::uint64_t next_remember_{0};
    /// `usage` (M2.151): memory bytes against the quota, each scope's Claims against its limit.
    std::string usage() const;
    /// `recall <claim>` (M2.149): one of the user's records, read as a use (memory.recall).
    std::string recall(core::ClaimId record) const;
    /// `find <word>` (M2.155): the user's records whose content mentions `word`, as a recall.
    /// `find <word> in <scope>` (M2.221): the same, but only that scope's notes.
    /// `find <word> under <scope>` (M2.225): that scope's notes and those of every scope below it.
    /// `find <word> in memory` (M2.230): the memory records only.
    std::string find_word(const std::string& word, std::optional<core::ObjectId> in = std::nullopt, bool under = false,
                          bool memory_only = false, const std::optional<std::string>& kind = std::nullopt,
                          std::optional<core::Instant> since = std::nullopt) const;
    /// `export` (M2.156): memory.export as a typed Step, printed record by record.
    /// `export <kind>` (M2.223) prints only the records of that kind.
    std::string export_memory(std::optional<core::Instant> since = std::nullopt,
                              std::optional<std::string> kind = std::nullopt);
    /// `kinds` (M2.157): the kinds the user's records use, with counts and declared rules.
    /// `kinds since <tick>` (M2.228) counts only the records recorded at or after it.
    [[nodiscard]] std::string records_by_age(const std::optional<std::string>& kind = std::nullopt,
                                             std::optional<core::Instant> since = std::nullopt) const;
    [[nodiscard]] std::string kinds_by_age(std::optional<core::Instant> since = std::nullopt) const;
    [[nodiscard]] std::string kind_age(const std::string& kind) const;
    [[nodiscard]] std::string kind_size(const std::string& kind, core::Instant since = 0) const;
    [[nodiscard]] std::string kinds_empty(std::optional<core::Instant> since = std::nullopt, bool by_age = false) const;
    std::string kinds(bool by_size = false, bool by_use = false,
                      std::optional<core::Instant> since = std::nullopt) const;
    /// `declare <kind> ...` (M2.158): memory.declare_kind as a typed Step ("intent" too, the first time).
    std::string declare(const std::string& kind, const services::MemoryKind& rules);
    std::uint64_t next_declare_{0};
    std::set<std::string> declared_kinds_;  ///< Kinds `declare` declared in the user's space (review of #723).
    std::map<std::string, core::Instant> declared_at_;  ///< When `declare` first declared each kind (M2.304).
    std::uint64_t next_export_{0};
    /// `approve` for it: re-plans, checks the digest, runs it through UnshareAllRunner.
    std::string approve_unshare_all(const PendingUnshareAll& u);
    std::uint64_t next_unshare_all_{0};
    /// `close <scope>`: shows the close of a scope tree (close_tree_plan) and waits for approve.
    std::string close(core::ObjectId scope);
    /// Runs a scope tree's close through CloseTreeRunner, each Step with the user's approval.
    std::string run_close(core::ObjectId scope, core::GoalId goal, core::StepId first, core::ClaimId retractions);
    /// `approve` for a waiting forget: runs it only if the cascade is still what was shown.
    std::string approve_forget(const PendingForget& f);
    /// Why a waiting forget no longer stands as shown (cascade or copies changed), or nullopt.
    [[nodiscard]] std::optional<std::string> forget_changed(const PendingForget& f) const;
    /// Retracts `f`'s copies, then forgets its record, appending what it did to `out`; nullopt
    /// once forgotten, else why it stopped.
    std::optional<std::string> run_forget(const PendingForget& f, std::string& out);
    /// A `forget all <kind>` waiting for approve or cancel (M2.164): one forget per record of the
    /// kind that no other one's cascade takes, as shown.
    struct PendingForgetAll {
        std::string kind;
        std::vector<PendingForget> items;
        std::optional<core::Instant> since = std::nullopt;  ///< `forget since` (M2.212) instead of a kind.
    };
    /// The forgets `forget all <kind>` would run now, steps unset.
    std::vector<PendingForget> forget_all_items(const std::string& kind,
                                                std::optional<core::Instant> since = std::nullopt);
    /// `forget all <kind>`: shows every forget and retraction it takes, and waits.
    std::string forget_all(const std::string& kind, std::optional<core::Instant> since = std::nullopt);
    /// `approve` for it: runs it only if the same forgets would run now.
    std::string approve_forget_all(const PendingForgetAll& a);
    /// The believed Knowledge copies promoted from `record` or any of `along`, ascending (M2.138).
    std::vector<core::ClaimId> promoted_copies(core::ClaimId record, std::span<const core::ClaimId> along) const;
    /// Retracts one Knowledge Claim through a typed Step; nullopt once done, else why not.
    std::optional<std::string> retract_typed(core::ClaimId claim, core::ObjectId scope);
    /// The records citing `record` in the user's space, transitively, ascending; nullopt if the
    /// space holds no such record.
    std::optional<std::vector<core::ClaimId>> cascade_of(core::ClaimId record) const;

    struct Pending {
        core::Goal goal;
        core::ClaimId intent;  ///< In intents_.
        core::Digest shown;    ///< Digest of the plan the user was shown and is approving.
        /// The goal's own audit records before it waited, [explain_from, explain_to), and what
        /// the model proposed: `approve` restores them if a typed command moved explain meanwhile.
        std::size_t explain_from{0};
        std::size_t explain_to{0};
        std::string proposal;
    };

    sim::ObjectStore store_;
    sim::Outbox outbox_;
    core::AuditLog log_;
    core::ContractRegistry contracts_ = registry();
    core::CapTable table_;
    core::Governor governor_{core::Policy{}, contracts_, table_, log_};
    services::KnowledgeService knowledge_{governor_, table_};
    // TODO(roadmap M9.1b): on the kernel console the secret comes from boot entropy.
    services::MemoryService memory_{log_, governor_, table_, core::Sha256::hash("aios.shell.memory-secret")};
    services::ContextService context_{knowledge_, memory_};
    sim::Executor executor_{store_, outbox_, governor_};
    core::CapSet caps_;
    planning::RuleTable rules_;
    /// The shell's judges (M5.41). Active versions change only through the Governor.
    nn::GovernedModelRegistry<std::string> models_{kModelsObject, store_.content()};
    std::uint64_t next_activation_{0};
    /// One candidate's answer that differed from the active model's, for `shadow` (M5.44b). The
    /// candidate's answer is only ever listed here, never suggested or run.
    struct ShadowDisagreement {
        std::string prefix;
        nn::ModelInfo active;
        std::string active_text;
        nn::ModelInfo candidate;
        std::string candidate_text;  ///< "(no answer)" when the candidate refused
    };
    std::vector<ShadowDisagreement> shadow_log_;
    /// The one thing waiting for approve or cancel (M2.125): a goal, drop, forget or close. Every
    /// command that would start another checks here, through refuse_if_waiting.
    using Waiting = std::variant<std::monostate, Pending, PendingDrop, PendingForget, PendingClose, PendingUnshareAll,
                                 PendingForgetAll>;
    Waiting waiting_;
    /// The refusal for a command that would start something while anything waits; nullopt if none.
    [[nodiscard]] std::optional<std::string> refuse_if_waiting() const;
    std::uint64_t next_close_{0};
    std::uint64_t next_forget_{0};
    std::uint64_t next_drop_{0};
    std::uint64_t next_share_{0};
    std::uint64_t next_scope_{0};
    /// Each scope's current name and the "scope.name" Claim that holds it there (M2.124, M2.126).
    struct ScopeName {
        std::string name;  ///< Empty once a rename retracted the old name but the new one was refused.
        core::ClaimId claim;
    };
    std::map<core::ObjectId, ScopeName> scope_names_;
    std::uint64_t next_rename_{0};
    std::uint64_t next_retract_{0};
    std::uint64_t next_restore_{0};
    std::uint64_t next_promote_{0};
    /// Each promoted copy and the Memory record it came from (M2.135).
    std::map<core::ClaimId, core::ClaimId> promoted_;
    std::uint64_t next_note_{0};
    /// The reading `say` proposed, waiting for the user's yes or no.
    std::optional<std::variant<planning::Confirmation, planning::GoalCommand>> awaiting_;
    std::uint64_t next_goal_{1};
    core::IntentLog intents_;      ///< Every intent typed here, as UserAsserted Claims (M4.1).
    core::Instant now_{0};         ///< Logical clock: one tick per intent.
    std::size_t explain_from_{0};  ///< First audit record of the last goal.
    /// Each typed command, in order (M2.136): when, what, and its first audit record. Its
    /// decisions run up to the next entry's first record; goals add entries with an empty `what`
    /// so their decisions are never counted as a typed command's.
    struct Typed {
        core::Instant at;
        std::string what;
        std::size_t audit_from;
    };
    std::vector<Typed> typed_;
    std::size_t typed_dropped_{0};          ///< Named entries let go from the front of typed_ (M2.142).
    std::size_t typed_dropped_refused_{0};  ///< Of those, the ones the Governor refused in part (M2.235).
    std::map<std::string, std::size_t, std::less<>> typed_dropped_by_command_;  ///< Of those, per command (M2.466).
    std::map<std::string, std::size_t, std::less<>>
        typed_dropped_refused_by_command_;                ///< Refused, per command (M2.468).
    std::optional<core::Instant> typed_dropped_last_at_;  ///< Tick of the latest command let go (M2.483).
    void push_typed(Typed entry);
    /// The typed command whose range holds `step`'s audit record, if a named one does (M2.191).
    [[nodiscard]] std::optional<Typed> typed_for_step(core::StepId step) const;
    /// Earlier audit ranges of the last goal, shown before [explain_from_, end): a goal approved
    /// after typed commands ran while it waited skips their records.
    std::vector<std::pair<std::size_t, std::size_t>> explain_before_;
    /// Why each Claim was in the last goal's context view (M2.14b).
    std::vector<services::ContextReason> last_context_;
    /// What the model proposed for the last goal and that the user confirmed it (M5.37); empty for `do`.
    std::string last_proposal_;
    /// The review sweeps (M2.96-M2.100), made once caps_ is filled. `reviews` sweeps them at the
    /// shell's own clock, so their queue never runs.
    sim::EventQueue review_queue_;
    std::unique_ptr<sim::ShareReviewSweep> share_review_;
    std::unique_ptr<sim::ScopeReview> scope_review_;
    std::unique_ptr<sim::RetentionReview> retention_review_;
    std::unique_ptr<sim::ReviewInbox> inbox_;
    std::vector<sim::ReviewInbox::Item> last_reviews_;  ///< What `keep <n>` numbers.
    core::Instant reviewed_at_{0};                      ///< The clock when `last_reviews_` was listed.
    std::vector<sim::ReviewInbox::Item> last_kept_;     ///< What `reconsider <n>` numbers (M2.116).
    core::Instant kept_at_{0};                          ///< The clock when `last_kept_` was listed.
    bool done_{false};
};

}  // namespace aios::shell
