# AIOS roadmap

Each milestone maps to one or more layers of the architecture below. Each checkbox is
**one small, test-first pull request** (aim for under ~400 changed lines). Work proceeds top to
bottom; the daily automation takes the first unchecked item (see [CLAUDE.md](../CLAUDE.md)).

```
Human Interaction            -> M9
Intent System                -> M4
Intelligence Services        -> M2 (Knowledge Engine, Cognitive Memory), M5 (Reasoning, Model
                                Manager, Learning, Prediction), M8 (Agent Manager, AI Scheduler)
Policy & Validation Layer    -> M1
System Services              -> M3 (Object Store, Transactions, Event System), M7 (Drivers,
                                Runtime, Device Discovery), M10 (Network, Graphics)
Deterministic Microkernel    -> M6
Hardware Abstraction Layer   -> M6, M7
CPU | GPU | NPU | RAM | ...  -> M6 (CPU, RAM), M10 (GPU, NPU)
```

## Workstreams

Several agents work in parallel. Each takes items only from its own milestones, so nobody
duplicates work. The scheduled run takes items only from the **core** workstream.

| Workstream | Milestones |
| --- | --- |
| core (roadmap file, shared core types, governance, goals, agents, shell) | M1, M3, M4, M7 (except M7.2, M7.3), M8, M9, M10 |
| knowledge, memory and context services | M2 |
| native tensor and inference engine | M5 |
| x86-64 microkernel | M6, M7.2, M7.3 |

A workstream that needs a change to a shared core type (`core/include/aios/core/`) opens a
small PR for it alone, so other workstreams can rebase onto it quickly.

The design source of truth is the Phase Zero doc (see [docs/phase-zero.md](phase-zero.md)).
Decisions recorded there on 2026-12-12 are binding for this roadmap:
exceptions and RTTI stay on everywhere; Knowledge, Memory and Context are three services sharing
the Claim format; "capability" means authority only and service descriptors are `ServiceContract`s;
principle order is kernel integrity > audit integrity > user control (audit can never be disabled);
replay is bit-exact across backends.

**v0.1 target** (from the vision): x86-64, serial console, one small native classifier, one
system agent. That is M1 to M4, the M5 items marked (v0.1), M6 up to the QEMU serial test, and M9.1.

## M0. Scaffold

- [x] M0.1 CMake presets, C++23 core types, deterministic simulator, doctest, CI, Docker, kernel stub
- [x] M0.2 Experiments E1 (authority), E3 (replay hash), E4 (rollback), E5 (injection) in the simulator

## M1. Governance core (Policy & Validation layer)

- [x] M1.1 `ServiceContract`: EffectClass, `ArgSpec` (sink flag, max_taint label), reversibility floor, required rights, cost_bound, optional inverse. Replace `contract_floor(Operation)`. MCP-style external tools default to External, Irreversible, all-sink
- [x] M1.2 Governor rules 1 to 6 from the design doc's interface specs, each with its own failing test first
- [x] M1.3 In-house SHA-256 (test vectors from FIPS 180-4) replacing FNV-1a in the audit chain
- [x] M1.4 `AuditRecord` schema: argument and effect hashes instead of content, every denial logged, Governor fails closed when the log cannot be written (injectable failing sink in tests)
- [x] M1.5a Fixed-capacity `CapSet` (no heap, constexpr), counting-allocator test harness
- [x] M1.5b Denying, auditing and revalidating allocate nothing: inline `FixedText` denial details, no scratch storage in the decision path, audit records built in place in reserved room (allowing allocates only the Step's private copy)
- [ ] M1.5c Fixed-size `ContractId` and an inline, fixed-capacity `StepSpec`, so allowing a Step and authorising a Plan allocate nothing
  - [x] M1.5c1 Fixed-size, inline `ContractId` (refused, never truncated, when too long), so audit records and Effects carry it without the heap
  - [ ] M1.5c2 Inline, fixed-capacity `StepSpec` (name, effects, payload digests), so authorising a Step or a Plan allocates nothing
    - [x] M1.5c2a Inline, fixed-size `StepName` (refused, never truncated, when too long; the rule planner refuses an over-long verb)
    - [ ] M1.5c2b Fixed-size effect payload: an Effect carries a `ContentRef` (SHA-256 and size), the content lives in a `ContentStore`, so an `Effect` is trivially copyable and object size is not capped (decision in docs/phase-zero.md)
      - [x] M1.5c2b1 `ContentRef` and a content-addressed, deduplicated `ContentStore` (core)
      - [x] M1.5c2b2 `Effect::payload` becomes a `ContentRef`; the executor and object store fetch content from the `ContentStore` and refuse a missing reference; audit `args` is the reference's digest (same value as today)
      - [ ] M1.5c2b3 Services (Knowledge, Memory, tunables, shell) put content before proposing; reference counts, forgetting drops content, per-principal quotas
        - [x] M1.5c2b3a `ContentStore` reference counts: every `put` is a hold, `release` drops (zeroes and frees) the bytes with the last hold, `bytes()` in use
        - [ ] M1.5c2b3b Services and the shell put the payloads they propose into the `ContentStore` and release them when the effect is applied, refused or forgotten (Memory forget drops content)
        - [ ] M1.5c2b3c Per-principal content quotas: a put over the principal's byte quota is refused before anything is proposed
    - [x] M1.5c2c Fixed-capacity, inline `EffectSet` (a Step with too many effects is refused), so authorising a Step or a Plan allocates nothing
      - [x] M1.5c2c1 Inline `EffectSet` of at most 16 effects (refused, never truncated), so a `StepSpec` is trivially copyable and authorising a Step allocates nothing
      - [x] M1.5c2c2 The Governor checks a Plan's Steps in place, without a flattened copy of every effect or owner list (a Plan's denial allocates only its shape check, an authorisation adds only the private copy)
      - [x] M1.5c2c3 The Plan shape check (distinct ids, edges in range, no cycle) allocates nothing: `well_formed` over at most `kMaxPlanSteps` (64) Steps, larger Plans denied, so authorising a Plan allocates only its private copy
- [x] M1.5d Audit log keeps a bounded in-memory window over the sink, which holds the whole chain (preallocated ring; verify reads back from the sink)
- [x] M1.6 Delegation chains and revocation: every `Cap` traces to a user or the boot root; revoking a parent revokes children
- [ ] M1.7 Signed `UserApproval` and signed `Policy` changes (user principal keys; agents may only draft a Policy as a Proposal)
  - [x] M1.7a In-house SHA-512 (FIPS 180-4 vectors), the hash Ed25519 needs
  - [x] M1.7b In-house Ed25519 sign and verify (RFC 8032 vectors), constant-time, no heap; the Governor holds only user public keys, so it cannot mint an approval itself
  - [ ] M1.7c `UserApproval` carries an Ed25519 signature over the Step (or Plan) digest by a registered user principal key; the Governor denies and audits an approval with a bad or unknown signature
  - [ ] M1.7d Policy changes take effect only with a user signature over the new Policy's digest; agents may only draft a Policy as a `Proposal<Policy>`
- [x] M1.8 CapTable slot reclamation: reuse revoked slots with a generation counter so stale handles stay dead
- [x] M1.9 `Governor::check(Proposal<Plan>, CapSet, Budget)`: whole-Plan preflight through the same path as `authorize` (well-formedness, rules 5, 1, 6; no approval rules), returns nothing executable, a pass audited as `Verdict::Prechecked` and denials as usual, allocation-free (for the M2 `PlanRunner`, M2.72c)

## M2. Knowledge, Memory and Context services (Intelligence Services: Knowledge Engine, Cognitive Memory)

- [x] M2.1 Append-only bitemporal Claim log with as-of queries (valid time and record time) and supersession
- [x] M2.2 Knowledge service: shared by capability; `knowledge.promote` is the only way a `ModelInferred` Claim enters
- [x] M2.3 Memory service: one owning principal per record, retention policy, not shared by default; `memory.forget` leaves an audit tombstone
- [x] M2.3b Per-record tombstone salt, erased with the content, so a forgotten short content cannot be confirmed by hashing guesses; deterministic from a service secret for replay
- [x] M2.4 Memory-to-Knowledge promotion as a Governor-checked Step
- [x] M2.5a Context service: `context.assemble` builds a budgeted, capability-filtered view (ranked by relevance tags, then recency), charges bytes and tokens to the Goal; `context.release` and release at Step end
- [x] M2.5b Provenance stamp: `ContextView::assembled()` and `view_id()`, set only through an `AssemblyKey` passkey that only the Context service can create (hand-built views stay for Judge unit tests)
- [x] M2.5c `context.assemble` is the only path into a Judge that is acted on: `sim::run_goal` (and so `run_as_agent`) refuses unassembled views; the shell, E2 and agent-run tests go through `context.assemble`
- [x] M2.6 Label propagation end to end; rerun E5 through `context.assemble` with an injected document
- [x] M2.7 `Embedder` interface (hashing stub until M5 supplies a learned one) and an exact, rebuildable vector index over Claims with deterministic ranking
- [x] M2.8 Semantic retrieval: `knowledge.query` by meaning (scope- and as-of-filtered) and similarity ranking in `context.assemble`
- [x] M2.9 Semantic object store: content-addressed objects found by meaning through Claims about them (with M3.1)
- [x] M2.10a Knowledge review fixes: reads only through capability-checked `find` (no public log), assert cannot supersede, a retraction keeps its target's taint, a promotion authorization binds the new Claim id, a failed index add is rebuilt on the next semantic query
- [x] M2.10b Memory review fixes: non-copyable service, retired Claim ids never reused, no write after the audit log is exhausted, tombstone actor matches the Governor's, zero TTL never expires future records, retention tombstones keep claim id and owner
- [x] M2.10c Context and vector review fixes: `ContextService::run` judges an owned snapshot (a Judge that releases its view cannot cause a use-after-free); `cosine` safe at extreme magnitudes
- [x] M2.11 Memory retention on the clock: `MemoryService::next_expiry()` and a `sim::RetentionSweeper` that sweeps at each deadline on the virtual clock (no polling) and stops, failed closed, when a tombstone cannot be written
- [x] M2.12 Knowledge contradictions: a predicate declared single-valued refuses an assert or promote that gives a subject another value over an overlapping valid interval in the same scope, naming the conflicting Claim; the caller retracts first, and as-of history is unchanged
- [x] M2.13 "What do you remember about me": `memory.list` gives the owner every record in their space (id, kind, recorded time, retention deadline, who it is shared with) and no content, so the user can review and forget; records others shared to them are not listed
- [x] M2.15a `TokenTableEmbedder`: an `Embedder` from the native engine's BPE tokenizer and a learned [vocab, dim] token table, averaged in token order (bit-exact), with a model hash over merges and weight bits
- [x] M2.15b The vector index records its embedder's model hash and rebuilds from the Claim log when Knowledge is given a different model, without losing a Claim
- [x] M2.16 Context charges real token counts: with the reading model's BPE tokenizer, `assemble` counts each Claim's tokens instead of estimating
- [x] M2.17 Conjunctive Knowledge queries: subjects that match every one of several patterns in a scope, as of a time (first step towards graph patterns)
- [x] M2.18 Knowledge scopes as objects: creating a scope mints its root capability for the creator; delegation uses the "scope" right
- [x] M2.19a Memory inferences cite their episodes: memory.record refuses a model-inferred Claim unless it cites live records of the space's own owner, and stores it with their joined label plus untrusted
- [x] M2.19b Memory consolidation: an L0 Judge proposes a preference from repeated episodes in an assembled view; it is recorded only through a Governor-checked memory.record that cites the episodes
- [ ] M2.20 Durable services: Knowledge and Memory snapshot to the object store and reload bit-for-bit (with M3.6 encoding), forgotten content never written
- [x] M2.21 Single-use writes: each effect of an `Authorized` Step commits at most once in Knowledge and Memory (per-effect ledger keyed by audit id, so a multi-effect Step still applies each effect), so a copied `Authorized` cannot commit twice
- [x] M2.22 Writes report `AuditUnavailable` (not `MissingCapability`) when revalidation fails because the audit log is exhausted
- [x] M2.23 Knowledge path queries: objects reachable through a chain of predicates (Claim objects that are `@<id>` references) in a scope, as of a time
- [x] M2.24 Consolidation sweep: the simulator runs the ConsolidationJudge over each space's episodes on a schedule and records each new preference once (never twice for the same evidence)
- [x] M2.25 `knowledge.list_scopes`: the scopes a caller can read, with the parent each was created under
- [x] M2.26 Forgetting cascades to inferences: when an episode is forgotten, preferences citing it are forgotten too (each with its own tombstone), so nothing derived outlives its evidence
- [x] M2.27 Single-valued predicates are declared per scope by `knowledge.declare_single_valued` under Write on the scope (host-wide declarations remain for system predicates)
- [x] M2.28 Context along a path: a ContextQuery can name a start object and predicate path; the view holds the Claims on that path (M2.23) within budget
- [x] M2.29 Memory recall by meaning: the owner's records ranked by embedding similarity, never records of another principal
- [x] M2.30 Consolidation sweeps every open memory space, each with the capabilities its own owner delegated
- [x] M2.31 Path context ranks by hop: Claims nearer the path's start rank before farther ones (after relevance tags), so a tight budget keeps the first hops
- [x] M2.32 Retraction reaches inferences in Knowledge: a promoted inference keeps its source's evidence, `knowledge.dependents` lists believed Claims citing a Claim, and retract refuses (`DependentsLive`) until they are retracted, each its own audited effect, so nothing derived outlives its evidence
- [x] M2.33 `memory.export`: the owner reads every live record of their space with provenance, as one audited read, for portability
- [x] M2.34 Views end with their Goal: when a Goal completes, fails or is cancelled, every context view it assembled is released (`ContextService::end_goal`; `sim::run_goal_in_context` and `sim::release_if_ended`)
- [x] M2.35 `memory.import`: an owner records an exported bundle (M2.33) into their space, each record re-checked (citations, labels) and authorised like memory.record
- [x] M2.36 `knowledge.why`: the evidence chain of a Claim back to its sources (promotions, citations), each link read under the caller's capabilities
- [x] M2.37 Memory quotas: `open_space` takes a byte quota; `memory.record` refuses with `QuotaExceeded` past it; `memory.list` shows each record's bytes and `usage` the total
- [x] M2.38 Time-limited sharing: `memory.share` takes an optional end time (part of the authorised payload); the shared record stops being visible then, `memory.list` shows each grant's end, and retention sweeps (`expire`, `next_expiry`) drop the grant
- [x] M2.39 Context top-k by meaning: a ContextQuery can cap each Memory space to its `k` records most similar to `semantic_text` (M2.29) before ranking (`memory_top_k`; without text, the k newest)
- [x] M2.40 Closing a Knowledge scope: `knowledge.close_scope` retracts every Claim in it (each audited) and revokes the scope's root, refused while Claims elsewhere cite its Claims (`knowledge.close_scope`: the Step carries one knowledge.retract effect per believed Claim; Irreversible, so the user approves)
- [x] M2.41 Closing a Memory space: `memory.close_space` forgets every record of the space (each tombstoned), revokes nothing it did not mint, and refuses new records; Irreversible, user-approved
- [x] M2.42 View digests: `assemble` records a digest of the chosen Claim ids, versions and costs in the audit, so a replay can check it rebuilt the same view
- [x] M2.43 Knowledge scope quotas: `create_scope` takes an optional Claim limit; assert and promote refuse with `QuotaExceeded` past it; `list_scopes` shows the count
- [x] M2.44 Paged recall: `memory.recall` takes a limit and a cursor (recorded time, id) so large spaces are read in deterministic pages
- [x] M2.45 `knowledge.export_scope` / `knowledge.import_scope`: a scope's believed Claims with provenance as one audited read, and re-asserted elsewhere with citations checked (as M2.33/M2.35 do for Memory)
- [x] M2.46 Replay check for views: `ContextService::verify(view_record, query)` re-assembles a query and reports whether its digest matches the audited one (M2.42), without making a view
- [x] M2.47 Promoted-from index: `knowledge.promoted_from(memory_id)` lists the Knowledge Claims promoted from a Memory record, readable under the caller's capabilities
- [x] M2.48 Forgetting reaches Knowledge: when a Memory record is forgotten, a sim sweep proposes retracting the Claims promoted from it (M2.47); the user approves each retraction
- [x] M2.49 Re-parenting a scope: `knowledge.move_scope` moves a scope under another parent, needing Delegate on the scope and Create on the new parent; list_scopes shows the new parent
- [x] M2.50 Memory record kinds: `declare_kind` sets a kind's byte cap and allowed predicates; record refuses a record of an undeclared kind once any kind is declared
- [x] M2.51 Per-space record kinds: `memory.declare_kind` is a Governor-authorised Step (Write on the space), so each owner sets the kinds of their own space; the global `declare_kind` goes
- [x] M2.52 Context by kind: `ContextQuery::memory_kinds` limits recalled Memory records to the given kinds before ranking
- [x] M2.53 Scope trees: `list_scopes(caps, under)` lists the readable descendants of a scope in tree order
- [x] M2.54 Leaves first: `ForgetPropagation` also proposes retracting believed Claims derived from a promotion it proposes to retract, ordered so each retraction is proposed before the Claims it depends on
- [x] M2.55 Paged shared recall: a grantee pages through their own and shared records (M2.38) with one `recall_page` cursor, a share that ends between pages just drops out, and `recall_page` takes the same `kinds` filter as `recall`
- [x] M2.56 One approval for a cascade: `ForgetPropagation::approve_all(source, UserApproval)` retracts every pending proposal of one forgotten record in one Step (up to the EffectSet cap), leaves first
- [x] M2.57 Child scopes block closing: `knowledge.close_scope` refuses a scope that still has child scopes (`ScopeHasChildren`); move or close them first
- [x] M2.58 Shared with me: `MemoryService::shared_into(caps, space)` lists the records other principals share into a space, with owner and end time, without content
- [x] M2.59 Stale views: `ContextService::stale(caps, view)` lists the view's sources that are no longer believed (Knowledge) or no longer live (Memory)
- [x] M2.60 Propagation history: `ForgetPropagation::history()` records each proposal's outcome (approved, declined, refused) and time, so the user can review what forgetting removed
- [x] M2.61 Refresh a stale view: `ContextService::refresh(caps, view, query)` assembles a new view for the same Goal and Step only when `stale` is non-empty, releases the old one, and audits the new digest
- [x] M2.62 Reconsider a decline: `ForgetPropagation::declined()` lists kept Claims and `reconsider(target)` lets the next sweep propose it again; both appear in `history`
- [x] M2.63 Export keeps shares: `memory.export` lists each record's live grants (grantee, end) and `memory.import` restores them only under a memory.share effect per grant
- [x] M2.64 Close a scope tree: `knowledge::close_tree_plan(caps, scope)` proposes a Plan of close_scope Steps, children before parents, refused if the tree needs more than kMaxPlanSteps
- [x] M2.65 Retraction reasons: a retraction Claim records why (user, forgotten source, closed scope) and `knowledge.why` shows it for a retracted Claim
- [x] M2.66 `knowledge.retractions(caps, scope, since)`: the Claims retracted in a scope since a time, with their retraction and reason, so the user can review what was removed
- [x] M2.67 ContextService::stale reports why each source went (Memory forgotten, Knowledge retraction reason), so refresh can tell the Goal what changed
- [x] M2.68 `sim::CloseTreeRunner`: runs a `close_tree_plan` Step by Step, one user approval each, stopping at the first refusal and reporting which planned scopes it has not closed (`pending_scopes`, the plan's remaining suffix, not live scope state)
- [x] M2.69 `knowledge.restore`: a Compensable Step (the default policy asks the user; only a policy or standing grant the user set can waive that, as for any Compensable contract), a new Claim restores a Claim retracted for reason User (never ScopeClosed or SourceForgotten), citing the retraction
- [x] M2.70 `memory.unshare_all(space, with)`: one Step drops every grant of a space to one principal (split into Steps of EffectSet::kCapacity), audited per record
- [x] M2.71 Memory keeps each record's content in the ContentStore under one hold (roadmap M1.5c2b3b3, handed to this track); forget, expiry and close_space release it, so forgotten content is zeroed
- [x] M2.72a `sim::PlanRunner`: runs any proposed Plan Step by Step in topological order, each Step proposed to the Governor with the Plan's label and, where the Governor needs one, the user's approval for exactly that Step, then handed to an apply callback; stops at the first refusal
- [x] M2.72b CloseTreeRunner runs on PlanRunner, and a `sim::UnshareAllRunner` runs `unshare_all_plan` through it
- [x] M2.72c PlanRunner preflights a Plan through a Governor static whole-Plan check that needs no approval (capabilities, contracts, shape, total cost), once core offers one
- [x] M2.73 Paged `knowledge.retractions` (cursor after (time, id)), like recall_page
- [x] M2.74 `ContextService::refresh_goal(caps, goal, query)`: refreshes every live view of one Goal, returning old -> new view ids, unchanged views kept
- [x] M2.75 `memory.share_history(caps, space)`: grants given and dropped (unshare, unshare_all, expiry) with times, so the owner can see who could read what and when
- [x] M2.76 `share_history` also lists grants dropped because their record was erased (forget, retention, close_space), with the tombstone's audit id; and keeps a bounded window per space
- [x] M2.77 Paged `memory.share_history` (cursor = position in the space's history), like recall_page
- [x] M2.78 `memory.shared_with(caps, space, with)`: the records of a space currently shared with one principal and their end times, what unshare_all_plan would drop
- [x] M2.79 `knowledge.retractions` filtered by reason kind (user, source forgotten, scope closed), so a review can show only what the system removed on its own
- [x] M2.80 Grant expiry on the simulator clock: RetentionSweeper already runs `expire` at `next_expiry()` (share end times included, M2.38); it now counts the grants it dropped (`dropped_grants`, from `MemoryService::expired_grants`), each an Expired event in share_history
- [x] M2.81 `context.stale_sources` names the audit record that made each source stale: the tombstone (MemoryService::tombstone_of) or the retracting Step's decision (RetractionNote::audit), so a Goal can show why its context changed
- [x] M2.82 `knowledge.retractions` for a scope tree: one call over a scope and its descendants, ordered as one list, needing Read on each scope listed
- [x] M2.83 Memory share notices: `shared_into` names the memory.share decision (audit id) that made each record visible to the grantee; its audit record's time is when
- [x] M2.84 Memory records when a grantee last recalled each shared record (per grant, on the simulator clock), so unused grants can be found; prerequisite for M2.86
- [x] M2.85 `memory.exposure(caps, space, now)`: per grantee, how many records they can see now and until when (one space per principal, so this is the "who can see my memory" view)
- [x] M2.86 sim::ShareReview: names the grantees of a space who have recalled nothing shared with them (M2.84) for a configured time, counting from when it first saw them; dropping their grants stays unshare_all_plan through UnshareAllRunner, approved per Step
- [x] M2.87 Memory records when each grant was made (the time of its memory.share audit record), so ShareReview can count from the grant instead of from first sight
- [x] M2.88 sim::ShareReview on the simulator clock: a periodic sweep over every open space, keeping its suggestions as a list the user can dismiss (like ForgetPropagation's pending/declined)
- [x] M2.89 Memory `recall_stats(caps, space)`: when the owner last recalled each of their own records, so retention review can keep records still in use
- [x] M2.90 Knowledge `scope_activity(caps, scope)`: last assert, last retraction and last read per scope, for the same "unused" review on Knowledge scopes
- [x] M2.91 sim::ScopeReview: a periodic sweep over the Knowledge scopes it can read (list_scopes), suggesting scopes with no assert and no read for an idle time (scope_activity), dismissable like ShareReviewSweep; closing stays close_tree_plan through CloseTreeRunner
- [x] M2.92 sim::RetentionReview: Memory records their owner has not recalled for an idle time (recall_stats), suggested for forgetting and dismissable; forgetting stays an approved memory.forget Step
- [x] M2.93 Memory `recall_stats_page(caps, space, limit, after)`: recall_stats in pages by record id, for large spaces
- [x] M2.94 The review sweeps (ShareReviewSweep, ScopeReview, RetentionReview) keep the user's dismissals across a restart: export and import their pending and dismissed lists
- [x] M2.95 Context notes which Knowledge scopes and Memory spaces each view read, so a scope's last read can be traced to the Goal that caused it
- [x] M2.96 sim::ReviewInbox: one list of the share, scope and retention reviews' suggestions, oldest first, with dismiss and reconsider routed back to the review that made each
- [x] M2.97 RetentionReview does not suggest a record that live records cite (forgetting it would cascade into them) unless every record citing it is idle too
- [x] M2.98 Knowledge `scope_activity_tree(caps, scope)`: the latest activity over a scope and the scopes under it it can read, so ScopeReview can suggest whole unused subtrees for close_tree_plan
- [x] M2.99 ScopeReview suggests a subtree once (its root) instead of each unused scope in it (uses M2.98)
- [x] M2.100 The simulator shell's `reviews` command lists the ReviewInbox and `keep <n>` dismisses a suggestion
- [x] M2.101 `share_history_page` reports `more`, like the retraction and recall-stats pages, so a zero-limit page is never mistaken for the last
- [x] M2.102 RetentionReview lists, with each suggestion, the records its forgetting would take along (the cascade), so the user sees them before approving
- [x] M2.103 sim::ReviewInbox::propose(item): the Proposal that acts on an item (unshare_all_plan, close_tree_plan, or a memory.forget Step); it only proposes, each Step is approved
- [x] M2.104 The shell's `reviews` sweeps before listing, and `keep <n>` refuses when the listing changed since it was shown (full Item match, as ReviewInbox::dismiss)
- [x] M2.105 One sim::Review<Idle> base for the three reviews' scheduling, dismissal and saved state, replacing the three copies
- [x] M2.106a The shell's `drop <n>` proposes the Plan for a memory record of the last `reviews` (ReviewInbox::propose), shows what it forgets, and runs it only on `approve`, re-proposed and digest-checked first
- [x] M2.106b `drop <n>` for idle grants and unused scopes, run through UnshareAllRunner and CloseTreeRunner one approved Step at a time
- [x] M2.107 A Retention item's proposal tells the user what the cascade takes (RetentionReview::takes) in the text the approval shows, so no record is forgotten unseen (done in the shell's `drop`, M2.106a, which also refuses if the cascade changed)
- [ ] M2.108 (deferred until services run concurrently, M3) Partial-review reporting: today each sweep lists and reads with the same capabilities in one single-threaded call sequence, so nothing can lapse mid-sweep; once services run concurrently, count what a sweep could not read and report a partial review
- [x] M2.109 Review::update matches by sorted lookup in O(n log n) instead of linear scans (Idle is totally ordered); a unit test bounds the comparisons of a 20k-item sweep
- [x] M2.110 ReviewInbox::snooze(item, until): a dismissal that lapses at a time (Review::snooze/snoozed_until), kept in the saved State
- [x] M2.111 Shell commands to share a memory record with a principal and to create a Knowledge scope, so idle grants and unused scopes can show up in `reviews` (prerequisite for M2.106b)
- [x] M2.112 Shell `snooze <n> <ticks>` (ReviewInbox::snooze) and `reviews` lists snoozed items with their end time
- [ ] M2.113 The shell records inferred memories (run the ConsolidationSweep over the user's intents, so records cite records), then `reviews` shows each record's cascade (RetentionReview::takes) inline before any `drop`; today the shell only records user-asserted intents, so no cascade can arise there
- [x] M2.114 ReviewInbox::propose prechecks the Plan with Governor::check, so a proposal the user cannot approve (missing capability, too large) is refused up front
- [x] M2.115 Per-sweep counts (suggested, kept, snoozed, lapsed) on each review, shown as the header of the shell's `reviews`
- [x] M2.116 Shell `kept` lists what the user kept or snoozed, and `reconsider <n>` takes a keep back (ReviewInbox::reconsider), so a keep is never permanent by accident
- [x] M2.117 Shell `note <scope> <text>` asserts a user Claim into a scope and `ask <scope>` queries it, so scope use (writes and reads) is something the user can do and `reviews` reflects it
- [ ] M2.118 A `drop` that stops part-way (a grant or scope refused mid-run) lists what is still shared or open (UnshareAllRunner::pending_records, CloseTreeRunner::pending_scopes) instead of a bare refusal
- [ ] M2.119 ReviewInbox::propose returns what each Step does (records unshared, scopes closed, Claims retracted) beside the Plan, so the shell shows it without asking the services a second time
- [x] M2.120 Shell `unshare <claim> <principal>` drops one grant as the user's own memory.unshare Step, and `shares` lists the user's grants with their grant times
- [x] M2.121 Shell `explain` covers share, unshare, scope and note (each sets the explain window as `drop` does), so every Step typed at the shell can be explained
- [x] M2.122 Shell `forget <claim>` forgets one of the user's records directly, showing what its cascade takes and running only on `approve`, not only through `reviews`
- [x] M2.123 Shell `close <scope>` closes a scope tree directly through CloseTreeRunner, shown first and run only on `approve`
- [x] M2.124 Shell `scopes` lists the user's Knowledge scopes with their names, Claim counts and last use (list_scopes, scope_activity)
- [x] M2.125 The shell keeps one waiting-for-approval state (a variant of goal, drop, forget and close) instead of four optionals, so every command checks one place
- [x] M2.126 Shell `rename <scope> <name>`: the scope's "scope.name" becomes single-valued per scope (declare_single_valued), so a rename retracts the old name Claim and asserts the new one, both as the user's typed Steps
- [x] M2.127 Shell `scopes` shows the scope tree (list_scopes under the root, indented by depth; `scope <name> under <scope>` nests one) and lists a closed scope as closed (close revokes its root, so Knowledge no longer lists it)
- [x] M2.128 Shell `audit <contract>` lists the audit records of one contract (seq, verdict, step, approved_by), read-only, beside the chain check `audit` already does
- [x] M2.129 Shell `why <claim>` shows a Knowledge Claim's chain (KnowledgeService::why: evidence, the Step that asserted it, and a retraction's reason), read-only
- [x] M2.130 Shell `retract <claim>` and `restore <claim>` (knowledge.retract / knowledge.restore, Compensable, so the user's approval is the typed command); restore is refused for a Claim retracted by a closed scope or a forgotten source, and a scope's name changes only by `rename`
- [x] M2.131 Shell `scopes` shows each scope's Claim limit beside its count when it has one, and `scope <name> limit <n>` creates a scope with one (create_scope's claim_limit, M2.43)
- [x] M2.132 Shell `note`, `ask`, `close`, `rename` and `scope ... under` take a scope's name as well as its id (looked up in the shell's names; a name two scopes share is refused, asking for the id)
- [ ] M2.133 (deferred: needs Knowledge Claims citing Knowledge Claims in the shell, e.g. derived Claims) Shell `retract` refused with DependentsLive lists every believed Claim citing the target (KnowledgeService::dependents), not just the first; promoted copies cite Memory records, which `forget` already guards
- [x] M2.134 Shell `scopes` marks a scope the ScopeReview would suggest as idle, so the listing and `reviews` agree
- [x] M2.135 Shell `promote <memory claim> <scope>` copies one of the user's Memory records into a scope (knowledge.promote; it cites the record), so shell Claims can cite evidence; `forget` and a Retention `drop` are refused while a promoted copy is believed, and `restore` of a copy whose record was forgotten is refused (KnowledgeService::scope_of gives a Claim's scope)
- [x] M2.136 Shell `history` also lists the typed commands that reached the Governor (share, scope, note, rename, retract, restore, promote, forget, close, drop) with their tick and the Governor's decisions on their Steps; goals mark their own audit ranges so their decisions are never attributed to a typed command
- [x] M2.137 Shell `help <command>` shows one command's usage, what it changes and which contracts it uses
- [x] M2.138 Shell `forget` with believed promoted copies offers one approval that retracts the copies first, then forgets (every Step shown in full, re-checked on approve), instead of only refusing
- [x] M2.139 Shell `scopes <scope>` lists one subtree only (list_scopes under that scope)
- [x] M2.140 Shell `ask <scope> <predicate>` lists only the believed Claims with that predicate (a Pattern on predicate)
- [x] M2.141 Shell `shares` shows each grant's last recall by the principal it was shared with (GrantEntry::last_recall), or "never recalled"
- [x] M2.142 Shell keeps its typed-command record bounded (the last N entries; history says how many earlier ones were dropped), so a long session's memory stays bounded
- [x] M2.143 Shell `shares <principal>` lists only the grants to that principal (MemoryService::shared_with), with the same grant and last-recall times as `shares`
- [x] M2.144 Shell `why <memory claim>` explains a Memory record: kind, the records it cites, the records citing it (recall_stats cited_by), and who it is shared with
- [x] M2.145 Shell `retractions <scope> [all]` lists the scope's retractions with their reasons (KnowledgeService::retractions, RetractionReason), newest first; the latest 10 unless `all`
- [x] M2.146 Shell `history <n>` shows only the last n typed commands (and says how many earlier ones there are)
- [x] M2.147 Shell `unshare all <principal>` offers one approval that ends every grant to that principal (unshare_all_plan via UnshareAllRunner), shown in full and re-checked on approve
- [x] M2.148 Shell `records` lists the user's Memory records (MemoryService::list): kind, record tick, expiry, how many principals each is shared with; listing is not recall
- [x] M2.149 Shell `recall <claim>` reads one of the user's records as a use (counts in recall_stats), so a record the user still wants leaves the Retention review on its own
- [x] M2.150 Shell `share <claim> <principal> until <tick>`: a grant with an end time (memory.share with until, M2.38); `shares` shows the end
- [x] M2.151 Shell `usage` shows the memory space's bytes against its quota (MemoryService::usage) and each scope's claims against its limit
- [x] M2.152 Shell `remember <text>` records a user-asserted Memory record of kind "note" through a typed Step, so the user can keep things without stating an intent
- [x] M2.153 Shell `records <kind>` lists only the user's records of that kind (e.g. `records note`)
- [x] M2.154 Shell `remember` refuses an exact duplicate of a believed note ("already remembered as claim#N") instead of recording it twice
- [x] M2.155 Shell `find <word>` lists the user's records whose content contains the word (a recall, so it counts as use; says so)
- [x] M2.156 Shell `export` runs memory.export as a typed Step and prints each record (id, kind, content, grants), so the user can take their memory with them
- [x] M2.157 Shell `kinds` lists the kinds the user's records use, with counts and the rules the space declares for each (MemoryService::kind), or "no declared rules"
- [x] M2.158 Shell `declare <kind> [max <bytes>] [predicates <p>...]` declares a memory kind in the user's space through a typed Step (memory.declare_kind), so `remember` and intents must fit it; `kinds` shows the rules
- [x] M2.159 Shell `remember <text> as <kind>` records a note of a declared kind, refused with the kind's rule when it does not fit (KindViolation / UndeclaredKind)
- [ ] M2.160 (deferred until the shell can read a file or multi-line input, M4) Shell `import` takes back what `export` printed (memory.import), one typed Step per record, refused as a whole if any line does not parse
- [x] M2.161 Shell `shared` lists what other principals share with the user (MemoryService::shared_into): owner, kind, record tick and end, without content
- [x] M2.162 Shell `audit <contract>` accepts a prefix (e.g. `audit memory.`) and lists every matching contract's records
- [x] M2.163 Shell `retractions <scope> tree` lists the retractions of the scope and every scope under it, closed ones too (retractions_tree), each with its scope
- [x] M2.164 Shell `forget all <kind>` offers one approval that forgets every record of that kind, the cascade and promoted copies shown in full, re-checked on approve
- [x] M2.165 Shell `why <claim>` explains a record shared with the user too: owner, kind, share end (shared_into), and its content only through a recall
- [x] M2.166 Shell `ask <scope> since <tick>` lists only the believed Claims recorded at or after that tick
- [x] M2.167 Shell `history` shows why a typed command's Step was denied (the DenialReason), not only the verdict
- [x] M2.168 Shell `scopes` marks a scope at its claim limit as "full", so the user sees it before a `note` is refused
- [x] M2.169 Shell `unshare all <principal>` shows each grant's last recall in its plan, so the user sees what is still in use before approving
- [x] M2.170 Shell `records` shows each record's last recall by the user (recall_stats) or "never recalled"
- [x] M2.171 Shell `note <scope> <text>` refuses an exact duplicate of a believed note in that scope ("already noted as claim#N")
- [x] M2.172 Shell `scope <name>` and `rename` refuse a name an open scope already has, so names stay unique among open scopes
- [x] M2.173 Shell `scopes by use` lists open scopes by last use, most recent first
- [x] M2.174 Shell `records by use` lists the user's records by their last recall, least recently used first, so stale ones stand out
- [x] M2.175 Shell `forget all <kind>` shows each record's last recall in its plan, as `unshare all` does (M2.169)
- [x] M2.176 Shell `note` says how much room a limited scope has left ("2 of 3 claims used")
- [x] M2.177 Shell `history <command>` shows only the entries of one typed command (e.g. `history share`)
- [x] M2.178 Shell `shares` says how many grants have ended but are not yet swept, instead of hiding them silently
- [x] M2.179 Shell `shares by use` lists live grants least recently recalled first, so unused grants stand out
- [x] M2.180 Shell `remember <text> until <tick>` keeps a note that expires at that tick (the Memory record's expiry)
- [x] M2.181 Shell `history since <tick>` lists only the typed commands from that tick on
- [x] M2.182 Shell `records <kind> by use` combines the kind filter with the by-use order
- [x] M2.183 Shell `scopes` shows how many claims each scope has retracted ("3 retracted"), from `knowledge.retractions`
- [x] M2.184 Shell `scopes by use` also shows each scope's claim count and limit, as `scopes` does
- [x] M2.185 Shell `why <claim>` for a note says which typed command wrote it and at which tick (from typed history)
- [x] M2.186 Shell `kinds` shows each kind's retention (expires after n ticks) when one is set
- [ ] M2.187 Shell `retention <kind> <ticks>` sets a kind's retention as the user's own Step (memory.set_retention through the Governor)
- [x] M2.188 Shell `shared by use` lists records shared into the user's memory, least recently recalled by the user first
- [x] M2.189 Shell `records since <tick>` lists only records recorded at or after that tick
- [x] M2.190 Shell `unshare <claim>` without a principal ends every grant of that record in one approval
- [x] M2.191 Shell `why scope <scope>` says which typed command created the scope and at which tick, and its parent
- [x] M2.192 Shell `find <word>` also lists believed knowledge notes that mention the word, after the memory matches
- [x] M2.193 Shell `records` shows what each record counts against the space quota ("N bytes")
- [x] M2.194 Shell `kinds` shows the bytes each kind's records take together
- [x] M2.195 Shell `scopes` shows the tick each scope was created at
- [x] M2.196 Shell `history refused` lists only the typed commands the Governor refused in whole or part
- [x] M2.197 Shell `shared from <principal>` lists only what one principal shares with the user
- [x] M2.198 Shell `records shared` lists only the user's records that are shared with someone now
- [x] M2.199 Shell `records by size` lists the user's records largest first, so quota use stands out
- [x] M2.200 Shell `kinds by size` lists kinds by the bytes their records take, largest first
- [x] M2.201 Shell `history <command> since <tick>` combines the command and tick filters
- [x] M2.202 Shell `why <claim>` for a memory record names the typed command that recorded it and its tick
- [x] M2.203 Shell `scopes since <tick>` lists only scopes created at or after that tick
- [x] M2.204 Shell `shares since <tick>` lists only grants made at or after that tick
- [x] M2.205 Shell `retractions <scope> since <tick>` lists only retractions from that tick on
- [x] M2.206 Shell `audit since <tick>` lists only audit records from that tick on
- [x] M2.207 Shell `shared since <tick>` lists only shared-in records recorded at or after that tick
- [x] M2.208 Shell `help` groups its commands under goals, memory, knowledge and audit headings
- [x] M2.209 Shell `scopes by size` lists open scopes by believed claim count, most first
- [x] M2.210 Shell `notes <scope>` lists only the believed notes in a scope, with the tick each was written
- [x] M2.211 Shell `export since <tick>` exports only records recorded at or after that tick
- [x] M2.212 Shell `forget since <tick>` shows the plan that forgets every record recorded from that tick on; approve runs it
- [x] M2.213 Shell `why <claim>` for a retracted knowledge claim names the typed command that retracted it and its tick
- [x] M2.214 Shell `notes <scope> since <tick>` lists only notes written at or after that tick
- [x] M2.215 Shell `why scope <scope>` lists the scope's renames, each with its typed command and tick
- [x] M2.216 Shell `records <kind> since <tick>` combines the kind and tick filters
- [x] M2.217 Shell `shares <principal> by use` combines the principal filter with the by-use order
- [x] M2.218 Shell `kinds` shows when a record of each kind was last recalled
- [x] M2.219 Shell `records <kind> by size` combines the kind filter with the by-size order
- [x] M2.220 Shell `kinds by use` lists kinds least recently recalled first, never-recalled first of all
- [x] M2.221 Shell `find <word> in <scope>` searches the user's memory and only that scope's notes
- [x] M2.222 Shell `history refused since <tick>` combines the refused and tick filters
- [x] M2.223 Shell `export <kind>` prints only the records of one kind
- [x] M2.224 Shell `export <kind> since <tick>` combines the kind and tick filters
- [x] M2.225 Shell `find <word> under <scope>` searches the notes of a scope and its whole subtree
- [x] M2.226 Shell `notes <scope> tree` lists the believed notes of a scope and of every scope under it
- [x] M2.227 Shell `history refused <command>` combines the refused and command filters
- [x] M2.228 Shell `kinds since <tick>` counts only the records recorded at or after a tick
- [x] M2.229 Shell `notes <scope> tree since <tick>` combines the subtree and tick filters
- [x] M2.230 Shell `find <word> in memory` searches only the user's memory records, not knowledge notes
- [x] M2.231 Shell `scopes empty` lists the open scopes that hold no believed Claim besides their name
- [x] M2.232 Shell `audit refused` lists only the Denied decisions in the audit log
- [x] M2.233 Shell `records expiring before <tick>` lists the records retention will erase by then
- [x] M2.234 Shell `records expiring before <tick>` sorts soonest expiry first
- [x] M2.235 Shell `history refused` notes how many refused entries fell out of the bounded typed history
- [x] M2.236 Shell `audit refused since <tick>` combines the refused and tick filters
- [x] M2.237 Shell `find <word> in memory as <kind>` searches only one kind of the user's memory records
- [x] M2.238 Shell `kinds since <tick> by size` combines the tick filter with size ordering
- [x] M2.239 Shell `records expiring before <tick> as <kind>` keeps only one kind
- [x] M2.240 Shell `scopes empty since <tick>` lists only empty scopes created at or after a tick
- [x] M2.241 Shell `audit refused <contract>` lists only one contract's Denied decisions
- [x] M2.242 Shell `notes <scope> tree` marks each scope's depth by indenting, as `scopes` does
- [x] M2.243 Shell `audit refused <contract> since <tick>` combines the contract and tick filters
- [x] M2.244 Shell `scopes empty under <scope>` lists only the empty scopes in one subtree
- [x] M2.245 Shell `kinds empty` lists the declared memory kinds that hold no live record
- [x] M2.246 Shell `shares expiring before <tick>` lists grants that end before a tick, soonest first
- [x] M2.247 Shell `history refused <n>` shows only the last n refused entries
- [x] M2.248 Shell `shares <principal> expiring before <tick>` limits the expiring list to one principal
- [x] M2.249 Shell `scopes empty since <tick> under <scope>` combines the tick and subtree filters
- [x] M2.250 Shell `audit refused by reason` counts the Denied decisions per denial reason
- [x] M2.251 Shell `find <word> since <tick>` searches only records and notes recorded from a tick on
- [x] M2.252 Shell `kinds empty since <tick>` lists declared kinds with no record recorded from a tick on
- [x] M2.253 Shell `find <word> in memory since <tick>` combines the memory-only and tick filters
- [x] M2.254 Shell `audit refused by contract` counts the Denied decisions per contract
- [x] M2.255 Shell `shares by principal` counts the live grants per principal, with the soonest end
- [x] M2.256 Shell `scopes by age` lists open scopes oldest first, with their creation tick
- [x] M2.257 Shell `history by command` counts the typed commands per command name, refused ones apart
- [x] M2.258 Shell `history by command since <tick>` counts only the typed commands from a tick on
- [x] M2.259 Shell `kinds by age` lists the kinds in use by their oldest live record, oldest first
- [x] M2.260 Shell `audit refused by contract since <tick>` counts only the denials from a tick on
- [x] M2.261 Shell `scopes by age under <scope>` limits the age listing to one subtree
- [x] M2.262 Shell `shares by principal since <tick>` counts only the grants made from a tick on
- [x] M2.263 Shell `kinds by age since <tick>` ages only the records recorded from a tick on
- [x] M2.264 Shell `scopes by age since <tick>` lists only scopes created from a tick on, oldest first
- [x] M2.265 Shell `history by command <name>` lists one command's entries with their decisions (covered by `history <command>`, M2.177, in history's oldest-first order; `history by command <command>` became its count, M2.279)
- [x] M2.266 Shell `audit by contract` counts every decision per contract, by verdict
- [x] M2.267 Shell `records by age` lists memory records oldest first with their age in ticks
- [x] M2.268 Shell `records by age as <kind>` ages one kind's records only
- [x] M2.269 Shell `audit by contract since <tick>` counts only decisions from a tick on
- [x] M2.270 Shell `records by age since <tick>` lists only records recorded from a tick on, oldest first
- [x] M2.271 Shell `shares by age` lists live grants oldest first with the tick each was made
- [x] M2.272 Shell `shares <principal> by age` lists one principal's live grants oldest first
- [x] M2.273 Shell `audit by verdict [since <tick>]` counts decisions per verdict across every contract (the first M2.273-275 wording duplicated `kinds by size`, `audit refused by contract` and `scopes by size`)
- [x] M2.274 Shell `scopes by size under <scope>` lists one subtree's open scopes, most believed claims first
- [x] M2.275 Shell `shares by age since <tick>` lists only the live grants made from a tick on, oldest first
- [x] M2.276 Shell `audit by verdict <contract>` counts one contract's decisions per verdict
- [x] M2.277 Shell `scopes by use under <scope>` lists one subtree's open scopes, most recently used first
- [x] M2.278 Shell `records by use since <tick>` lists records recorded from a tick on, least recently recalled first
- [x] M2.279 Shell `history by command <command>` counts one command's entries and refusals only
- [x] M2.280 Shell `history by command <command> since <tick>` counts one command's entries from a tick on
- [x] M2.281 Shell `audit by verdict <contract> since <tick>` counts one contract's decisions per verdict from a tick on
- [x] M2.282 Shell `scopes by size since <tick>` lists only the scopes created from a tick on, most believed claims first
- [x] M2.283 Shell `records by use as <kind> since <tick>` lists one kind's records from a tick on, least recently recalled first
- [x] M2.284 Shell `kinds by use since <tick>` ranks kinds by least recent recall, counting only records from a tick on
- [x] M2.285 Shell `shares <principal> since <tick>` lists one principal's grants made from a tick on
- [x] M2.286 Shell `notes <scope> by age` lists a scope's believed notes oldest first with their age in ticks
- [x] M2.287 Shell `retractions by reason` counts the retractions in every readable scope per reason
- [x] M2.288 Shell `retractions by reason since <tick>` counts only the retractions made from a tick on
- [x] M2.289 Shell `retractions by scope` counts the retractions per readable scope, most first
- [x] M2.290 Shell `notes <scope> tree by age` adds each note's age to the subtree listing
- [x] M2.291 Shell `shares by principal by use` orders the per-principal counts by their least recent recall
- [x] M2.292 Shell `retractions by scope since <tick>` counts per scope only the retractions made from a tick on
- [x] M2.293 Shell `scopes by use since <tick>` lists only the scopes created from a tick on, most recently used first
- [x] M2.294 Shell `kinds by age as <kind>` gives one kind's oldest and newest record ticks
- [x] M2.295 Shell `history by command refused` lists only the command names with refusals, most refused first
- [x] M2.296 Shell `history by command refused since <tick>` counts refusals per command from a tick on
- [x] M2.297 Shell `audit by verdict denied` lists only the contracts with Denied decisions, most first
- [x] M2.298 Shell `records by size since <tick>` lists records recorded from a tick on, largest first
- [x] M2.299 Shell `kinds by size as <kind>` gives one kind's record count and bytes
- [x] M2.300 Shell `kinds by size as <kind> since <tick>` counts one kind's records and bytes from a tick on
- [x] M2.301 Shell `audit by verdict denied since <tick>` lists the contracts with Denied decisions from a tick on
- [x] M2.302 Shell `records by size as <kind> since <tick>` lists one kind's records from a tick on, largest first
- [x] M2.303 Shell `scopes empty by age` lists the empty open scopes oldest first with when each was made
- [x] M2.304 Shell `kinds empty by age` lists the declared empty kinds, the earliest declared first, with the tick each was declared
- [x] M2.305 Shell `notes <scope> by age since <tick>` keeps only the notes written at or after a tick, with their ages
- [x] M2.306 Shell `shares by principal by use since <tick>` counts only the grants made at or after a tick, least recently recalled grantee first
- [x] M2.307 Shell `retractions by reason <scope>` counts one scope's retractions per reason
- [x] M2.308 Shell `audit refused by reason <contract>` counts one contract's Denied decisions per denial reason
- [x] M2.309 Shell `audit refused by reason <contract> since <tick>` counts one contract's Denied decisions per reason from a tick on
- [x] M2.310 Shell `retractions by reason <scope> since <tick>` counts one scope's retractions per reason from a tick on
- [x] M2.311 Shell `kinds empty by age since <tick>` combines the declared-empty age listing with the `since` filter
- [x] M2.312 Shell `notes <scope> tree by age since <tick>` keeps only a subtree's notes written at or after a tick, with their ages
- [x] M2.313 Shell `retractions by reason <scope> tree` counts the retractions of a scope and every scope under it per reason
- [x] M2.314 Shell `retractions by reason <scope> tree since <tick>` counts a subtree's retractions per reason from a tick on
- [x] M2.315 Shell `retractions by scope under <scope>` counts the retractions per scope in one subtree only
- [x] M2.316 Shell `audit <contract|prefix.> since <tick>` lists one contract's (or prefix's) decisions from a tick on; extra words get the usage line instead of being ignored (reworded: per-contract denial counts most first already exist as `audit by verdict denied`, M2.297)
- [x] M2.317 Shell `kinds empty count` prints only how many declared kinds hold no live record
- [x] M2.318 Shell `scopes empty count` prints only how many open scopes hold nothing but their name
- [x] M2.319 Shell `scopes empty count under <scope>` counts the empty scopes of one subtree only
- [x] M2.320 Shell `kinds empty count since <tick>` counts the declared kinds with no record recorded at or after a tick
- [x] M2.321 Shell `retractions count <scope>` prints only how many claims of a scope are retracted
- [x] M2.322 Shell `shares count` prints only how many live grants you made, and to how many principals
- [x] M2.323 Shell `records count [as <kind>]` prints only how many live records you hold (of one kind)
- [x] M2.324 Shell `records count since <tick>` counts only the live records recorded at or after a tick
- [x] M2.325 Shell `shares count <principal>` counts the live grants made to one principal
- [x] M2.326 Shell `history count [refused]` prints only how many typed commands (or refused ones) the history holds
- [x] M2.327 Shell `notes count <scope>` prints only how many notes a scope believes
- [x] M2.328 Shell `audit count [<contract>]` prints only how many decisions the audit log holds (for one contract)
- [x] M2.329 Shell `audit count since <tick>` counts only the decisions recorded at or after a tick
- [x] M2.330 Shell `audit count refused [<contract>]` counts only the Denied decisions (of one contract)
- [x] M2.331 Shell `notes <scope> count since <tick>` counts only the notes written at or after a tick
- [x] M2.332 Shell `scopes count` prints only how many open scopes you can read
- [x] M2.333 Shell `kinds count` prints only how many kinds your records use, and how many are declared
- [x] M2.334 Shell `kinds count since <tick>` counts only the kinds of records recorded at or after a tick
- [x] M2.335 Shell `scopes count under <scope>` counts the open scopes of one subtree
- [x] M2.336 Shell `retractions count <scope> tree` counts the retracted claims of a scope and every scope under it
- [x] M2.337 Shell `history count since <tick>` counts only the typed commands from a tick on
- [x] M2.338 Shell `shares count since <tick>` counts only the live grants made at or after a tick
- [x] M2.339 Shell `records count as <kind> since <tick>` counts one kind's live records recorded at or after a tick
- [x] M2.340 Shell `notes <scope> tree count` counts the notes believed in a scope and every scope under it
- [x] M2.341 Shell `retractions count <scope> since <tick>` counts only the retractions made at or after a tick
- [x] M2.342 Shell `scopes empty count since <tick>` counts only the empty scopes created at or after a tick
- [x] M2.343 Shell `audit count by verdict` prints how many decisions each verdict has, in one line
- [x] M2.344 Shell `audit count by verdict since <tick>` prints the one-line verdict counts of the decisions from a tick on
- [x] M2.345 Shell `records count by kind` prints each kind's live record count in one line
- [x] M2.346 Shell `shares count by principal` prints each principal's live grant count in one line
- [x] M2.347 Shell `notes <scope> tree count since <tick>` counts a subtree's notes written at or after a tick
- [x] M2.348 Shell `retractions count <scope> tree since <tick>` counts a subtree's retractions made at or after a tick
- [x] M2.349 Shell `kinds count by records` prints each declared kind's live record count in one line, empty kinds included
- [x] M2.350 Shell `scopes count by notes` prints each open scope's believed note count in one line
- [x] M2.351 Shell `history count by command` prints each typed command's count in one line
- [x] M2.352 Shell `retractions count by reason` prints each retraction reason's count over every readable scope in one line
- [x] M2.353 Shell `records count by kind since <tick>` prints the one-line kind counts of the records recorded from a tick on
- [x] M2.354 Shell `shares count by principal since <tick>` prints the one-line principal counts of the grants made from a tick on
- [x] M2.355 Shell `history count by command since <tick>` prints the one-line command counts of the commands typed from a tick on
- [x] M2.356 Shell `history count by command refused` prints each command's refused count in one line
- [x] M2.357 Shell `retractions count by reason since <tick>` prints the one-line reason counts of the retractions from a tick on
- [x] M2.358 Shell `scopes count by notes under <scope>` prints the one-line note counts of one subtree's scopes
- [x] M2.359 Shell `shares count by expiry` prints how many live grants end and how many never do, in one line
- [x] M2.360 Shell `notes <scope> tree count by scope` prints each subtree scope's note count in one line
- [x] M2.361 Shell `audit count by contract` prints each contract's decision count in one line
- [x] M2.362 Shell `audit count by contract since <tick>` prints the one-line contract counts of the decisions from a tick on
- [x] M2.363 Shell `kinds count by records since <tick>` prints each kind's count of the records recorded from a tick on, in one line
- [x] M2.364 Shell `scopes count by notes since <tick>` prints each open scope's count of notes written from a tick on, in one line
- [x] M2.365 Shell `shares count by expiry since <tick>` splits only the grants made from a tick on
- [x] M2.366 Shell `audit count by contract refused` prints each contract's Denied count in one line
- [x] M2.367 Shell `retractions count by scope` prints each readable scope's retraction count in one line
- [x] M2.368 Shell `records count by use` prints how many live records were recalled and how many never were, in one line
- [x] M2.369 Shell `records count by use as <kind>` splits only one kind's live records into recalled and never
- [x] M2.370 Shell `retractions count by scope since <tick>` prints each scope's count of the retractions from a tick on
- [x] M2.371 Shell `audit count by contract refused since <tick>` prints the Denied counts of the decisions from a tick on
- [x] M2.372 Shell `history count by command refused since <tick>` prints the refused counts of the commands typed from a tick on
- [x] M2.373 Shell `notes <scope> tree count by scope since <tick>` prints each subtree scope's count of notes written from a tick on
- [x] M2.374 Shell `records count by use since <tick>` splits only the records recorded from a tick on into recalled and never
- [x] M2.375 Shell `kinds count by use` prints each kind's count of recalled live records in one line
- [x] M2.376 Shell `scopes count by retractions` prints each open scope's retraction count in one line, with its note count beside it
- [x] M2.377 Shell `shares count by expiry <principal>` splits one principal's live grants into ending and lasting
- [x] M2.378 Shell `audit count by verdict <contract>` prints one contract's verdict counts in one line
- [x] M2.379 Shell `audit count by verdict <contract> since <tick>` prints one contract's verdict counts from a tick on
- [x] M2.380 Shell `kinds count by use since <tick>` counts only the records recorded from a tick on per kind
- [x] M2.381 Shell `scopes count by retractions under <scope>` prints one subtree's scopes only
- [x] M2.382 Shell `shares count by principal by use` prints each principal's count of grants they recalled, in one line
- [x] M2.383 Shell `history count by command since <tick> refused` accepts `refused` after `since` as well as before
- [x] M2.384 Shell `records count by use as <kind> since <tick>` counts one kind's recalled records from a tick on (plain `since` was M2.374)
- [x] M2.385 Shell `shares count by expiry <principal> since <tick>` splits one principal's grants made from a tick on (plain `since` per reason was M2.357)
- [x] M2.386 Shell `shares count by principal by use since <tick>` counts only the grants made from a tick on
- [x] M2.387 Shell `scopes count by retractions since <tick>` counts only retractions from a tick on per scope
- [x] M2.388 Shell `kinds count by use <kind>` prints one kind's recalled and live record counts
- [x] M2.389 Shell `kinds count by use <kind> since <tick>` counts only that kind's records recorded from a tick on
- [x] M2.390 Shell `retractions count by scope under <scope>` prints one subtree's retraction counts in one line (`since` was M2.370)
- [x] M2.391 Shell `records count by kind by use` prints each kind's recalled-of-live counts in one line
- [x] M2.392 Shell `shares count by expiry by principal` prints each principal's ending and lasting grant counts in one line
- [x] M2.393 Shell `audit count by verdict by contract` prints each contract's denied count beside its total, in one line
- [x] M2.394 Shell `audit count by verdict by contract since <tick>` counts only decisions from a tick on
- [x] M2.395 Shell `records count by kind by use since <tick>` counts only records recorded from a tick on
- [x] M2.396 Shell `shares count by expiry by principal since <tick>` counts only grants made from a tick on
- [x] M2.397 Shell `history count by command by verdict` prints each command's refused count beside its total, in one line
- [x] M2.398 Shell `retractions count by reason under <scope>` counts one subtree's retractions per reason
- [x] M2.399 Shell `history count by command by verdict since <tick>` counts only commands typed from a tick on
- [x] M2.400 Shell `retractions count by reason under <scope> since <tick>` counts one subtree's retractions from a tick on
- [x] M2.401 Shell `kinds count by records by use` prints each kind's recalled-of-live counts in one line, declared kinds with none included
- [x] M2.402 Shell `scopes count by notes by use` prints each scope's note count beside when it was last read, in one line
- [x] M2.403 Shell `audit count by contract by verdict` prints each contract's verdict counts in one line
- [x] M2.404 Shell `audit count by contract by verdict since <tick>` counts only decisions from a tick on
- [x] M2.405 Shell `scopes count by notes by use under <scope>` prints one subtree's scopes only
- [x] M2.406 Shell `kinds count by records by use since <tick>` counts only records recorded from a tick on
- [x] M2.407 Shell `shares count by principal by expiry` is accepted as another order of `shares count by expiry by principal`
- [x] M2.408 Shell `records count by use by kind` is accepted as another order of `records count by kind by use`
- [x] M2.409 Shell `kinds count by use by records` is accepted as the other order of `kinds count by records by use`
- [x] M2.410 Shell `audit count by verdict by contract` and `audit count by contract by verdict` share one counting helper, so both stay in step
- [x] M2.411 Shell `scopes count by notes by use since <tick>` counts only notes written from a tick on
- [x] M2.412 Shell `history count by verdict by command` is accepted as the other order of `history count by command by verdict`
- [x] M2.413 Shell `help count` lists every `count` command in one place
- [x] M2.414 Shell `help` names `help count` beside `help <command>`, so the count commands can be found
- [x] M2.415 Shell `help <command> count`, e.g. `help records count`, lists one command's count forms only
- [x] M2.416 Shell count commands reject a repeated `since` (`... since 1 since 2`) with their usage instead of reading the last one (they already did; a regression test now pins it)
- [x] M2.417 Shell `history count by verdict` prints how many typed commands were allowed and refused, in one line
- [x] M2.418 Shell `shares count by use` prints how many live grants were recalled and how many never, in one line
- [x] M2.419 Shell `shares count by use since <tick>` counts only grants made from a tick on
- [x] M2.420 Shell `history count by verdict since <tick>` counts only commands typed from a tick on
- [x] M2.421 Shell `shares count by use <principal>` splits one principal's live grants by recall
- [x] M2.422 Shell `scopes count by use` prints how many open scopes were read and how many never, in one line
- [x] M2.423 Shell `audit count by verdict by contract <contract>` is refused with its usage instead of falling through to another form (it already was; a regression test now pins it)
- [x] M2.424 Shell `scopes count by use under <scope>` counts one subtree's scopes only
- [x] M2.425 Shell `scopes count by use since <tick>` counts a scope as read only if it was read at or after a tick
- [x] M2.426 Shell `shares count by use by principal` is accepted as the other order of `shares count by principal by use`
- [x] M2.427 Shell `retractions count by scope by reason` prints each scope's per-reason retraction counts in one line
- [x] M2.428 Shell `shares count by expiry by use` prints how many ending and lasting grants were recalled, in one line
- [x] M2.429 Shell `shares count by expiry by use since <tick>` counts only grants made from a tick on
- [x] M2.430 Shell `retractions count by scope by reason since <tick>` counts only retractions from a tick on
- [x] M2.431 Shell `retractions count by reason by scope` is accepted as the other order of `retractions count by scope by reason`
- [x] M2.432 Shell `shares count by use by expiry` is accepted as the other order of `shares count by expiry by use`
- [x] M2.433 Shell `scopes count by use by notes` is accepted as the other order of `scopes count by notes by use`
- [x] M2.434 Shell `retractions count by scope under <scope> since <tick>` counts one subtree's retractions per scope from a tick on
- [x] M2.435 Shell `shares count by use <principal> since <tick>` counts only grants to one principal made from a tick on
- [x] M2.436 Shell `retractions count by scope by reason under <scope> [since <tick>]` limits the per-reason line to one subtree
- [x] M2.437 Shell `shares count by expiry by use <principal> [since <tick>]` limits the ending/lasting recall split to one principal
- [x] M2.438 Shell `history count by verdict <command> [since <tick>]` splits one command's typed entries by verdict
- [x] M2.439 Shell `scopes count by notes by use under <scope> since <tick>` takes both filters at once (today they exclude each other)
- [x] M2.440 Shell `scopes count by use under <scope> since <tick>` takes both filters at once
- [x] M2.441 Shell `scopes count by retractions under <scope> since <tick>` takes both filters at once
- [x] M2.442 Shell `scopes count by notes under <scope> since <tick>` counts one subtree's notes written from a tick on
- [x] M2.443 Shell `help count` lists each count command once even when it has an alias in the other order
- [x] M2.444 Shell `help count <words>` lists only the count forms whose line contains the words (e.g. `help count by use`)
- [x] M2.445 Shell `audit count by verdict by contract <prefix> [since <tick>]` limits the per-contract line to contracts with a prefix
- [x] M2.446 Shell `history count by command by verdict refused [since <tick>]` lists only the commands with a refusal
- [x] M2.447 Shell `help <command> count <words>` combines one command's count forms with the word filter of M2.444
- [x] M2.448 Shell `retractions count by scope ... retracted` lists only the scopes with at least one retraction (total unchanged)
- [x] M2.449 Shell `scopes count by notes ... nonempty` lists only the scopes holding a believed note (count of scopes unchanged)
- [x] M2.450 Shell `shares count by principal by use unused` lists only the principals holding a grant never recalled
- [x] M2.451 Shell `records count by kind by use unused` lists only the kinds with a live record never recalled
- [x] M2.452 Every acting shell command drops a pending yes/no question: the shell lists the commands that only read (they keep it), so a new acting command cannot be missed, and a test walks the acting ones (review of #692 found `rename` missing)
- [x] M2.453 Shell `kinds count by records by use ... unused` lists only the kinds with a live record never recalled
- [x] M2.454 Shell `scopes count by use ... unread` names the scopes not read (since the tick), beside the counts
- [x] M2.455 Shell `shares count by expiry by principal ... ending` lists only the principals holding a grant with an end
- [x] M2.456 Shell `kinds count by records ... nonempty` lists only the kinds holding a live record
- [x] M2.457 Shell `scopes count by retractions ... retracted` lists only the scopes with at least one retraction
- [x] M2.458 Shell `audit count by verdict by contract ... denied` lists only the contracts with a Denied decision
- [x] M2.459 Shell `scopes count by notes by use ... unread` lists only the scopes never read before the count (its `since` still filters notes)
- [x] M2.460 Shell `help count` ends with one line naming the trailing filters its listed forms take (`unused`, `nonempty`, `retracted`, `ending`, `unread`, `denied`, `refused`); each form shows the ones it takes
- [x] M2.461 Shell `records count by use ... unused` names the live records never recalled beside the counts
- [x] M2.462 Shell `shares count by use ... unused` names the grants (record and principal) never recalled
- [x] M2.463 Shell `kinds count by use <kind> ... unused` names that kind's live records never recalled
- [x] M2.464 Shell `history count refused` adds the refused commands let go from the bounded history (M2.235), said apart from the kept ones
- [x] M2.465 Shell `history count` and `history count by command` say how many typed commands were let go
- [x] M2.466 Shell `history <command>` says how many of that command's entries were let go, when any were
- [ ] M2.467 The typed history bound counts named entries only: today each command's unnamed audit-range marker also takes a slot, so 256 slots keep about 128 commands
- [ ] M2.468 Shell `history refused <command>` says how many of that command's refused entries were let go
- [ ] M2.469 Shell `history count by verdict` says apart how many allowed and refused commands were let go
- [x] M2.14a Context explanation: each assembled view keeps why every readable candidate Claim is in it (relevance tag, similarity, recency, rank, cost) or was cut for budget; `ContextService::explain(view)`
- [x] M2.14b The shell's explain shows the context explanation of the view a goal was judged on

## M3. Objects, transactions and events (System Services)

- [x] M3.1a Content-addressed immutable object store: SHA-256 versions, dedup, old versions readable by digest
- [x] M3.1b Object names become Claims: bind, rename and unbind as bitemporal `name` Claims; one name per object, one object per name
- [ ] M3.2 Transactions over service contracts: reversible undo log, compensable inverses, outbound effects only after commit
- [ ] M3.3 Event system: typed events from Steps become Observations, then Claims
- [ ] M3.4 Run recorder and replayer (E3 at service level: seed, judge versions, model hashes, inputs)
- [ ] M3.5 E4 at service level: reorganise 500 objects through the Governor, abort, identical store hash
- [ ] M3.6 Binary, schema-versioned encoding for every type that crosses a domain boundary

## M4. Goals and planning (Intent System)

- [x] M4.1 Intent recorded as an immutable `UserAsserted` Claim
- [x] M4.2 Goal state machine: Received, Planned, AwaitingApproval, Authorized, Executing, Verifying, Completed, Replanning, Paused, Cancelled, Failed (exhaustive transition tests)
- [x] M4.3 Plan as a DAG of StepSpecs; Governor static check of a whole plan (capabilities, worst reversibility, budget)
- [x] M4.4 Interruption: resume re-enters Authorized, not Executing; unacknowledged External effects are never auto-retried
- [x] M4.5 L0 rule planner and an "ask the user" judge
- [x] M4.6 E2: every simulator scenario completes or asks the user with all judges replaced by L0 stubs

## M5. Native numerics and intelligence (Intelligence Services: Reasoning, Model Manager, Learning, Prediction)

- [x] M5.1 (v0.1) Tensor type and scalar reference backend; `-ffp-contract=off`, no fast-math (already enforced by `cmake/Determinism.cmake`)
- [x] M5.2 (v0.1) Fixed reduction order independent of SIMD width and thread count; tests across simulated widths
- [x] M5.3 (v0.1) In-house transcendentals (exp, log, tanh, sigmoid) with error bounds; no libm in numeric kernels
- [x] M5.4 (v0.1) Small MLP: forward pass, backprop, SGD; deterministic training from a seed
- [x] M5.5 (v0.1) Intent classifier judge trained on a small in-repo dataset, behind the `Judge` concept, with model hash
- [x] M5.6 Judge router (cheapest sufficient level, L0 to L4) as a Judge itself
- [x] M5.7 Model manager: versioned judges, model registry by hash, swap without losing Proposal provenance
- [x] M5.8a `Tunable<T>` surfaces: type, bounds, default, metric; changes are reversible Claims, bounds enforced on apply
- [x] M5.8b Tunable changes go through the Governor and are audited (touches core: coordinate with the core track)
- [x] M5.9 Shadow mode and E6: a learned tunable beats its default on the declared metric and never leaves bounds
- [x] M5.10 AVX2 backend that matches the scalar reference bit for bit in CI
- [x] M5.11a GGUF v3 reader: header, metadata and tensor table, bounds-checked; F32 tensors import as `Tensor` (weights only, never foundational)
- [x] M5.11b Import F16 and the common quantised ggml types (Q8_0, Q4_0), dequantised exactly to F32
- [x] M5.11c Map a GGUF model's tensors onto `TinyTransformer` by name and check it runs bit-exactly against the native file
- [x] M5.12a Arena allocator: aligned bump allocation from a caller buffer, marks, high-water mark, arena tensor views
- [x] M5.12b Reference kernels write into arena views: no heap in numeric kernels, ready to build freestanding
- [x] M5.13 Compute graph: static DAG of tensor ops with shape inference and deterministic execution order
- [x] M5.14 Int8 quantization (symmetric per-row scales, integer accumulation) with bit-exact dequantized results
- [x] M5.15 Byte-level BPE tokenizer trained in-repo, deterministic merges, round-trip tests
- [x] M5.16a Transformer primitives on the reference backend: row softmax, RMSNorm, single-head causal attention
- [x] M5.16b Transformer block: token embedding, multi-head attention, residuals, MLP, logits; a tiny model generates deterministically
- [x] M5.17 KV cache with a fixed memory budget; incremental decoding matches full recomputation bit for bit
- [x] M5.18 Native model file format (versioned header, hashed tensors) and loader feeding the model manager
- [x] M5.19a Keep weights quantised: `Q8Matrix` in ggml Q8_0 blocks, read from GGUF as is; `q8_matmul` dequantises one row at a time and matches dequantise-then-matmul bit for bit
- [x] M5.19b Quantise like ggml: `f32_to_f16` (round to nearest even) and `quantize_q8_0`; `save_gguf` can write the weight matrices as Q8_0
- [x] M5.19c TinyTransformer runs on Q8_0 weights (a weight-storage variant loaded from GGUF), with logits identical to the dequantised model
- [x] M5.20 Train TinyTransformer in-repo
  - [x] M5.20a Backward passes of softmax, RMSNorm, causal attention and SiLU, canonical reductions, checked against finite differences
  - [x] M5.20b Full TinyTransformer backward (embeddings, heads, residuals, cross-entropy on next tokens), gradient-checked end to end
  - [x] M5.20c Deterministic training loop (SGD or Adam from a seed) that learns a small in-repo corpus; the trained file's hash is pinned
- [x] M5.21 A small trained transformer judge (next-intent or command completion) behind the `Judge` concept, registered by model hash
- [x] M5.22 AVX2 kernels for attention and RMSNorm that match the reference bit for bit; a benchmark harness that records tokens per second
  - [x] M5.22a AVX2 RMSNorm and causal attention (score dots, prefix-weighted sum of v) bit-identical to the reference
  - [x] M5.22b 8-wide `math::exp` matching the scalar one bit for bit, used by an AVX2 softmax; TinyTransformer picks the AVX2 path when available
  - [x] M5.22c Benchmark harness: tokens per second for forward, cached decode and Q8, reference vs AVX2, written as a CI artifact
- [x] M5.23 Sampling beyond greedy: temperature and top-k from the in-repo RNG, replayable from a recorded seed
- [x] M5.24 Freestanding build of `aios::nn` (no libstdc++ allocation in kernels) so the classifier can run inside the kernel image
  - [x] M5.24a Header-only freestanding MLP inference (caller-owned buffers, canonical reductions, bit-identical to `Mlp::forward`) and a link check with no C or C++ runtime
  - [x] M5.24b Freestanding intent features (no heap) and the trained classifier's weights as a generated constant blob, checked against `model_hash()`
  - [x] M5.24c `aios-user-classify`: a user program in the boot image that classifies a fixed utterance and prints the intent over serial (needs SSE state in user domains, kernel track)
- [x] M5.25 Q8Transformer KV-cached decode and an AVX2 `q8_matmul` bit-identical to the reference (the M5.22c benchmark shows Q8 decode about 20x slower than F32 cached decode)
  - [x] M5.25a Q8Transformer KV-cached decode (make_cache, step, generate_cached) sharing one step template with TinyTransformer
  - [x] M5.25b AVX2 `q8_matmul` bit-identical to the reference
- [x] M5.26 Elementwise NaN policy: add, mul and scale return the canonical NaN like the reductions (closes the M5.10 TODO)
- [x] M5.27 Measure IntentClassifier and CommandCompleter judgment cost with the bench harness and tighten their `kCost` (closes the M5.6 and M5.22 TODOs)
- [x] M5.28 ModelRegistry loads native/GGUF model files keyed by file hash, and records each swap as an audited Claim through the Governor (closes the M5.8 and M5.18 TODOs)
  - [x] M5.28a `register_completer_file`: native model files load as CommandCompleter judges registered by file hash
  - [x] M5.28b `ModelRegistry` swaps as Governor-authorised Steps (builtin contract "model.activate", agreed with the core thread), each recorded as a Claim naming the file hash
- [x] M5.29 Graph liveness planning: intermediate buffers reused from one arena, bit-identical results (closes the M5.13 TODO)
- [x] M5.30 GGUF Q4_0 weights: load, dequantise and an AVX2 q4 matmul bit-identical to the reference
  - [x] M5.30a `Q4Matrix`: ggml's reference Q4_0 quantiser, dequantise, and `q4_matmul` bit-identical to dequantise-then-matmul
  - [x] M5.30b GGUF Q4_0: read Q4_0 tensors, `save_gguf(model, GgufWeights::Q4_0)`, and a Q4 transformer (or a weight-type parameter on Q8Transformer)
  - [x] M5.30c AVX2 `q4_matmul` bit-identical to the reference, in the benchmark
- [x] M5.31 Intent slots: extract the object of an intent (file, folder, goal id) alongside its kind, so the L0 planner gets arguments, not only a template
  - [x] M5.31a `SlotTagger`: native token tagger for object, destination and goal id slots (`IntentSlots`)
  - [x] M5.31b the intent judge proposes kind plus slots, and the L0 planner fills step arguments from them (agreed with the core thread 2026-12-13)
    - [x] M5.31b1 `IntentParser` judge: `Proposal<ParsedIntent>` (kind + slots) from the user's raw request, gated by `aios-nn-bench --judges`
    - [x] M5.31b2 planning resolver: slot text to ObjectId through an injected lookup (no sim dependency), zero or many matches become a clarifying Question, the user's confirmation is recorded with `IntentLog::record`
- [x] M5.32 Multi-argument intents: destination and goal-id slots reach the plan (move X into Y, cancel goal N); RulePlanner rules today act on one target object (agreed with the core thread 2026-12-13)
  - [x] M5.32a `IntentLog::record_destination` (owner-only, UserAsserted) and `StepTemplate::Target::Destination`; RulePlanner uses only the owner's one destination for that intent, else the rule does not match
  - [x] M5.32b resolver confirms destinations; shell applies a confirmed `GoalCommand{Cancel}` through the existing Goal cancel transition, only for the Goal's owner
    - [x] M5.32b1 resolver resolves and records destinations; "cancel goal N" becomes a `GoalCommand` that `planning::apply` runs through `Goal::apply(Cancel)` for the owner only
    - [x] M5.32b2 shell `say <request>`: IntentParser + resolver, the user answers yes/no, then confirm() or apply()
- [x] M5.33 SlotTagger learns plain-word objects ("the budget", "the report draft") and the shell's object#N references; hash buckets widened (128 self, 32 per neighbour) to cut collisions. Known limit: two-word objects whose words also appear as non-objects ("meeting notes") still lose their first word; the resolver then asks.

- [x] M5.34 Freestanding slot tagger (`fs::slot_tokens`, `fs::tag_slots`, `fs::extract_slots`; weights baked into `freestanding/slot_model.hpp` by `aios-nn-export-intent slots`, ctest `nn_slot_blob_current`), bit-identical to `SlotTagger`, in the no-runtime link check
- [x] M5.35 `aios-user-intent` (domain 16): a kernel user program that classifies and tags a fixed request ("cancel goal 42") and prints kind and goal; its 34 KiB image needed the user image limit raised from 8 to 16 pages (agreed with the kernel thread)
- [x] M5.36 Shell `say move <object> into <object>`: a shell rule with `StepTemplate::Target::Destination`, `view_of` includes the intent's destination Claim, and the plan names both objects
  - [x] M5.36a Tagger and classifier learn plain-word and object#N destinations ("move the budget into the holiday photo"): 18 more tagger sentences, 4 more Organize examples, and a feature flag for tokens after into/to/in/under/onto (kSlotFeatures 201, also in the freestanding tagger). Held-out accuracy: intent 32/36 (floor from 31), slots 62/62 (floor from 60); "meeting notes" is now one object
  - [x] M5.36b Shell `move` rule (read subject, write destination, delete subject); `say` offers it for Organize requests with a destination; the destination Claim is remembered and in the planner's view; `history` lists only intents
- [x] M5.37 `explain` after `say` shows what the model proposed (Question::suggested_by, the parser's model hash) next to the user's confirmation
- [x] M5.38 Shell `complete <prefix>`: the CommandCompleter judge proposes a command line, shown as a suggestion only (never run), with its model hash
  - [x] M5.38a CommandCompleter learns the AIOS shell's own commands (corpus of shell lines; alphabet gains digits, '#', j, q, x, z), hash 9778392525696043488
  - [x] M5.38b Shell `complete <prefix>` shows the completer's one greedy completion with its confidence and model hash, as a suggestion only (never run)
- [x] M5.39 Held-out evaluation set for the intent classifier and slot tagger (sentences never in training), `aios-nn-bench --eval` reports accuracy and CI fails below a pinned floor
- [x] M5.40 Held-out completer evaluation: 21 whole shell lines never in the corpus; `aios-nn-bench --eval` counts the lines the CommandCompleter ends at once (12/21, floor 12; unseen ids like 5, 7, 9 still run on)
- [x] M5.40b Completer corpus with varied object ids and goal numbers (15 more lines, none held out) so unseen ids end the line: held-out 20/21, floor 20; hash 11885126242884763087
- [x] M5.41 Shell `complete` loads a completer model file when one is registered (register_completer_file, GGUF f32/Q8_0), falling back to the built-in model; the suggestion names whichever hash answered
  - [x] M5.41a The shell holds a ModelRegistry; the built-in completer is "completer" v1 and `complete` runs the active version through it, naming hash and version; `Shell::add_completer_file` registers a file as a candidate only (never activates it)
  - [x] M5.41b Shell `model use completer <version>` activates a candidate through GovernedModelRegistry (a Governor-authorised, audited Step with the model.active Claim); `models` lists versions and hashes
- [x] M5.42 Freestanding command completer (`fs::complete`): the TinyTransformer forward pass without std or heap, weights baked by `aios-nn-export-intent completer`, bit-identical to CommandCompleter, in the no-runtime link check
  - [x] M5.42a `freestanding/transformer.hpp`: `fs::step` (one TinyTransformer decoding step into a caller-owned KV cache) and `fs::complete` (greedy completion with confidence), bit-identical to TinyTransformer::step and CommandCompleter::complete; correctly rounded sqrt via sqrtss, no libm
  - [x] M5.42b `aios-nn-export-intent completer` bakes the default completer's weights into `freestanding/completer_model.hpp` (ctest checks it is current); the no-runtime link check completes a fixed prefix
- [x] M5.43 `aios-user-complete` kernel user program (domain 17): completes "hist" to "history" on the serial console and exits 1703; 10-page image; `fs::with_context` shortens the window to 9 positions so the KV cache fits the one-page user stack
- [x] M5.44 Shadow evaluation in the shell: when a candidate model file is registered, `say` also runs it in shadow mode and `audit` lists disagreements, never acting on the candidate
  - [x] M5.44a `ModelRegistry::shadow(name, view, budget)` runs every inactive version, each Proposal stamped with its registered id; read-only (no activation, no swap)
  - [x] M5.44b Shell `complete` also runs registered candidate completers in shadow, records where they disagree with the active model, and a `shadow` command lists the disagreements; candidates are never shown as the suggestion
- [ ] M5.45 `aios-user-complete` reads its prefix from an IPC message instead of a fixed string and replies with the completion (needs a client domain; the full 24-position window once user stacks grow past one page)
- [ ] M5.46 Q8_0 freestanding transformer: `fs::step` over Q8_0 blocks, bit-identical to the hosted Q8 path, so baked completer weights shrink about 4x
- [x] M5.49 `aios-user-complete` uses the full 24-position window now that user stacks have four pages (M6.17); `fs::with_context` stays for callers with less memory
- [x] M5.47 `aios-nn-bench --eval` for a candidate completer file: score a registered file on the held-out lines before `model use` may activate it (activation refused below the built-in model's floor)
  - [x] M5.47a `evaluate_completer(fn)` scores any completer on the held-out lines (refusal = miss, default floor 20/21); `completer_eval_set_hash()` names the set
  - [x] M5.47b `model use completer <v>` scores the candidate first and does not propose the Step below the floor; a passing score and the set hash go into the model.activate payload and Claim (agreed with the core thread: a quality gate in the shell, not Governor authority)
- [x] M5.48 Freestanding param hash for the transformer (`fs::model_file_hash` over the same bytes as `save_model`), checked by `aios-user-complete` before it answers

## M6. Deterministic microkernel and HAL

- [x] M6.1 Boot via Limine (or Multiboot2) into long mode; kmain prints to COM1
- [x] M6.2 QEMU smoke test in CI: boot, read serial, assert banner, exit through isa-debug-exit
- [x] M6.3 GDT, IDT, exception handlers with serial diagnostics
- [x] M6.4 Freestanding unwinder and libsupc++ port so `throw` and RTTI work in the kernel (test: throw/catch in QEMU)
- [x] M6.5 Physical frame allocator and kernel paging
- [x] M6.6 Timer interrupts (LAPIC) and a deterministic tick source
- [x] M6.7 Kernel capability tables (create, attenuate, delegate, revoke)
- [x] M6.8 Protection domains in user mode; syscall entry
- [x] M6.9a Synchronous typed IPC engine (send, receive, call, reply; FIFO, message copy, peer death), hosted-tested
- [x] M6.9b Kernel threads with context switching; IPC system calls between two user domains in QEMU
- [x] M6.10a Scheduling contexts: budget, period and priority with deterministic selection, hosted-tested
- [x] M6.10b Timer preemption in the kernel; scheduling contexts bound to threads through SchedContext capabilities (seL4 MCS style)
- [x] M6.11 Run the core Governor test suite inside the kernel image
- [x] M6.12a Hardening from review: frame allocator tracks reserved and allocated frames, page mapper refuses out-of-range physical addresses, linear capability revoke, heap rejects huge sizes, #NP/#SS names
- [x] M6.12b Hardening from review: equal-priority round robin in should_preempt, deadline enforced from the timer, SchedContext slots taken only with a capability, deadline stops blocked threads
- [x] M6.12c Hardening from review: per-thread x87/SSE state, kernel FS base on entry, SFMASK clears AC and NT, NMI/#DF/#MC fatal from ring 3
- [x] M6.12d Hardening from review: Recv/Call vet the out buffer first, TooLarge for oversized messages, length-aware DebugWrite, NX only with EFER.NXE, image size checked first
- [x] M6.12e Hardening from review: LAPIC calibration (PIT gate, zero rate), MMIO cache attributes, GCC-only flags, ISO build log in kernel-tests, empty in-kernel test suite fails
- [x] M6.12f Hardening from review: read-only HHDM alias of kernel text and rodata, #DF selftest that exercises the IST stack
- [x] M6.13 Tear down a finished domain: free its address space and capabilities (scheduling contexts belong to their creator)
- [x] M6.14 User programs in C++: freestanding flat images (up to 8 pages, no writable globals yet) built by CMake and embedded in the kernel
- [x] M6.15 Device interrupts reach driver domains through endpoints
  - [x] M6.15a IPC notifications: non-blocking bits on an endpoint that the kernel can set from an interrupt handler, hosted-tested
  - [x] M6.15b MSI-X capability lookup and table entry encoding for local APICs, hosted-tested
  - [x] M6.15c MSI-X vectors bound to endpoints; the virtio-blk driver waits for its interrupt instead of polling
  - [x] M6.15d Wait syscall: a server that owes a reply can still wait for notifications (its device interrupt)
- [ ] M6.16 Symmetric multiprocessing
  - [x] M6.16a Application processors start through Limine MP, load the kernel's page tables, their own GDT/TSS and the shared IDT, and report online in QEMU
  - [x] M6.16b Ticket lock for state shared between CPUs (hosted-tested), each CPU finds its index from its APIC id, lock checked across CPUs in QEMU
  - [x] M6.16c Local APIC timer on every CPU; only the boot CPU's ticks drive the scheduler
  - [x] M6.16d Run-queues per CPU: every thread has a home CPU and only that CPU picks it; a thread moves only while not ready (hosted-tested)
  - [x] M6.16e Per-CPU kernel state: each CPU keeps its own current thread, scheduler context and preemption flag; the kernel schedules through the per-CPU run queues (all domains still on the boot CPU)
  - [x] M6.16f Per-CPU block behind GS (SWAPGS on every ring 3 entry and exit): per-CPU SYSCALL stack and a CPU index ring 3 cannot touch
  - [x] M6.16g Per-CPU ring-0 stack in each CPU's TSS and per-CPU kernel TLS (FS base kept in the CPU block), checked across CPUs in QEMU
  - [x] M6.16h Domains run on application processors: the creator picks a domain's CPU, a kernel lock around shared kernel state
  - [x] M6.16i IPC across CPUs: waking a thread homed on another CPU sends that CPU an IPI
  - [ ] M6.16j Finer kernel locking: per-object locks for IPC and capability tables instead of one lock, kmain setup under the lock
    - [x] M6.16j1 The frame allocator and the capability tables take their own lock, so kmain and any CPU may call them without the big kernel lock
    - [ ] M6.16j2 The IPC engine and the scheduler take their own locks; syscalls stop taking the big kernel lock
- [x] M6.17 User stacks of four pages above an unmapped guard page, so an overflow faults (user images up to 16 pages)
- [ ] M6.18 Reuse thread and SchedContext slots once a domain has exited and been reported

## M7. System services on the kernel (System Services, HAL)

- [ ] M7.1 Object store, Governor and audit log as user-mode servers over IPC
- [x] M7.2 Device discovery (PCI enumeration, ACPI tables)
  - [x] M7.2a ACPI table parser: RSDP, XSDT/RSDT, checksums, MADT (CPUs, I/O APICs, overrides), hosted-tested
  - [x] M7.2b The kernel reads ACPI through Limine's RSDP and reports CPUs and I/O APICs in QEMU
  - [x] M7.2c PCI configuration space enumeration (ECAM from MCFG), hosted-tested, devices listed in QEMU
- [ ] M7.3 virtio-blk driver as an unprivileged domain holding only its device capabilities
  - [x] M7.3a virtio building blocks: split virtqueue (driver side) and virtio PCI capability parsing, hosted-tested
  - [x] M7.3b Device capabilities: map a PCI BAR page and allocate DMA pages into a domain through capabilities
  - [x] M7.3c virtio-blk driver domain reads a sector from a QEMU disk and prints it
  - [ ] M7.3d The virtio-blk driver serves sector reads to a client domain over IPC
- [ ] M7.4 Persistent audit log and object store on disk

## M8. Agents and scheduling (Intelligence Services: Agent Manager, AI Scheduler)

- [x] M8.1a Agent as a protection domain: own principal, capabilities attenuated from its user's, created per Goal, all revoked on retire
- [x] M8.1b An agent runs its Goal through the Governor with only its own capabilities and is retired when the Goal completes
- [x] M8.1c Audit records name the agent domain as actor (each capability records its holder; the Governor's actor is that holder)
- [x] M8.1d The Governor refuses a delegated CapSet whose capabilities have different holders
- [x] M8.2a Budget broker: a fixed resource pool granted to Goals by priority, then submission order, deterministically; Goals return what they do not use
- [ ] M8.2b Broker grants become scheduling-context capabilities (minted in the CapTable, revoked on release); waiting Goals age so low priority cannot starve
- [ ] M8.2c The AI scheduler proposes Goal priorities as a Proposal; the broker only applies priorities the Governor authorised
- [ ] M8.3 (v0.1) One system agent running end to end in the simulator, then on the kernel

## M9. Human interaction

- [x] M9.1a (v0.1) Text shell over the simulator (`aios-shell`): state an intent, see the plan, approve, `explain` a decision
- [x] M9.1c The shell records every intent in the `IntentLog` (M4.1) and lists them with `history`
- [ ] M9.1b (v0.1) The same shell on the kernel's serial console
- [ ] M9.2 `explain()` over Proposals: which Claims and judges led to a decision
- [ ] M9.3 Tunables UI: list, explain, reset, freeze every adapted value
- [ ] M9.4 Generated, task-specific interfaces (research)
- [ ] M9.5 Voice input (research)

## M10. Later research

- [ ] M10.1 Network stack as an unprivileged service with Send/Export contracts
- [ ] M10.2 Graphics and a framebuffer console
- [ ] M10.3 GPU and NPU backends that match the scalar reference
- [ ] M10.4 Predictive computing and cognitive scheduling experiments
- [ ] M10.5 Self-healing: diagnose and roll back failed Steps safely
- [ ] M10.6 Distributed cognition: sharing authorised Claims across machines
