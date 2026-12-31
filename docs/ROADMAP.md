# AIOS roadmap

Each milestone maps to one or more layers of the architecture below. Each checkbox is
**one small, test-first pull request** (aim for under ~400 changed lines). Work proceeds top to
bottom; the daily automation takes the first unchecked item (see [CLAUDE.md](../CLAUDE.md)).

Progress is mirrored on GitHub as [milestones](https://github.com/ravi1997/AIOS/milestones) and
issues labelled `roadmap`, synced from this file on every push to main
([scripts/roadmap_sync.py](../scripts/roadmap_sync.py)). Edit this file, not the issues.

```
Human Interaction            -> M9, M15 (applications and SDK)
Intent System                -> M4
Intelligence Services        -> M2 (Knowledge Engine, Cognitive Memory), M5 and M17 (Reasoning,
                                Model Manager, Prediction), M18 (Learning), M8 and M16 (Agent
                                Manager, AI Scheduler)
Policy & Validation Layer    -> M1, M12 (identity and keys), M19 (verification)
System Services              -> M3 (Object Store, Transactions, Event System), M7 (Drivers,
                                Runtime, Device Discovery), M13 (Storage), M10 (Network, Graphics)
Deterministic Microkernel    -> M6
Hardware Abstraction Layer   -> M6, M7, M14
CPU | GPU | NPU | RAM | ...  -> M6 (CPU, RAM), M10 (GPU, NPU), M14 (real hardware)
Releases                     -> M11 (v0.1), M20 (v1.0)
```

## Workstreams

Several agents work in parallel. Each takes items only from its own milestones, so nobody
duplicates work. The scheduled run takes items only from the **core** workstream.

| Workstream | Milestones |
| --- | --- |
| core (roadmap file, shared core types, governance, goals, agents, shell) | M1, M3, M4, M7 (except M7.2, M7.3), M8, M9 (except M9.5a to M9.5c), M10 (except M10.1a, M10.2a, M10.3), M11, M12, M13 (except M13.2), M15, M16, M18 (except M18.4), M19, M20 |
| knowledge, memory and context services | M2 |
| native tensor and inference engine | M5, M9.5b, M9.5c, M10.3 (except M10.3c), M17, M18.4 |
| x86-64 microkernel | M6, M7.2, M7.3, M9.5a, M10.1a, M10.2a, M10.3c, M13.2, M14 |

A workstream that needs a change to a shared core type (`core/include/aios/core/`) opens a
small PR for it alone, so other workstreams can rebase onto it quickly.

The design source of truth is the Phase Zero doc (see [docs/phase-zero.md](phase-zero.md)).
Decisions recorded there on 2026-12-12 are binding for this roadmap:
exceptions and RTTI stay on everywhere; Knowledge, Memory and Context are three services sharing
the Claim format; "capability" means authority only and service descriptors are `ServiceContract`s;
principle order is kernel integrity > audit integrity > user control (audit can never be disabled);
replay is bit-exact across backends.

**v0.1 target** (from the vision): x86-64, serial console, one small native classifier, one
system agent. That is M1 to M4, the M5 items marked (v0.1), M6 up to the QEMU serial test, M9.1,
M8.3, and the M11 release milestone, whose acceptance test is the demo session in the vision.

## Curriculum phases

The vision's 37-phase curriculum is the project plan (decided 2026-12-12). Each phase maps to:

| Phase | Milestones | Phase | Milestones |
| --- | --- | --- | --- |
| 0 Computational architecture | Phase Zero doc, M0 | 19 Intent understanding | M4.1, M5.5, M5.31 |
| 1 Freestanding C++ | M6.4, M5.24 | 20 Goal and plan execution | M4 |
| 2 Mathematical foundations | M5.1 to M5.3 | 21 Native agent runtime | M8.1, M16.1, M16.2 |
| 3 Simulator | M0, M4.6 | 22 Multi-agent orchestration | M16.3, M16.4 |
| 4 Capability architecture | M1, M6.7 | 23 Governance and transactions | M1, M3.2 |
| 5 Event-driven architecture | M3.3, M10.4a | 24 Semantic filesystem | M2.9, M13 |
| 6 Bootable microkernel | M6.1 to M6.3 | 25 Device management | M7, M14 |
| 7 Physical and virtual memory | M6.5, M6.8 | 26 Networking | M10.1 |
| 8 IPC and scheduling | M6.9, M6.10, M6.16 | 27 Self-observation and recovery | M10.5, M14.6 |
| 9 Tensor engine | M5.1 to M5.13 | 28 Adaptive resource management | M8.2, M10.4, M16.5 |
| 10 Traditional ML | M17.2, M17.3 | 29 Natural language shell | M9.1 |
| 11 Neural networks | M5.4 | 30 Graphical environment | M9.4, M10.2 |
| 12 Transformers | M5.16, M5.17 | 31 Multimodal intelligence | M9.5 |
| 13 Model loading and quantization | M5.11, M5.14, M5.19, M5.30 | 32 Application SDK | M15 |
| 14 Native inference runtime | M5.24, M17.4, M17.5 | 33 Continual learning | M5.8, M5.9, M18 |
| 15 Model management and scheduling | M5.7, M5.28, M16.5, M17.6 | 34 GPU and NPU | M10.3 |
| 16 Semantic representations | M2.7, M2.15 | 35 Distributed intelligence | M10.6 |
| 17 Knowledge graphs | M2.17, M2.23 | 36 Verification and security | M19 |
| 18 Cognitive memory | M2.3, M2.19, M2.20 | 37 Independent release | M11, M20 |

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
          - [x] M1.5c2b3b1 Move-only `ContentHold` (one hold, given up when it goes) and `ContentStore::retain`; the executor's Outbox retains what it sent, so a proposer drops its hold after the Step ran or was refused and nothing leaks; the stale archiver holds its content only while it lives
          - [ ] M1.5c2b3b2 `GovernedModelRegistry` and `GovernedTunable` proposals carry their `ContentHold`, so a proposal never committed leaks no content (tell the NN thread before touching `nn/`)
          - [ ] M1.5c2b3b3 Memory keeps each record's content in the `ContentStore` under one hold; forget and expiry release it, so forgotten content is dropped (zeroed) from the store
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
    - When the caller supplies an approval whose signature verifies, `Governor::decide` records `approved_by` even if a standing grant already covers the effect (where no other rule, such as tainted arguments, requires approval, the verdict stays Allowed; today that case records `approved_by = nullopt`. A Step that needs approval for another reason keeps today's Approved verdict and approver). An approval that fails verification is denied and audited even when a grant covers the Step, never ignored. Tests: a grant-covered Step with a valid approval audits the approver; a bad signature is denied although a grant covers the Step. (From M2 PR #232, CloseTreeRunner.)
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
- [x] M2.83 Memory share notices: `shared_into` names the memory.share decision (audit id) that made each record visible to the grantee; its audit record's time is when the share was authorized
- [x] M2.84 Memory records when a grantee last recalled each shared record (per grant, on the simulator clock), so unused grants can be found; prerequisite for M2.86
- [x] M2.85 `memory.exposure(caps, space, now)`: per grantee, how many records they can see now and until when (one space per principal, so this is the "who can see my memory" view)
- [x] M2.86 sim::ShareReview: names the grantees of a space who have recalled nothing shared with them (M2.84) for a configured time, counting from when it first saw them; dropping their grants stays unshare_all_plan through UnshareAllRunner, approved per Step
- [x] M2.87 Memory records when each grant was made (the time of its memory.share audit record), so ShareReview can count from the grant instead of from first sight
- [x] M2.88 sim::ShareReview on the simulator clock: a periodic sweep over every open space, keeping its suggestions as a list the user can dismiss (like ForgetPropagation's pending/declined)
- [ ] M2.88a ShareReviewSweep dismissals lapse on any re-grant, even one whose decision is as old as the dismissed idleness (key them by the grant decision as well as its time)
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
- [ ] M2.106 The shell's `drop <n>` proposes the Plan for item n of the last `reviews` (ReviewInbox::propose) and runs it through the shell's approve/cancel flow, one approved Step at a time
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
- [ ] M2.153 Shell `records <kind>` lists only the user's records of that kind (e.g. `records note`)
- [ ] M2.154 Shell `remember` refuses an exact duplicate of a believed note ("already remembered as claim#N") instead of recording it twice
- [ ] M2.155 Shell `find <word>` lists the user's records whose content contains the word (a recall, so it counts as use; says so)
- [ ] M2.156 Shell `export` runs memory.export as a typed Step and prints each record (id, kind, content, grants), so the user can take their memory with them
- [ ] M2.157 Shell `kinds` lists the memory kinds declared in the user's space with their retention rules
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
- [x] M5.45 `aios-user-complete` serves completions over IPC (`fs::completion` protocol: Request/Reply in one message, refusals and malformed requests answered, kStopTag ends it); client domain 20 asks for "hist" and exits 1703
- [x] M5.46 Q8_0 completer: Q8_0 needs d_model and d_ff in multiples of 32 and the completer is 24 wide, so train a 32-wide completer and keep it only if it holds the 20/21 eval floor; then a Q8_0 `fs::step` bit-identical to the hosted Q8 path shrinks the baked weights about 4x
  - [x] M5.46a Train a 32-wide completer (d_model = d_ff = 32) with the same corpus and schedule; keep it only if it holds the 20/21 eval floor, else record its score and stop
  - [x] M5.46b `fs::step_q8`: one transformer step over Q8Ref weights via fs::q8_matvec, bit-identical to the hosted Q8_0 forward on the 32-wide model
  - [x] M5.46c Serve the Q8_0 completer
    - [x] M5.46c1 Bake the Q8_0 completer blob (`aios-nn-export-intent completer-q8`, ctest nn_completer_q8_blob_current; matrices only, sharing the F32 blob's embeddings and gains) named by the fnv1a64 of its GGUF Q8_0 file
    - [x] M5.46c2 `fs::complete`/`complete_k` over a Q8TransformerRef (one template over the step), and the Q8_0 completer scored on the held-out lines: keep serving F32 unless it holds the 20/21 floor (it scores 20/21)
    - [x] M5.46c3 The kernel completer service answers with the Q8_0 blob and Info names its file hash; the image shrinks by the F32 matrices (53,992 to 30,008 bytes); it checks fs::q8_param_hash before answering
  - [x] M5.46d A freestanding GGUF Q8_0 file hash: recompute kCompleterQ8FileHash from the baked arrays (the bytes save_gguf writes, streamed through FNV-1a), so Info's model_hash is checked like model_file_hash, not only declared
- [x] M5.49 `aios-user-complete` uses the full 24-position window now that user stacks have four pages (M6.17); `fs::with_context` stays for callers with less memory
- [x] M5.50 The completer service answers a kInfoTag request with the baked model hash, `completer_eval_set_hash()` and floor (pinned to the hosted values by a test), so a client can check which model answers it
- [x] M5.51 The intent classifier and slot tagger served over IPC like the completer (`fs::intent_service`: one line per request; reply: kind and slot offsets), replacing the fixed line in `aios-user-intent`; client domain 21 exits 4042
- [x] M5.52 Top-k completions (k <= 3) in one reply: hosted `CommandCompleter::complete_k` and the freestanding service agree bit for bit
  - [x] M5.52a `CommandCompleter::complete_k` and freestanding `fs::complete_k` (k best first tokens by repeated arg-max, each continued greedily; the first is `complete()`), equal bit for bit
  - [x] M5.52b The completer service answers a kTopTag request with up to 3 alternatives in one reply (`fs::completion::answer_top`, 24 chars each)
- [x] M5.53 Property test of the completer service: 1,500 seeded random requests (any length, any bytes, on the heap at their exact size under ASan) get `kBadRequest` past the buffer and otherwise exactly the hosted completer's answer or refusal (replaces a shell client of the protocol: the shell keeps its versioned judge registry)
- [x] M5.54 The intent reply carries the classifier's confidence bits, equal to the hosted `IntentClassifier` confidence, so a caller can apply the AskUserJudge threshold
- [x] M5.55 The intent service answers a kInfoTag with the classifier and slot tagger hashes and their eval set hashes and floors (like M5.50)
- [x] M5.56 Each NN service counts answered, refused and malformed requests and reports them on a kStatsTag; the boot test checks the counts its client caused
- [x] M5.57 `fs::complete_k` reads the prefix once: a continuation writes only KV positions after the prompt, so each alternative restarts from the prompt's saved logits (no KV copy), still bit-identical to the hosted `complete_k`; top-3 costs one prompt pass
- [x] M5.58 A kTopTag request names k (1..kTop) and the reply carries that many alternatives; k outside the range is malformed
- [x] M5.59 `aios-nn-bench` reports model steps and time per completion for complete and complete_k (k = 1..3), so the one-pass saving of M5.57 shows in the bench output
- [x] M5.60 Freestanding Q8_0 matvec, bit-identical to the hosted Q8_0 path on the same blocks (first part of M5.46, testable before a 32-wide completer exists)
- [x] M5.61 The intent reply carries the slot tagger's confidence for each found slot, equal to the hosted SlotTagger probabilities bit for bit
- [x] M5.62 Both NN servers refuse a request whose tag they do not know with kBadRequest under the request's own tag, counted as malformed, instead of parsing it as a work request
- [x] M5.63 The completer service reports its own step count per reply (TopReply and Reply carry `steps`), so a client sees what a top-k request cost; the kernel client checks top-3 for "hist" costs fewer steps than three single completions
- [x] M5.64 Intent service refuses a reply whose slot confidence is not a probability in (0, 1]: `valid()` also checks the three confidence fields of M5.61
- [x] M5.65 `aios-nn-bench --completer` takes the prefix from the command line (default "hist") and exits 1 when complete_k(k) ever takes more steps than k separate completions
- [x] M5.66 Intent service kInfoTag also names the slot tagger's confidence rule (min over span tokens) as a version number, so a client can tell replies with and without slot confidences apart
- [x] M5.67 Q8 matvec edge tests: a width above 4096 (several fold blocks), non-finite and signed-zero scales, and the output left untouched on an invalid width
- [x] M5.68 Intent `valid()` refuses a reply whose has_goal is neither 0 nor 1, and whose goal is nonzero without has_goal
- [x] M5.69 The completer client bounds a reply's `steps` by what the request could cost (at most k times max_seq) in 64-bit arithmetic before comparing, so a fabricated count cannot wrap
- [x] M5.70 `aios-nn-bench --judges` also times the kernel's freestanding intent service (`fs::intent_service::answer`) on requests filling its whole text with words of 1..12 characters, and exits 1 above IntentParser's declared cost, since it does the parser's work
- [x] M5.71 `aios-nn-bench --completer` measures the Q8_0 completer next to the F32 one (a `weights` field in each row), so the kernel's switch to Q8_0 shows its time and step cost
- [x] M5.72 Freestanding Q4_0: `fs::q4_matvec` and a Q4_0 step bit-identical to the hosted Q4Transformer; score the Q4_0 completer on the held-out lines and record it (serve it only if it holds 20/21) (Q4_0 scores 19/21, below the floor: the kernel keeps Q8_0)
- [x] M5.73 Shell `model use completer <v>` accepts a GGUF Q8_0 file (load_gguf_q8_transformer), scores it with evaluate_completer and activates it only above the floor, like native files (M5.47b)
- [x] M5.74 `fs::dot_strided` with SSE2 (the kernel's user programs have no AVX), bit-identical to the scalar canonical 16-lane order, and the completer bench reports the speedup
- [x] M5.75 Completer kStatsTag also counts model steps (a running total of Reply/TopReply steps, a 64-bit counter saturating at UINT64_MAX), so a client sees the service's total work; the kernel client checks it equals the sum of the steps its replies reported
- [x] M5.76 Completer Info names the weight format (F32 or Q8_0) in a field of its own, and the kernel client checks it says Q8_0
- [x] M5.77 `aios-nn-bench --eval <file>` scores a candidate completer file (native or GGUF) on the held-out lines and exits 1 below the floor, the same gate `model use` applies
- [x] M5.78 `aios-nn-export-intent completer-q8 <file.gguf>` bakes any GGUF Q8_0 completer that passes the floor, so a better candidate can replace the built-in blob without retraining
- [x] M5.79 `fs::matvec` (F32, [in, out] column walk) computes four output columns at a time with F4 accumulators, each column in the canonical 16-lane order, bit-identical to the scalar path
- [ ] M5.80 Q8_0 for the freestanding intent classifier and slot tagger where their widths are whole blocks; record each eval score and keep F32 where Q8_0 drops below its floor
- [x] M5.81 Native completer files meet the same working-set and CPU bounds as GGUF ones (completer_working_set_bytes, completer_macs) at load, not only at judge time
- [x] M5.82 ~~`fs::q8_matvec` computes four output rows at a time~~ Measured and dropped: dequantising in registers (four rows or one, F4 accumulators, int8 to float with __builtin_convertvector) ran 1.5 to 3 times slower than the current dequantise-a-row-then-F4-dot path on x86-64 SSE2 (no pmovsxbd), so q8_matvec keeps that path; a new test pins it to hosted q8_matmul for 4 to 13 rows, widths across a reduction block and inf/NaN block scales
- [x] M5.83 Window-edge parity: hosted Q8CommandCompleter and fs::complete_k agree on prefixes that reach max_seq, F32 and Q8_0 (no divergence found: the test pins answers at the edge and refusals past it)
- [x] M5.84 `aios-nn-bench --completer` also times the freestanding fs::complete/complete_k beside the hosted completer, F32 and Q8_0
- [ ] M5.85 `aios-nn-export-intent completer-q4` bakes a Q4_0 completer blob; record its eval score and kernel image size, and serve it only if it passes the floor
- [x] M5.86 A test fixture for `completer-q8 <file>` whose embeddings differ from the F32 blob: the baked header (own kCompleterQ8* arrays) compiles and its q8_param_hash matches kCompleterQ8ParamHash
- [x] M5.87 The kernel completer service and its client take any window whose replies fit kTopText (the client reads max_prefix from Info instead of pinning 22), so `aios-nn-export-intent completer-q8 <file>` can bake a passing completer with another window; until then it refuses one (exit 2). Done: fs::completion::service_window_ok (kClientPrefix + 2 = 14 to kMaxServiceWindow = kTopText + 1 = 25 positions); the exporter bakes any such window (a 25-position completer passes and bakes, a 26-position one is refused, exit 2) and the client checks max_prefix against the baked model
- [x] M5.88 `aios-nn-bench --completer` reports each engine's working memory (KV cache plus step buffers, in bytes) beside its time, F32 and Q8_0
- [x] M5.89 AVX2 backend `q8_matmul` (sign-extend int8 with vpmovsxbd, fixed reduction order) bit-identical to the reference backend; aios-nn-bench reports both (already delivered by M5.25b, #151: kernels::dequantize_q8 uses _mm256_cvtepi8_epi32 = vpmovsxbd, avx2_test pins the bits against q8_matmul, and run_bench times decode_q8 on both backends with outputs_match)
- [x] M5.90 Deterministic GGUF mutation test: truncations and single-byte flips of a valid Q8_0 completer file never crash parse_gguf or load_gguf_q8_transformer (ASan clean) and either load or return an error
- [x] M5.91 `aios-nn-bench --eval <file>` also prints the candidate's complete/complete_k time on the M5.84 workloads, so a slower replacement is visible before `model use`
- [x] M5.92 `completer-q8 <file>` records the source file's fnv1a64 as kCompleterQ8SourceHash (provenance), separate from kCompleterQ8FileHash (what the kernel verifies)
- [x] M5.93 `aios-nn-bench --completer` times the hosted completer (F32 and Q8_0) on both backends (reference under avx2::ForceReference, and AVX2 when available) and checks their completions are identical
- [x] M5.94 A hosted Q4CommandCompleter (GGUF Q4_0 weights through q4_matmul) scored on the held-out lines with evaluate_completer; record its score (prerequisite for M5.85). Recorded: 19/21, below the 20/21 floor, so a Q4_0 completer file loads but `model use` refuses it, and M5.85 must not serve today's Q4_0 weights
- [x] M5.95 Deterministic GGUF mutation test for Q4_0 completer files, as M5.90 does for Q8_0: truncations and single-byte flips never crash parse_gguf or the Q4_0 loader (ASan clean)
- [x] M5.96 `aios-nn-bench --intent` times the hosted intent classifier and slot tagger per utterance on the eval lines beside their scores, as `--completer` does for the completer
- [x] M5.97 Replay test: on every held-out line the hosted completer's complete_k answers and scores are bit-identical under avx2::ForceReference and AVX2, F32 and Q8_0
- [x] M5.98 GGUF F32 completer files answer under their file id: a dense CommandCompleter loaded from GGUF names its native model hash in proposals while load_completer_file registers fnv1a64 of the file (found in the M5.94 review); give it the file id, as the Q8_0 and Q4_0 completers have
- [ ] M5.99 Train or quantise a Q4_0 completer that passes the 20/21 floor (M5.94 records 19/21 for today's weights): try a Q4_0-aware fine-tune pass or keep the output projection F32, and record which choice passes
- [x] M5.100 `aios-nn-bench --intent` also times the freestanding intent service (fs::intent_service) on the same held-out sentences beside the hosted classifier, as M5.84 does for the completer
- [x] M5.101 Replay test for the intent classifier and slot tagger: every held-out sentence classifies and tags to the same bits under avx2::ForceReference and AVX2
- [x] M5.102 `aios-nn-bench --eval <file>` prints the candidate's weight type (f32, q8_0 or q4_0) in its score line, so a reader sees which engine was scored
- [x] M5.103 Mlp backprop runs its weight and input gradients through avx2::matmul like the forward pass (M5.101), and a test trains the same model under avx2::ForceReference and AVX2 to the same golden parameter hash
- [x] M5.104 The freestanding intent service's matvecs use the four-column fs::matvec of M5.79 (or an SSE2 kernel with the canonical order), cutting its per-sentence time in `--intent` (M5.100 measured about 15x the hosted classifier; M5.104 cut its local worst case from about 31µs to 11µs)
- [x] M5.105 `aios-nn-bench --intent` names the backend each entry ran on (avx2 or reference), as the completer bench does
- [x] M5.106 The slot tagger's held-out sentences are also scored through fs::intent_service reply spans (source, destination, goal) in `--intent`, so the kernel service's slots are scored, not only its intent kind
- [x] M5.107 Replay test for the default slot tagger and completer training: train_default() under avx2::ForceReference and AVX2 gives the same model_hash
- [x] M5.108 `aios-nn-bench --intent` also scores the hosted SlotTagger::extract per slot (the M5.106 rule), so the hosted and kernel slot scores sit side by side and a divergence shows as two numbers
- [x] M5.109 Replay test over the slot tagger's held-out set: every fs::intent_service reply's slot confidence bits equal SlotTagger::extract's, under avx2::ForceReference and on AVX2
- [ ] M5.110 kSlotServiceFloor is bound into the slot eval set hash (or a service eval hash) so an activation payload changes when the service floor moves; agree the hash change with the core thread first
- [x] M5.111 `aios-nn-bench --completer` also times the freestanding completer service (fs::complete_service) on the completer's held-out lines, scored against the same floor, as M5.100 does for intent
- [x] M5.112 Every `--intent` and `--completer` bench entry keeps each input's time (IntentEvalCost::input_ns) and reports `median_ns` beside worst_ns, so one slow outlier on a busy runner no longer hides the typical per-input cost
- [x] M5.113 `aios-nn-bench --completer` gains a third entry: the hosted Q8CommandCompleter over the GGUF Q8_0 file the kernel blob was baked from (`completer_q8`, weights q8_0), so the hosted and kernel Q8_0 costs compare like for like
- [x] M5.114 Bench JSON lines name the machine they were measured on (`"cpu"`: the CPUID brand string, or "unknown"), so recorded timings in PRs can be compared
- [x] M5.115 `aios-nn-bench --all` prints the --eval, --intent and --completer lines in one run and exits 1 if any entry is below its floor; one ctest runs it in place of three
- [x] M5.116 SlotTagger::extract takes its tags and confidences from one forward pass (it ran the network twice and tokenized three times; tagging was already one batched matmul per layer over all tokens); --intent slot_spans median_ns went from about 6.0µs to 3.2µs on this container
- [x] M5.117 The freestanding intent service's per-sentence time in `--intent` is within 4x the hosted classifier's median (M5.104 cut its local worst case to about 11µs); if not, profile and record which fs:: step dominates. Not within 4x: `--intent` here gives intent_service median 6.8µs against intent_classifier 1.4µs (4.7x; hosted classifier plus slot_spans is 4.3µs, so 1.6x the hosted work it repeats). Profiled per step on the 36 held-out sentences (fastest of 200 runs, median sentence, -O3): fs::classify_intent 0.7-0.8µs, fs::extract_slots 6.4-6.7µs (confidences add 0.3µs), answer 6.8-7.4µs. The slot pass dominates: one scalar 201x24 first-layer matvec per token, over features that are one-hot (about 15 of 201 nonzero); see M5.121
- [x] M5.118 CI's native ci-gcc job runs `aios-nn-bench --all` (in place of `--eval`) and keeps its output as nn-eval.json in the nn-bench artifact, so every run records the held-out scores and the intent and completer timings beside the CPU they ran on (judge costs stay in nn-judges.json)
- [x] M5.119 SlotTagger features find "after a preposition" in one pass over the sentence (each token re-lowercased every earlier token), replay-equal (slot model hash and blob unchanged); --intent slot_spans median_ns about 3.2µs before and 2.9-3.2µs after on this container, so within noise at these sentence lengths
- [x] M5.120 The freestanding slot service already took tags and confidences from one forward pass per token; its features now carry "after a preposition" along the sentence as the hosted tagger does since M5.119 (slot_features takes after_prep; after_preposition keeps the scan for single-token callers), replay-equal with the hosted tagger
- [x] M5.121 fs::tag_slots' first layer adds only the weight rows of nonzero features (each nonzero term kept in its block and lane of the canonical dot, so every column is bit-equal: a lane is a sum from +0 that never becomes -0, so skipped 0*w terms change nothing while the baked weights are finite), replay-equal with the hosted tagger and the slot blob unchanged; record fs::extract_slots and intent_service medians before and after. Done with fs::matvec_rows over the set feature rows (tag_slots lists them per token): callgrind counts 185M instructions before and 57M after for 50 passes of extract_slots over the 36 held-out sentences; fastest-of-200 median extract_slots about 8.5µs before and 4.0µs after on this (loaded) container
- [x] M5.122 `aios-nn-bench --intent` reports the freestanding service's steps (fs_classify_intent, fs_extract_slots) beside intent_service, so the slot pass's share stays visible in CI's nn-eval.json. Entries 5 and 6 of `--intent` (scored like intent_service and intent_service_slots, backend scalar); with M5.121 this container gives fs_classify_intent 0.8µs, fs_extract_slots 2.2µs and intent_service 4.4µs against intent_classifier 1.0µs
- [x] M5.123 fs::classify_intent's first layer sums only the set features through fs::matvec_rows (new fs::intent_logits; about 23 of 128 set per held-out sentence), bit-equal with the dense mlp_forward and the hosted classifier; callgrind 20.9M to 12.3M instructions for 50 passes over the 36 held-out sentences, fs_classify_intent median about 0.8µs to 0.6µs
- [x] M5.124 `aios-nn-bench --intent` records each freestanding step's first-layer multiply-adds per sentence (set features times layer width, deterministic), so CI tracks the work the steps do independently of the runner's load (IntentEvalCost::first_layer_macs, printed after backend on fs_classify_intent and fs_extract_slots: 13,456 and 14,664 on the held-out sets; a dense intent first layer would do 73,728)
- [x] M5.125 The hosted IntentClassifier and SlotTagger skip zero feature rows in their first layer on the reference backend (bit-equal with avx2 and the freestanding services); record their --intent medians under ForceReference before and after. Done: ref::sparse_matmul (bit-equal to ref::matmul for a finite right side) runs the first layer through Mlp::forward_sparse when avx2 is unavailable; --intent medians under ForceReference on the dev container, before then after: intent_classifier ~2.3-3.1 us to ~1.26 us, slot_tagger ~12.3-15.3 us to ~3.0 us
- [x] M5.126 avx2::sparse_matmul adds each kept row into all output columns eight at a time (bit-equal to ref::sparse_matmul and matmul), and Mlp::forward_sparse uses it on AVX2 too, so the hosted classifier and tagger skip zero features on both backends. Done: --intent medians on AVX2 on the dev container, before then after: intent_classifier ~1.0 us either way, slot_tagger ~3.1 us to ~2.6 us, slot_spans ~3.2 us to ~2.6 us
- [x] M5.127 Training of the hosted IntentClassifier and SlotTagger runs the first layer through sparse_matmul in the forward pass and a sparse x^T * dz for its weight gradient (bit-equal model hashes, pinned values unchanged); record train_default times before and after. Done: Mlp::train_step_sparse (forward_sparse first layer; on the reference backend also ref::sparse_matmul for x^T * dz when dz is finite, since on AVX2 the dense row kernel is already as fast there); pinned hashes unchanged. train_default, best of 3 on the dev container, before then after: reference backend intent ~64 ms to ~37 ms, slots ~1.35 s to ~0.39 s; AVX2 unchanged (intent ~17 ms, slots ~0.29 s)
- [x] M5.128 fs::matvec_rows adds each listed row into four columns per SSE2 register in the kernel build (bit-equal to the scalar loop, no SSE4/AVX), and records the kernel intent service's callgrind instruction count before and after. Done: the baked widths 16, 24 and 32 read each listed row once for every four-column group (one pass instead of n / 4); callgrind with the kernel's flags (x86-64, no AVX, no FMA contraction), 1000 calls: fs::intent_logits 6.82M -> 6.21M instructions (matvec_rows 2378 -> 1775 per call), fs::tag_slots 33.9M -> 32.3M
- [x] M5.129 `aios-nn-bench --intent` reports first_layer_macs for the hosted intent_classifier and slot_tagger entries too (nonzero features times hidden width, the same counts as the freestanding steps), so CI shows both paths do the same first-layer work. Done: IntentClassifier::first_layer_macs and SlotTagger::first_layer_macs; on the held-out sets intent_classifier 13,456 and slot_tagger 14,664, equal to fs_classify_intent and fs_extract_slots
- [ ] M5.130 The kernel intent service's stack high-water mark is measured in QEMU (a canary-filled stack page scanned after the scenario) and recorded next to fs::completion::kServiceBufferBytes, so wider first layers (M5.128's lanes) are checked against the four user stack pages instead of estimated
- [x] M5.131 `aios-nn-bench --intent` reports each entry's second-layer multiply-adds too (hidden width times outputs per input), so the counted work covers the whole network, not only the sparse first layer. Done: IntentEvalCost::second_layer_macs on the entries that count first_layer_macs; on the held-out sets 2,880 for intent (36 sentences x 16 x 5) and 5,952 for slots (62 tokens x 24 x 4), hosted and freestanding alike
- [ ] M5.132 The freestanding slot tagger runs its hidden-to-tag layer through fs::matvec on all tokens of a sentence at once (one pass over the weights per sentence instead of per token), bit-equal to today's per-token pass; record the callgrind count of fs::tag_slots before and after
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
- [x] M6.16 Symmetric multiprocessing
  - [x] M6.16a Application processors start through Limine MP, load the kernel's page tables, their own GDT/TSS and the shared IDT, and report online in QEMU
  - [x] M6.16b Ticket lock for state shared between CPUs (hosted-tested), each CPU finds its index from its APIC id, lock checked across CPUs in QEMU
  - [x] M6.16c Local APIC timer on every CPU; only the boot CPU's ticks drive the scheduler
  - [x] M6.16d Run-queues per CPU: every thread has a home CPU and only that CPU picks it; a thread moves only while not ready (hosted-tested)
  - [x] M6.16e Per-CPU kernel state: each CPU keeps its own current thread, scheduler context and preemption flag; the kernel schedules through the per-CPU run queues (all domains still on the boot CPU)
  - [x] M6.16f Per-CPU block behind GS (SWAPGS on every ring 3 entry and exit): per-CPU SYSCALL stack and a CPU index ring 3 cannot touch
  - [x] M6.16g Per-CPU ring-0 stack in each CPU's TSS and per-CPU kernel TLS (FS base kept in the CPU block), checked across CPUs in QEMU
  - [x] M6.16h Domains run on application processors: the creator picks a domain's CPU, a kernel lock around shared kernel state
  - [x] M6.16i IPC across CPUs: waking a thread homed on another CPU sends that CPU an IPI
  - [x] M6.16j Finer kernel locking: per-object locks for IPC and capability tables instead of one lock, kmain setup under the lock
    - [x] M6.16j1 The frame allocator and the capability tables take their own lock, so kmain and any CPU may call them without the big kernel lock
    - [x] M6.16j2 The IPC engine and the scheduler take their own locks; syscalls stop taking the big kernel lock
      - [x] M6.16j2a The IPC engine locks itself: every public call holds its own TicketLock, tested from several host threads
      - [x] M6.16j2b The per-CPU schedulers lock themselves (lock order: IPC engine, then scheduler)
      - [x] M6.16j2c Interrupt-safe locks (interrupts off while held); IPC syscalls run without the big kernel lock
        - [x] M6.16j2c1 Interrupt-safe lock guard (interrupts off on this CPU while held, flag restored after); the IPC engine and the schedulers use it
        - [x] M6.16j2c2 IPC syscalls run their engine operation without the big kernel lock (QEMU: IPC on CPU 1 goes through while CPU 0 holds it)
        - [x] M6.16j2c3 IPC syscalls also check capabilities, copy user memory and block without the big kernel lock (needs a console lock for denials, and a blocking hand-off to the scheduler)
          - [x] M6.16j2c3a Capability checks, user copies and denials run outside the big kernel lock (denials take it for their line; QEMU counts copies made while another CPU holds it)
          - [x] M6.16j2c3b Blocking hands the CPU to the scheduler without the big kernel lock (per-CPU hand-off locks; the boot CPU holds the others' to scan for idle; IPC system calls, timer ticks and wake IPIs never take the big lock)
- [x] M6.17 User stacks of four pages above an unmapped guard page, so an overflow faults (user images up to 16 pages)
- [x] M6.18 Reuse thread and SchedContext slots once a domain has exited and been reported
  - [x] M6.18a Thread slots: spawn reuses the slot of a torn-down domain (kMaxThreads back to 16)
  - [x] M6.18b SchedContext slots: free one when the last capability naming it is removed

## M7. System services on the kernel (System Services, HAL)

- [ ] M7.1 Object store, Governor and audit log as user-mode servers over IPC
- [x] M7.2 Device discovery (PCI enumeration, ACPI tables)
  - [x] M7.2a ACPI table parser: RSDP, XSDT/RSDT, checksums, MADT (CPUs, I/O APICs, overrides), hosted-tested
  - [x] M7.2b The kernel reads ACPI through Limine's RSDP and reports CPUs and I/O APICs in QEMU
  - [x] M7.2c PCI configuration space enumeration (ECAM from MCFG), hosted-tested, devices listed in QEMU
- [x] M7.3 virtio-blk driver as an unprivileged domain holding only its device capabilities
  - [x] M7.3a virtio building blocks: split virtqueue (driver side) and virtio PCI capability parsing, hosted-tested
  - [x] M7.3b Device capabilities: map a PCI BAR page and allocate DMA pages into a domain through capabilities
  - [x] M7.3c virtio-blk driver domain reads a sector from a QEMU disk and prints it
  - [x] M7.3d The virtio-blk driver serves sector reads to a client domain over IPC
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
  - [ ] M9.4a Workspace object: a Goal's objects, agents, pending approvals and context as one Claim-described object the user can open, list and close
  - [ ] M9.4b Workspace templates (development, reading, diagnostics) proposed by a judge and opened only when the user confirms
  - [ ] M9.4c Generated interfaces: a judge proposes a declarative UI description; a deterministic renderer checks it against a schema before drawing, and the manual interface is always available
- [ ] M9.5 Voice input (research)
  - [ ] M9.5a Audio capture driver domain (virtio-sound or Intel HDA in QEMU) feeding a capture service under a microphone capability
  - [ ] M9.5b Native keyword-spotting model (small CNN on the nn engine), bit-exact on the reference backend
  - [ ] M9.5c Speech to intent for a fixed command vocabulary, then an imported open-weight speech model through GGUF

## M10. Network, graphics, acceleration and research

- [ ] M10.1 Network stack as an unprivileged service with Send/Export contracts
  - [ ] M10.1a virtio-net driver domain sends and receives raw Ethernet frames in QEMU
  - [ ] M10.1b In-house IPv4, ARP and ICMP echo in an unprivileged network service, hosted-tested against recorded frames
  - [ ] M10.1c UDP, a DHCP client and a DNS resolver
  - [ ] M10.1d TCP (connect, listen, retransmit, close), hosted-tested over a deterministic simulated link with loss
  - [ ] M10.1e `net.send` and `net.export` ServiceContracts (External, Irreversible, all-sink); E5 rerun over a real socket: tainted payloads never leave
  - [ ] M10.1f Network agent: diagnoses link, DHCP, DNS and gateway problems from Observations and proposes fixes through the Governor
- [ ] M10.2 Graphics and a framebuffer console
  - [ ] M10.2a Framebuffer text console from Limine's framebuffer with an in-repo bitmap font, mirroring the serial log
  - [ ] M10.2b Display service domain: a client gets a capability to its own surface; the service composites surfaces
  - [ ] M10.2c Pointer input (PS/2 mouse, then USB HID) delivered to the focused surface
  - [ ] M10.2d Minimal widget toolkit (text, list, button, approval dialog) drawn from a declarative description
- [ ] M10.3 GPU and NPU backends that match the scalar reference
  - [ ] M10.3a Backend interface with a conformance suite that runs every kernel against the scalar reference bit for bit
  - [ ] M10.3b Multi-threaded CPU backend (fixed work split, same reduction order) that matches the reference
  - [ ] M10.3c virtio-gpu 2D driver domain for the display path
  - [ ] M10.3d Accelerator study: which GPU/NPU compute paths can meet bit-exact replay, written up in docs/ before any driver work
- [ ] M10.4 Predictive computing and cognitive scheduling experiments
  - [ ] M10.4a Resource observations: per-domain CPU time, memory and IPC rates sampled into Observations on the kernel
  - [ ] M10.4b Baseline forecasters (moving average, linear trend) for memory pressure, scored on recorded traces
  - [ ] M10.4c A learned forecaster adopted only when it beats the baseline on the declared metric (Tunable plus shadow mode)
  - [ ] M10.4d Model preloading: load the model a Goal is likely to need, measured against no preloading
- [ ] M10.5 Self-healing: diagnose and roll back failed Steps safely
  - [ ] M10.5a Failure Observations: a domain fault, failed Step or driver crash becomes a typed failure event with evidence
  - [ ] M10.5b Recovery agent: proposes restart, rollback to a snapshot or asking the user from a fixed recovery catalogue; the Governor authorises
  - [ ] M10.5c `explain failure <id>` in the shell: the evidence Claims and every recovery proposal considered
  - [ ] M10.5d Recovery tests: fault-injection scenarios in the simulator each end recovered or escalated to the user, never silently failed
- [ ] M10.6 Distributed cognition: sharing authorised Claims across machines
  - [ ] M10.6a Signed Claim bundles: export a scope signed by the machine key; import checks signature and provenance
  - [ ] M10.6b Pairing: a user links two machines by approving each other's public keys
  - [ ] M10.6c Shared scopes sync over the network service under per-peer capabilities

## M11. v0.1 release: the intelligent bare-metal OS

- [ ] M11.1 (v0.1) Acceptance test: a QEMU script boots the ISO, types the three demo lines from the vision over serial (system condition, remember a preference, explain the boot) and checks each answer
- [ ] M11.2 (v0.1) `system.health.inspect`: the system agent reports free memory, CPU count, active agents and critical errors from kernel observations
- [ ] M11.3 (v0.1) Boot events (each subsystem initialised) recorded as Observations, so "explain how the system started" answers from them
- [ ] M11.4 (v0.1) Memory service on the kernel build: "remember that I prefer ..." records a preference with owner and scope
- [ ] M11.5 (v0.1) Release engineering: version in the kernel banner and `aios-shell --version`, CHANGELOG.md, and a CI job that publishes a tagged GitHub release with the bootable ISO and its SHA-256
- [ ] M11.6 (v0.1) docs/getting-started.md: build, boot in QEMU and try the demo

## M12. Identity, accounts and keys (Policy & Validation layer)

- [ ] M12.1 Identity records for users, agents and services with display names; first boot creates the first user and their signing key (with M1.7)
- [ ] M12.2 Key service domain: user private keys never leave it; it signs an approval only after the user confirms on the console
- [ ] M12.3 Console login: a passphrase unlocks the user's key through an in-house PBKDF2-HMAC-SHA-512 (RFC test vectors)
- [ ] M12.4 A second user: separate Memory spaces and capabilities; tests that user B cannot recall, list or export user A's records
- [ ] M12.5 Default policy from the vision's governance table (read docs automatically, delete personal data with approval, change own permissions and disable audit forbidden), one test per row

## M13. Storage and semantic filesystem (System Services)

- [ ] M13.1 Block device interface (read, write, flush sectors) with a RAM-disk implementation, hosted-tested
- [x] M13.2 virtio-blk writes and flush in the driver domain (after M7.3d): writes are staged over IPC a message at a time, then written and flushed; boot/kernel-tests.sh finds the write in the disk image
- [ ] M13.3 Log-structured on-disk object store: append-only segments of content-addressed objects, a crash-consistent superblock and a checker
- [ ] M13.4 Crash tests: cut power at every write of a recorded run and check the store recovers to a committed prefix
- [ ] M13.5 Snapshots: name a store root hash; restoring one is a Governor-authorised Step
- [ ] M13.6 Semantic collections: a saved Knowledge query ("everything about X") listed beside physical names
- [ ] M13.7 Host tool to import and export plain files, so users can bring documents in and take them out

## M14. Drivers and real hardware (Hardware Abstraction Layer)

- [ ] M14.1 PS/2 keyboard driver domain: a local console with keyboard input as well as serial
  - [x] M14.1a Scan code set 1 decoder: make/break, 0xE0 extended keys, the pause sequence, fake shifts, Shift/Ctrl/Caps Lock, US-layout characters (hosted-tested)
  - [x] M14.1b i8042 controller setup and IRQ 1 delivered to a keyboard driver domain's endpoint; QEMU types keys into it (sendkey over the monitor)
    - [x] M14.1b1 I/O APIC routing: ISA IRQs through the MADT's interrupt source overrides to a GSI, its I/O APIC and pin, and a redirection entry (hosted-tested); the kernel routes IRQ 1 to vector 0x31, masked
    - [x] M14.1b2 The keyboard driver domain: IRQ 1 bound to its endpoint and unmasked while it runs, port 0x60 read through an I/O port capability, and the i8042 set up (self-test, translation on, IRQ 1 enabled)
      - [x] M14.1b2a I/O port capabilities: PortIn/PortOut system calls move one byte through the port an IoPort capability names, Read to read and Write to write (hosted-tested); a user domain reads port 0x64, writes port 0x80 and is refused the rest
      - [x] M14.1b2b The keyboard driver domain: IRQ 1 bound to its endpoint and unmasked, the i8042 set up through its port capabilities (self-test, translation on, IRQ 1 enabled), scan codes decoded; QEMU types keys into it (sendkey over the monitor)
  - [ ] M14.1c A console service: line editing over keyboard input, echoed to the serial port and the framebuffer if any
    - [x] M14.1c1 Line editing (hosted-tested): printable keys echoed, Backspace/Delete erase one character, Ctrl+U the line, Enter finishes it; the keyboard driver domain edits its line with it
    - [ ] M14.1c2 A console service: other domains read lines from the keyboard domain over IPC, and the echo also goes to the framebuffer if there is one
  - [ ] M14.1d IRQ capabilities: a driver domain binds and unmasks its own interrupt line through an Irq capability, instead of the kernel binding it when it starts the driver
- [x] M14.2 RTC wall clock and TSC calibration; a monotonic clock service for user domains
  - [x] M14.2a CMOS RTC wall clock: read outside update cycles until two reads agree, BCD and 12-hour decoding, Unix seconds (hosted-tested); the kernel prints it at boot
  - [x] M14.2b Calibrate the TSC against the PIT or HPET and check it is invariant (CPUID 0x80000007): PIT channel 2 countdowns bracketed by ordered TSC reads, the tightest accepted one kept (hosted-tested); the kernel prints it at boot
  - [x] M14.2c A monotonic clock for user domains: a syscall (or shared page) giving TSC-based nanoseconds since boot, plus the RTC's wall-clock offset; the Clock system call (hosted-tested; never decreases across CPUs), read by a user domain at boot, also without a TSC or an RTC
- [x] M14.3 ACPI shutdown and reboot (FADT and the S5 sleep type)
  - [x] M14.3a ACPI power-off: FADT PM1 control ports and the DSDT's \_S5 sleep type (hosted-tested); the `acpi-poweroff` boot flag powers QEMU off
  - [x] M14.3b Reboot through the FADT reset register (generic address, reset value), with the keyboard controller as fallback
  - [x] M14.3c Find \_S5 by walking the DSDT's AML objects and scopes (not by byte match), and memory-space reset registers
    - [x] M14.3c1 Find \_S5 by walking the DSDT's AML terms: Scope and Device bodies walked into, Method/If/Buffer/Field and the like stepped over whole (hosted-tested; QEMU's DSDT still powers off)
    - [x] M14.3c2 Memory-space reset registers: map the FADT reset register's page and write the reset value there (hosted-tested; QEMU's q35 reset register is an I/O port)
- [x] M14.4 NVMe driver domain (admin queue and one I/O queue) tested in QEMU
  - [x] M14.4a NVMe controller registers, admin and read commands, and submission/completion rings with phase tags (hosted-tested)
  - [x] M14.4b The kernel finds the NVMe controller on PCI, resets and enables it with an admin queue, and identifies it in QEMU (`-device nvme`)
  - [x] M14.4c An NVMe driver domain: one I/O queue pair, reads a sector through the block protocol (M7.3d) in QEMU
    - [x] M14.4c1 I/O queue pairs created through the admin queue, polled reads, and Identify Namespace (block count, block size) (hosted-tested)
    - [x] M14.4c2 An NVMe driver domain (polled) reads LBA 0 of namespace 1 and prints it in QEMU
    - [x] M14.4c3 The NVMe driver domain serves sector reads over the block protocol to a client domain, completions on MSI-X
      - [x] M14.4c3a Polled: the driver serves 512-byte sector reads (stage, write and flush refused as read-only) to client domain 55 on endpoint 16
      - [x] M14.4c3b Completions on MSI-X: the kernel binds the I/O completion queue's vector to an endpoint and the driver waits on it instead of polling
- [ ] M14.5 xHCI host controller and USB keyboard (HID boot protocol)
- [ ] M14.6 Driver supervision: a crashed driver domain is restarted without rebooting and its crash becomes an Observation
- [ ] M14.7 Boot on one physical x86-64 machine from USB (UEFI); record what breaks in docs/hardware.md and fix it
- [ ] M14.8 DMA containment: the VT-d IOMMU (DMAR) confines each driver domain's bus-master DMA to the DMA frames it holds; until then driver domains (virtio-blk, NVMe) are trusted for DMA. Negative test in QEMU (`-device intel-iommu`): a driver aiming DMA outside its frames faults
- [x] M14.9 Timed waits: a Wait with a deadline (or a timer notification) so a driver waiting on a lost interrupt gets a timeout; the NVMe driver's InterruptWait uses it and QueuePair::run reports CommandTimeout, answered to the client as kDeviceError
  - [x] M14.9a Timeout system call (12): (endpoint cap, bits, ms; M14.9c sets the rights it needs) arms the calling thread's one timeout, which notifies the endpoint with the bits after at least ms; arming again replaces it, bits 0 cancels it, exit drops it. Tested hosted (time/timeouts.hpp) and in QEMU (domain 56 on endpoint 18)
  - [x] M14.9b The NVMe driver arms a timeout around each interrupt wait, so a lost interrupt ends in CommandTimeout and kDeviceError; the masked MSI-X scenario then sees the driver exit instead of hitting the domain deadline
  - [x] M14.9c Timeout authority: arming needs Send as well as Receive on the endpoint (the kernel delivers for the caller to whichever thread waits there), and bits a device interrupt notifies that endpoint with are refused (BitsInUse); domain 56 and the NVMe driver check both

## M15. Application model and SDK

- [ ] M15.1 Service interface definitions and a generator for typed IPC stubs (schema-versioned with M3.6)
- [ ] M15.2 `aios::sdk` headers for user programs: intent.submit, goal.create, knowledge.search, memory.recall and model.infer as typed service calls
- [ ] M15.3 App manifest: an application declares the contracts it uses and the capabilities it asks for; it gets only what the user approves
- [ ] M15.4 Installing software is an elevated, audited and reversible Step: a package is a signed manifest plus image hashes
- [ ] M15.5 `Agent::create` from the SDK (name, memory limit, permissions) as in the vision, backed by M8.1
- [ ] M15.6 Example app: notes stored as objects, found by meaning, deletion only after approval
- [ ] M15.7 SDK guide and a template project

## M16. Multi-agent orchestration and the intelligence scheduler (Agent Manager, AI Scheduler)

- [ ] M16.1 Agent Control Block with the vision's states (Created, Ready, Reasoning, Waiting, Executing, Suspended, Completed, Failed), exhaustive transition tests
- [ ] M16.2 Suspend, checkpoint and resume an agent with its Goal and context intact
- [ ] M16.3 Agent-to-agent messages over capability-checked channels; a received message is untrusted input
- [ ] M16.4 Orchestrator: splits a Goal into sub-Goals for several agents with attenuated capabilities; the merged result is a Proposal
- [ ] M16.5 Intelligence scheduler: inference requests queued by Goal priority, deadline and token budget; background work yields under pressure; headroom (default 20%) is a Tunable
- [ ] M16.6 L0 system agents: Knowledge, Memory, Security and Performance agents with deterministic first versions
- [ ] M16.7 Resource tests: a runaway agent cannot exhaust CPU, memory, tokens or audit space

## M17. Intelligence levels and models (Reasoning, Model Manager)

- [ ] M17.1 The Judge router covers the vision's levels L0 to L9, with tests that the cheapest sufficient level is chosen
- [ ] M17.2 Classic ML in aios::nn: logistic regression, decision tree and k-means, deterministic from a seed
- [ ] M17.3 Anomaly detection over system Observations (abnormal CPU or memory use) as an L2/L3 judge
- [ ] M17.4 Run a small open-weight language model (about 100M parameters, GGUF) bit-exactly on the reference backend; record tokens/s and memory
- [ ] M17.5 Larger models: memory-mapped weights and a paged KV cache under a fixed budget
- [ ] M17.6 `model.discover`: models found in the object store with hash, size, licence and the tasks they serve
- [ ] M17.7 Unsupported answers: output that cites no Claim is marked unsupported and never stated as fact (hallucination tests)

## M18. Continual learning (Learning Engine)

- [ ] M18.1 Workflow memory: a completed Goal's plan is kept as a reusable template
- [ ] M18.2 Retrieval ranking learned from user feedback as a Tunable, evaluated in shadow mode first
- [ ] M18.3 Recurring task patterns offered as suggestions, never run without the user
- [ ] M18.4 On-device fine-tuning of the command completer from accepted completions, gated by the M5.47 evaluation
- [ ] M18.5 Learning never changes policy: tests that no learning path can propose a Policy or capability change

## M19. Verification and security engineering

- [ ] M19.1 docs/threat-model.md: assets, attackers (malicious agent, injected document, compromised driver) and the test covering each
- [ ] M19.2 Fuzz targets for the GGUF reader, ACPI parser, IPC decoding and M3.6 encoding, run briefly in CI
- [ ] M19.3 Privacy tests: one principal's private Memory never reaches another's context view, export or network payload
- [ ] M19.4 Adversarial agent suite: every syscall and contract tried without capabilities is denied and audited
- [ ] M19.5 Property-based tests of kernel invariants (capability derivation tree, frame accounting)
- [ ] M19.6 Performance budget per release (boot time, IPC round trip, Governor decision latency, tokens/s); a regression fails CI
- [ ] M19.7 AI-disabled run on the kernel: with every judge removed, the v0.1 demo completes or asks the user

## M20. Independent AI-first OS release (v1.0)

- [ ] M20.1 v1.0 scope document: which milestones a v1.0 needs, agreed before the release work starts
- [ ] M20.2 Installer: write the system to a disk from the live ISO, with the user's first account
- [ ] M20.3 Signed updates: a new system image is verified, staged and switched to atomically, with rollback to the previous image
- [ ] M20.4 User and developer documentation site generated from docs/
