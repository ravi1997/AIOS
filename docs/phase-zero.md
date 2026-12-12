# Phase Zero: the computational model

Full document (living, with comments): https://claude.ai/artifact/X9nDo2LBoMVigCsGjEa5x2

## The rule

A model's output is a `Proposal`, and only a capability, never a Proposal, can cause an effect.

## The five answers

| Question | Answer | Code |
| --- | --- | --- |
| Smallest unit of computation | The **Step**: a bounded, capability-scoped activation whose effects are returned as data and committed by a transaction | `core/effect.hpp` (`StepSpec`, `Effect`), `sim/executor.hpp` |
| Smallest unit of knowledge | The **Claim**: a bitemporal assertion with provenance, epistemic status and an information-flow label | `core/claim.hpp` |
| Smallest unit of intelligence | The **Judgment**: a budgeted function from a context view to a typed `Proposal<T>` that carries no authority | `core/judge.hpp`, `core/proposal.hpp` |
| How they interact | Observations become Claims; Judgments read Claims and emit Proposals; the Governor turns Proposals plus delegated capabilities into Authorized Steps; Steps produce effects and new Observations | `core/governor.hpp` |
| Safe adaptation | Invariant core, user-signed policy, and bounded tunables that learning may move with a deterministic fallback | roadmap M5.8, M5.9 |

## Decisions (2026-12-12)

1. Knowledge, Memory and Context are three separate services sharing the Claim record format.
2. The service registry is called **service contracts**; "capability" means authority only.
3. Principle order: kernel integrity, then audit integrity, then user control. No principal can disable the audit log.
4. Exceptions and RTTI are enabled in every build, kernel included.
5. Replay is bit-exact across backends: no FMA contraction, no fast-math, fixed reduction order, in-house transcendentals, scalar reference backend.
6. Effect payloads are references, not content (M1.5c2b): an `Effect` carries a fixed-size
   `ContentRef` (SHA-256 and length) and the bytes live in a content-addressed `ContentStore`.
   This keeps a Step fixed-size and heap-free without capping object size, and the audit log
   already records payloads by hash. Rejected: an inline fixed-size payload (caps every object
   write at a few hundred bytes) and an inline payload with a heap fallback (Steps allocate
   again). Holding content confers no authority; only an Authorized Step can write it to an
   object. Taken autonomously by the roadmap run; open to revision in the Phase Zero doc.

The remaining interface specs (ServiceContract, Governor rules 1 to 6, Goal state machine,
AuditRecord) are in the doc's "Interface specs (v0.2)" section and are scheduled in ROADMAP.md.

## Experiments

| # | Experiment | Status |
| --- | --- | --- |
| E1 | Authority: no effect without an Authorized Step | `tests/experiments/e1_authority_test.cpp` |
| E2 | AI-disabled: every scenario completes or asks the user | roadmap M4.6 |
| E3 | Replay: identical audit hash | `tests/experiments/e3_replay_test.cpp` (service level: M3.4) |
| E4 | Rollback: 500 objects, abort, identical store hash | `tests/experiments/e4_rollback_test.cpp` |
| E5 | Injection: tainted instructions cannot send or export | `tests/experiments/e5_injection_test.cpp` |
| E6 | Adaptation: learned tunable beats default within bounds | roadmap M5.9 |

E1 already caught a design bug: the Governor trusted the Proposal's declared reversibility, so a
judge could label a Send as Pure. Each effect now names a `ServiceContract`, and the Governor
uses the stricter of the declared class and the contract's floor (M1.1).
