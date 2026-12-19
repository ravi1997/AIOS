# Working on AIOS

AIOS is a research AI-first operating system in C++23. Design source of truth: the Phase Zero doc
(link in docs/phase-zero.md). Plan of record: docs/ROADMAP.md. It is mirrored on GitHub (one milestone per Mn section, one issue
per top-level item, closed when ticked) by scripts/roadmap_sync.py in the Roadmap sync workflow:
change the roadmap file, never those issues by hand.

## Non-negotiable rules

- "AI proposes, deterministic components enforce." Only `Governor` mints `Authorized<T>`;
  a `Proposal<T>` must never convert into anything executable. Keep the static_asserts in
  tests/unit/governor_test.cpp passing.
- "Capability" means unforgeable authority only. Service descriptors are `ServiceContract`s.
- Audit integrity outranks user control: never add a way to disable, clear, truncate or rewrite
  the audit log. Every Governor decision, including denials, is audited.
- Bit-exact replay: never use -ffast-math or FMA contraction; numeric code uses a fixed reduction
  order and in-house transcendentals; accelerated backends must match the scalar reference.
- Exceptions and RTTI stay enabled in every build. Expected failures still use `std::expected`.
- Knowledge, Memory and Context are separate services sharing the `Claim` record.

## How to work

- Test first: write the failing doctest, then the code. Experiments live in tests/experiments.
- `scripts/check.sh` must pass before a PR: clang-format, GCC 14, Clang 19, ASan+UBSan, clang-tidy,
  kernel boot in QEMU. `scripts/check.sh --fix` formats.
- One roadmap item per PR, under ~400 changed lines. Branch `roadmap/<item-id>` (e.g. `roadmap/m1.1`).
  Tick the item's checkbox in docs/ROADMAP.md in the same PR. Mark unresolved design points as
  `TODO(roadmap Mx.y)` instead of guessing.
- If an item is too large, split it in docs/ROADMAP.md (e.g. M1.2a, M1.2b) in the PR and do the first part.

## Automation

The owner asked (2026-12-12) for continuous autonomous work on the whole OS without waiting on
them, and approved Claude merging its own PRs once CI is green. A scheduled run every 4 hours:
1. Fixes failing CI or answers review comments on open `roadmap/*` PRs first.
2. Squash-merges its own `roadmap/*` PRs into main when every CI check on the head commit is
   green and there is no merge conflict and no unresolved review comment from a person.
3. Takes items only from the core workstream (see the Workstreams table in ROADMAP.md) and
   branches the next item from main (stack on an open roadmap branch only if it is not yet
   mergeable), then keeps taking items while time remains.
4. Extends docs/ROADMAP.md with concrete small items when fewer than 5 remain unchecked.
Never force-push main, skip or disable tests, or weaken a non-negotiable rule to get CI green.
