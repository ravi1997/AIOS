# Working on AIOS

AIOS is a research AI-first operating system in C++23. Design source of truth: the Phase Zero doc
(link in docs/phase-zero.md). Plan of record: docs/ROADMAP.md.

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

Autonomous development remains subject to the current owner-approved GitHub protections. The historical instruction to self-merge green Claude-authored PRs is superseded by the independent-review requirement. Never merge your own changes or attempt to bypass or alter branch protections; CI success is not approval.

Development tasks should first address existing roadmap PR failures and verified findings, coordinate branch ownership, and avoid unnecessary stacking. Work on the next scoped roadmap item only from the correct base, preserving tests and non-negotiable invariants. Only the authorized resolution agent or eligible maintainer may merge after all current checks, resolved threads, independent eligible approval, and current head/base/dependency verification pass.

A separate Claude advisory review task is proposed in [Claude–ChatGPT collaboration](docs/claude-chatgpt-integration.md). It is not commissioned. This document does not authorize creating or activating that task, granting credentials, signing approvals, or changing any existing task. Formal independent review remains isolated; fail closed if it is unavailable.
