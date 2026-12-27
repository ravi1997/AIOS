# Autonomous checkpoint — M1.7c1 (2026-12-17 IST)

Baseline main: bc87c0949b7f9bf44e5036f0e845c24634d2fbff. Prior checkpoint: PR #236.

## Completed

- Split M1.7c into the independently testable approval-message digest (c1) and actual Governor enforcement (c2).
- Reused the existing Step encoding, retaining the existing Plan identity digest byte-for-byte. Domain/version-separated approval messages bind the principal and the complete Step or Plan.
- Added doctest fixed vectors independently calculated using Python hashlib and little-endian struct encoding; mutation tests cover every current Step field, effect ordering, Plan goal, edges and Step ordering. Verified Ed25519 signature isolation between users and Step/Plan domains.
- No Governor or policy acceptance rules changed; digest data is not authority, and unsigned approvals remain an open milestone.

## Verification

- Fetched pinned main core source via GitHub connector; verified Git blob SHA-1s before local materialization. Fetched upstream doctest 2.4.11 header for local execution; no vendor source committed.
- Test-first RED: new test compilation failed because approval_digest was not declared.
- GCC 14.2, C++23, strict repository warning flags, -Werror, -O2, -ffp-contract=off: new tests 4/4, 31/31 assertions.
- Same GCC flags, all eight core .cpp sources and seven test files (approval_digest, plan, governor, governor_rules, sha256, sha512, ed25519): 56/56 test cases, 621/621 assertions.
- Targeted GCC UBSan (undefined, -fno-sanitize-recover=all): 4/4 cases, 31/31 assertions.
- Targeted ASan+UBSan assertions passed but LeakSanitizer reported fatal environment ptrace limitation and process exited 1; not a passing sanitizer run.
- Full scripts/check.sh, Clang 19, formatting, QEMU and Docker are UNVERIFIED here. Full CI required; draft PR only.

## Next

- Recheck the baseline draft, this PR's CI and conflicting active branches before continuing. The original six workstream PRs report green CI at observed heads, but #234 has two unresolved CodeRabbit findings (Outbox capacity growth and release of retained content); do not duplicate or alter its branch without coordinating.
- M1.7c2 is still open: trusted principal key registry, signed approval producers, strict Governor enforcement and anti-replay semantics. Review the living design and choose explicit trust/key-rotation/replay rules before integrating. Do not add an optional validation path that preserves unsigned approvals.
- Continue independent core work only if it does not overlap active PRs. Keep main untouched and never auto-merge.

## 2026-12-26 current-main reconciliation

This draft reconciles `d0c5136799d4839f2dbc380c11cc2826086ff48c` with main `180e02b55aee8f4463a60b6e20a8179e4695f0a8` using GitHub's pinned two-parent test-merge tree. It preserves the Plan header and source and the approval-digest test blobs byte-for-byte. Relative to that main, the build change adds only the approval-digest test registration; the roadmap adds M1.7c1 and leaves signature enforcement in M1.7c2 open.

Verified the focused compilation inputs against the integrated tree. Direct GCC 14 with the repository warning set and `-Werror` passed 4 cases and 31 assertions, including the legacy Plan identity vector and Step/Plan approval vectors. Clang-format 19.1.1 passed on the changed C++ files. A separate direct GCC UBSan invocation with `-Werror` stopped on a sign-conversion warning in the unchanged ed25519.cpp dependency; this invocation did not run tests. Full CI with the repository presets is required.

Recovery: re-fetch the draft head and main, check all exact-head CI and review states, and retain the owner-required eligible independent approval. Coordinate guard framing with #242 only after #240 settles. BLOCKED_FOR_INDEPENDENT_APPROVAL.

## 2026-12-27 current-main reconciliation

Fast-forward candidate from 1494ced18bb280a83d084f8078ea250bf5f45e90 to include main c804560d6e366af776d0f1eb70a78273e7e273ac. Verified exact inputs for the ROADMAP and test-registration three-way merge, reviewed the current-main delta, and kept all existing C++ and regression-test blobs. Re-executed the prior strict-GCC approval-digest binary (4 cases, 31 assertions); this is focused verification, with fresh integrated CI required. Prior exact head passed all seven jobs. Keep this draft subject to eligible independent approval and re-fetch its head and base before any follow-up.
