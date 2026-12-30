# CI and PR throughput

The CI gate remains mandatory for every PR and main push: format, four hosted
compiler/sanitizer presets, GCC judge benchmarks/evaluation, clang-tidy, kernel
build/QEMU, and all six Docker stages. The existing `docker` job aggregates the
matrix and fails if any stage is skipped, cancelled or fails. Do not merge on
early green jobs alone. Keep the default local `scripts/check.sh` exhaustive.

Host compiler caches are namespaced by runner, preset, installed package
versions and commit. Only successful main pushes save caches; PRs restore
only and Docker independently builds cold. Never cache test verdicts,
CMake build directories, secrets, or PR-generated artifacts across trust
boundaries. Docker images are rebuilt with --pull rather than persistently
cached: the original dev-image build was ~38s, versus ~28m of sequential
checks. Reassess image caching only with measured benefit and explicit
freshness/integrity controls.

Baseline (run 50433435367): Docker 29m08s, host Clang ~6m56s, ASan ~5m21s.
Measure cold/warm wall time and runner-minutes for at least three comparable
successful runs; compare all checks and test counts. Matrix scheduling can
increase runner-minutes and queue pressure; do not promise a time reduction
until measured. Fast jobs provide early feedback but not merge eligibility.
A failed benchmark pipeline must fail CI (explicit bash enables pipefail).

## Queue protocol

- Prioritize verified root PRs and their dependents before creating new
  overlapping work. In particular #234 -> #240 -> #242, #232 -> #233 -> #235,
  and #243 -> #287; re-fetch actual refs before acting. No universal serial
  lock: unrelated safe work may continue.
- Review identity is PR number + exact head + actual target tip + relevant
  dependency state. Checkpoint incomplete review, and reuse only unchanged
  findings/coverage. CI completion requires no repeat source review unless
  source/base/dependencies change; record new CI evidence separately.
- Resolution agent independently validates findings, fixes with regression
  tests, updates only the relevant branch (non-force), reconciles parent
  changes and requests fresh review. Never merge a draft, unresolved finding,
  missing required check, or stale SHA. Merge eligibility is defined in
  docs/merge-policy.md: agents merge on green CI, no human approval needed.
- Use GitHub comments/threads for durable handoffs. One agent owns a branch
  mutation at a time; if refs change, stop and reassess. Do not bypass
  repository protections or infer permission from a passing CI run.
- Branch protection: see "GitHub settings this policy needs" in
  docs/merge-policy.md (required checks including the aggregate docker
  check, no required approvals, force-push/deletion blocked). No settings
  are changed by this PR.
- CodeRabbit configuration enables draft and stacked-branch review; reviewer
  capacity is external. Do not bypass quota; fix or answer its findings
  as docs/merge-policy.md describes.
