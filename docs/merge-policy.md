# Merge policy: agents merge on green CI

Decided by the owner on 2026-12-20: Claude and ChatGPT both create PRs, fix them and merge them,
with no human review. CI is the reviewer. This file is the shared protocol; CLAUDE.md and
AGENTS.md point here.

## Merge gate

Any agent may squash-merge any open PR into `main` (its own or the other agent's) when all hold:

1. The PR is not a draft.
2. Every required check (`format`, `ci-gcc`, `ci-gcc-v3`, `ci-clang`, `ci-asan`, `kernel`,
   `docker`) concluded `success` on the PR's current head commit.
3. GitHub reports it mergeable (no conflict) and its base is `main`.
4. No unresolved review thread opened by a person. Bot findings (Copilot, CodeRabbit) are fixed
   or answered with a reason first, but do not block on their own.
5. It changes no non-negotiable rule in CLAUDE.md, and removes, skips or weakens no test.

Prefer enabling GitHub auto-merge (squash) when the PR is opened, so it merges the moment CI is
green. Claude: `gh api -X PUT repos/ravi1997/AIOS/pulls/<n>/ccr/auto_merge -f merge_method=squash`.

## Fixing

- A red PR is fixed by whichever agent finds it first: push a fix commit to the PR's branch.
  Never close a PR to get rid of a failure, never force-push someone else's branch.
- A PR that is behind `main` or conflicts: merge `origin/main` into its branch and resolve hunk by
  hunk (never take one side of a whole shared file such as ci.yml or ROADMAP.md).
- Do not open a second PR for the same roadmap item; continue the existing one.

## Stacks

Merge stacks bottom first. After a base PR merges, its branch is deleted and GitHub retargets the
child PRs to `main`; merge `origin/main` into each child so its CI reruns against main.

## GitHub settings this policy needs (owner sets once)

Ruleset "AIOS main" on the default branch (Settings > Rules > Rulesets):

- Keep: block deletion, block force pushes, require a pull request, require the seven status
  checks above.
- Required approvals: **0**. "Require approval of the most recent push": **off**.
  "Dismiss stale approvals": off. "Require conversation resolution": off.
- "Require branches to be up to date before merging": off, so merges do not queue behind one
  another; a break on main is caught by the push CI run and fixed first.

Settings > General: "Allow auto-merge" on, "Automatically delete head branches" on.

Agents cannot change these through their GitHub access; only the owner can.
