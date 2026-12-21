# Instructions for coding agents (ChatGPT / Codex and others)

Read CLAUDE.md first: its non-negotiable rules and "How to work" section bind every agent, not
only Claude. Then follow docs/merge-policy.md for opening, fixing and merging pull requests.

In short: no person reviews PRs in this repository. Agents open PRs, fix their CI failures and
review findings, and squash-merge them once every required check is green on the head commit.
Never wait for a human approval, and never merge red, conflicted or draft PRs.
