# AIOS stack recovery — 2026-12-28 (IST)

Pinned main `87a266971bd78f03be6fcdcd1582216beb03f0b6`. [#416](https://github.com/ravi1997/AIOS/pull/416) and [#234](https://github.com/ravi1997/AIOS/pull/234) were already recorded as merged on arrival. Their final PR heads completed [13/13 CI jobs](https://github.com/ravi1997/AIOS/actions/runs/52181243518) and [7/7 CI jobs](https://github.com/ravi1997/AIOS/actions/runs/52165806724), respectively. Their recorded merges and green checks do not establish eligible formal approval. No APPROVED review was returned for either. Ruleset 30012516 still reports zero required approvals and last-push approval disabled; the owner's separate approval requirement continues.

| Work | State | Recovery |
| --- | --- | --- |
| [#240 single-use executor](https://github.com/ravi1997/AIOS/pull/240) | Retargeted draft to main; published [2160b44c](https://github.com/ravi1997/AIOS/commit/2160b44c5de0de3b4f4744dfb0e3fc29f504b721). Five hash-verified overlaps merged, preserving ContentHold staging and Governor preflight. GCC 14 strict/-Werror and ASan/UBSan each passed 38 cases, 343 assertions. | Re-fetch main and published head. Check [fresh CI](https://github.com/ravi1997/AIOS/actions/runs/52326589476), including all Docker shards and aggregate, and get eligible formal approval. |
| [#242 undo receipts](https://github.com/ravi1997/AIOS/pull/242) | Published head remains `a9408557`. [Detached 5169b659](https://github.com/ravi1997/AIOS/commit/5169b659b11ffa0eb168d6574b62c636b1785411) integrates 16 changed paths against the new #240. Retained parent Governor::check in the only text conflict. GCC 14 strict/-Werror and ASan/UBSan each passed 61 cases, 449 assertions. | After #240 settles, re-fetch both refs, review the candidate against actual parent and re-run full CI on publication. Keep #237 Step/Plan approval encoding integration separate until both source changes can be validated together. |
| [#237](https://github.com/ravi1997/AIOS/pull/237), [#238](https://github.com/ravi1997/AIOS/pull/238) | Older exact-head CI [#237](https://github.com/ravi1997/AIOS/actions/runs/52131887367) and [#238](https://github.com/ravi1997/AIOS/actions/runs/52131901020) both completed 7/7. Main advanced since those runs. | Prefer closing #240/#242 integration and review. Revalidate these independent drafts on their actual target before approval. |

Local sanitizer results used ASAN_OPTIONS=detect_leaks=0. They do not establish leak checking or full CI. Both sets of tested C++ source passed Clang-format 19.1.1.

## Pipeline observations after #416

[Main CI 52324075262](https://github.com/ravi1997/AIOS/actions/runs/52324075262) passed 13/13. Docker matrix through aggregate spanned 734 seconds, with 1,902 summed runner-seconds. [Predecessor 52321279451](https://github.com/ravi1997/AIOS/actions/runs/52321279451) passed 13/13, with 619 seconds elapsed and 1,659 runner-seconds. These different commits are operational samples, not a controlled latency comparison.

All four hosted lanes restored the predecessor's saved cache for that latest run. Raw ccache counters were cumulative; matching the restore key to the predecessor's successful save and subtracting its counters yields **232/239** Clang calls and **206/234** ASan calls served from cache. For each GCC preset only **1/239** total calls hit. This verifies reuse, not causal wall-time savings. Future measurement can zero statistics after restore, preserving cached compiler artifacts, or continue using exact predecessor deltas. Do not use cumulative percentages as per-run results.

When resuming, read current GitHub head/base and review state, recover #242 by its pinned commit if applicable, and keep publication restricted to the existing branches. BLOCKED_FOR_INDEPENDENT_APPROVAL.
