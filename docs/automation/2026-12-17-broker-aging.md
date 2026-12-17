# Autonomous checkpoint — M8.2b1 (2026-12-17 IST)

Baseline main: bc87c0949b7f9bf44e5036f0e845c24634d2fbff.
Previous work in draft #236 (baseline) and #237 (principal-bound approval digest).

- Reproduced two starvation defects in BudgetBroker: ongoing high-priority requests can indefinitely outrank a background request, and smaller new requests can consume budget released toward a large request.
- Deterministic age increments on each successful allocation pass that misses a waiting Goal, saturates at two, raises effective priority to at most Interactive, and preserves submission-order tie breaking. If a fully aged request does not fit, later requests do not consume the remaining pool. No preemption or increase in the resource pool; progress requires existing grant holders to eventually release resources. Tradeoff: partially available capacity can sit idle while accumulating enough for the oldest aged request.
- Test-first RED: existing 5 tests passed, 2 new starvation tests failed (4 assertions). GREEN: GCC 14 C++23 strict repo warning flags, Werror, O2, deterministic no contraction; all 7 broker cases passed, 372 assertions, including 300 wait cycles checking saturated age. Targeted UBSan passed 7/7, 372/372. CMake/Clang/QEMU/Docker full check unavailable locally; draft for CI.
- Only M8.2b1 completed locally; M8.2b2 (capability-backed grants) and full M8.2b remain open. No main writes or merges.

Next: recheck CI for #236, #237 and this PR; resolve review findings without duplicate work. Next independent priority M8.2b2 or M3.2 once the design is clear. M1.7c2 remains pending with trust/key registry, anti-replay and approval-producer migration. #234 still has two valid comments on Outbox capacity growth and retained-hold ownership; keep existing branch untouched while coordination is pending.
