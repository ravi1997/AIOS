# AIOS

An AI-first operating system, written from scratch in C++23, built around one rule:

> **AI proposes, deterministic components enforce.** A model's output is a `Proposal`; only the
> `Governor`, combining it with authority a user delegated, can produce an `Authorized` Step.

This is an OS research project. It starts as a deterministic hosted simulator that tests the
computational model (Steps, Claims, Judgments, the Governor) before the microkernel exists.
See [docs/phase-zero.md](docs/phase-zero.md) for the model and [docs/ROADMAP.md](docs/ROADMAP.md) for the plan.

## Layout

| Path | What |
| --- | --- |
| `core/` | Core types: `Cap`, `Claim`, `Proposal`, `Judge`, `StepSpec`, `Effect`, `ServiceContract`, `Governor`, `AuditLog` |
| `sim/` | Deterministic discrete-event simulator: event queue, transactional object store, executor, L0 judges, `aios-sim` demo |
| `kernel/` | Freestanding x86-64 kernel stub (builds, not yet bootable) |
| `tests/unit`, `tests/experiments` | doctest unit tests and Phase Zero experiments E1, E3, E4, E5 |
| `cmake/` | Warnings, sanitizers, determinism flags, freestanding toolchain |
| `docs/` | Design notes and roadmap |

## Build

Requirements: CMake 3.28+, Ninja, GCC 14 or Clang 19, doctest (fetched automatically if not installed).

```sh
cmake --workflow --preset dev          # configure, build, test with GCC 14 Debug
./build/gcc-debug/sim/aios-sim         # run the end-to-end demo
scripts/check.sh                       # everything CI runs
cmake --preset kernel && cmake --build --preset kernel   # freestanding kernel stub
```

Presets: `gcc-debug`, `gcc-release`, `clang-debug`, `clang-release`, `asan`, `kernel`.

### With Docker

```sh
docker build -t aios-dev .
docker run --rm -it -v "$PWD":/work -w /work aios-dev scripts/check.sh
```

The repo also has a VS Code dev container (`.devcontainer/`).

## Engineering rules

C++23, test-driven, strict warnings as errors in CI, clang-tidy clean, ASan/UBSan in CI,
exceptions and RTTI enabled everywhere, no fast-math (bit-exact replay), no unrestricted AI
access to privileged resources, no dependence on a single model, every decision audited.
See [CLAUDE.md](CLAUDE.md) and [CONTRIBUTING.md](CONTRIBUTING.md).
