# Contributing

1. Pick the first unchecked item in [docs/ROADMAP.md](docs/ROADMAP.md).
2. Branch `roadmap/<item-id>`.
3. Write the failing test first (`tests/unit` or `tests/experiments`), then the code.
4. Run `scripts/check.sh` (or inside Docker, see README).
5. Tick the roadmap checkbox in the same PR and fill in the PR template.

Code style is enforced by `.clang-format` and `.clang-tidy`. Design rules are in [CLAUDE.md](CLAUDE.md).
