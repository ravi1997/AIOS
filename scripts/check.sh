#!/usr/bin/env bash
# Run everything CI runs, locally (or inside the Docker image).
#   scripts/check.sh          # format check, GCC + Clang + ASan builds and tests, clang-tidy, kernel boot in QEMU
#   scripts/check.sh --fix    # apply clang-format instead of checking
set -euo pipefail
cd "$(dirname "$0")/.."

mapfile -t sources < <(git ls-files --cached --others --exclude-standard '*.cpp' '*.hpp')
[[ ${#sources[@]} -gt 0 ]] || { echo "no sources found" >&2; exit 1; }

if [[ "${1:-}" == "--fix" ]]; then
  clang-format-19 -i "${sources[@]}"
  exit 0
fi

echo "== clang-format"
clang-format-19 --dry-run --Werror "${sources[@]}"

for preset in ci-gcc ci-clang ci-asan ci-gcc-v3; do
  echo "== ${preset}"
  cmake --workflow --preset "${preset}"
done

echo "== clang-tidy"
run-clang-tidy-19 -clang-tidy-binary clang-tidy-19 -p build/ci-clang -quiet 'core/src|sim/src|sim/app|services/src|planning/src|nn/src'

echo "== kernel"
cmake --preset kernel >/dev/null
cmake --build --preset kernel
boot/kernel-tests.sh build/kernel/kernel/aios-kernel.elf build/kernel/tests 60

echo "All checks passed."
