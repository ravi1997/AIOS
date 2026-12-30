#!/usr/bin/env bash
# Default: run every existing local check. CI may run isolated stages in parallel.
#   scripts/check.sh --fix
#   scripts/check.sh --stage format|ci-gcc|ci-clang|ci-asan|ci-gcc-v3|kernel
set -euo pipefail
cd "$(dirname "$0")/.."

format_sources() {
  local -a sources
  mapfile -t sources < <(git ls-files --cached --others --exclude-standard '*.cpp' '*.hpp')
  [[ ${#sources[@]} -gt 0 ]] || { echo "no sources found" >&2; return 1; }
  clang-format-19 "$@" "${sources[@]}"
}

run_stage() {
  case "$1" in
    format)
      echo "== clang-format"
      format_sources --dry-run --Werror
      ;;
    ci-gcc|ci-clang|ci-asan|ci-gcc-v3)
      echo "== $1"
      cmake --workflow --preset "$1"
      ;;
    tidy)
      echo "== clang-tidy"
      run-clang-tidy-19 -clang-tidy-binary clang-tidy-19 -p build/ci-clang -quiet '^(?!.*/(_deps|build)/).*/(src|app)/[^/]+\.cpp$'
      ;;
    kernel)
      echo "== kernel"
      cmake --preset kernel >/dev/null
      cmake --build --preset kernel
      boot/kernel-tests.sh build/kernel/kernel/aios-kernel.elf build/kernel/tests 60
      ;;
    *) echo "unknown check stage: $1" >&2; return 2 ;;
  esac
}

case "$#" in
  0)
    for stage in format ci-gcc ci-clang ci-asan ci-gcc-v3 tidy kernel; do
      run_stage "$stage"
    done
    echo "All checks passed."
    ;;
  1)
    [[ "$1" == --fix ]] || { echo "expected --fix or --stage NAME" >&2; exit 2; }
    format_sources -i
    ;;
  2)
    [[ "$1" == --stage ]] || exit 2
    case "$2" in
      ci-clang) run_stage ci-clang; run_stage tidy ;;
      format|ci-gcc|ci-asan|ci-gcc-v3|kernel) run_stage "$2" ;;
      *) echo "unknown check stage: $2" >&2; exit 2 ;;
    esac
    ;;
  *) echo "invalid check arguments" >&2; exit 2 ;;
esac
