#!/usr/bin/env bash
# Fetch the pinned Limine binary release into $1 (default: build/limine) and build its host tool.
#   boot/fetch-limine.sh [dest]
set -euo pipefail
LIMINE_TAG="v11.4.1-binary"
LIMINE_COMMIT="5be26a73d7b7b4d4477d18be94e1d16e615adf56"
dest="${1:-build/limine}"

if [[ ! -f "${dest}/.aios-${LIMINE_COMMIT}" ]]; then
  rm -rf "${dest}"
  git -c advice.detachedHead=false clone --quiet --depth=1 --branch="${LIMINE_TAG}" https://github.com/limine-bootloader/limine.git "${dest}"
  actual="$(git -C "${dest}" rev-parse HEAD)"
  if [[ "${actual}" != "${LIMINE_COMMIT}" ]]; then
    echo "limine ${LIMINE_TAG} is ${actual}, expected ${LIMINE_COMMIT}" >&2
    exit 1
  fi
  host_cc="${CC:-$(command -v cc || command -v gcc-14)}"
  "${host_cc}" -O2 -std=c99 -o "${dest}/limine" "${dest}/limine.c"
  touch "${dest}/.aios-${LIMINE_COMMIT}"
fi
