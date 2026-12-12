#!/usr/bin/env bash
# Quick check of one ISO built with the `qemu-exit` flag: it must boot and report ready.
#   boot/qemu-smoke.sh <aios.iso> [timeout-seconds]
set -euo pipefail
exec "$(dirname "$0")/qemu-run.sh" "$1" "${2:-20}" 33 "AIOS kernel: booted by Limine" "AIOS kernel: ready"
