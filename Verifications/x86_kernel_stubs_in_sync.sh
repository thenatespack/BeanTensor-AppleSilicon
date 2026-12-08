#!/usr/bin/env bash
# Intrinsics/Compat/X86KernelStubs.cpp stands in for the AVX TUs on non-x86
# builds. It is generated from the AVX kernel headers; an x86-only developer
# adding or changing an AVX entry point would otherwise break only the ARM
# link. Exit 1 = stub file is stale. Repo root as $1 argument.

set -euo pipefail
ROOT="${1:-.}"

if ! command -v python3 >/dev/null 2>&1; then
    echo "x86_kernel_stubs_in_sync_sh ERROR: python3 is required to check the generated stub file." >&2
    exit 2
fi
python3 "$ROOT/scripts/gen_x86_kernel_stubs.py" --check
