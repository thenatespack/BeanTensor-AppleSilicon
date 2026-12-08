#!/usr/bin/env bash
# Metal/MetalKernelStubs.cpp defines, for the Metal build, every GPU entry
# point not yet ported to Metal. It is generated from the CPU-only-build stub
# blocks and their declaring headers; adding a GPU entry point on CUDA/HIP, or
# porting one to Metal, without regenerating would otherwise break only the
# Metal link (or leave a duplicate definition). Exit 1 = stub file is stale.
# Repo root as $1 argument.

set -euo pipefail
ROOT="${1:-.}"

if ! command -v python3 >/dev/null 2>&1; then
    echo "metal_kernel_stubs_in_sync_sh ERROR: python3 is required to check the generated stub file." >&2
    exit 2
fi
python3 "$ROOT/scripts/gen_metal_kernel_stubs.py" --check
