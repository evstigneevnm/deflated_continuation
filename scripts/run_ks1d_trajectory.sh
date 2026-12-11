#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build="${BUILD_DIR:-$root/build/ks1d_trajectory}"
build="$(realpath -m "$build")"
make -s -C "$root" KS1D_trajectory_cpu_omp BUILD_DIR="$build" \
    ${CONFIG_FILE:+CONFIG_FILE="$CONFIG_FILE"}
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
exec "$build/KS1D_trajectory_cpu_omp.bin" "$@"
