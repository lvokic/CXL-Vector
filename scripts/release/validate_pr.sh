#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build_release}"
JOBS="${JOBS:-4}"
cd "${ROOT_DIR}"

echo "[1/4] Checking patch hygiene"
if [[ -e .git ]]; then git diff --check; fi
for script in scripts/*.sh scripts/*/*.sh; do
  bash -n "$script"
done

echo "[2/4] Building release-critical targets"
cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DCXL_VECTOR_BUILD_TESTS=ON -DCXL_VECTOR_BUILD_BENCHMARKS=ON -DCXL_VECTOR_BUILD_CONVERTERS=ON
cmake --build "$BUILD_DIR" -j "$JOBS"

echo "[3/4] Running adapter/backend tests"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" ctest --test-dir "${BUILD_DIR}" \
  --output-on-failure

echo "[4/4] Verifying installable CMake package"
env -u BUILD_DIR JOBS="$JOBS" "${SCRIPT_DIR}/package_smoke.sh"

echo "CXL-Vector PR validation passed"
