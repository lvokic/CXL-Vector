#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

RUN_ROOT="${RUN_ROOT:-$(mktemp -d /tmp/cxl_vector-package-smoke.XXXXXX)}"
BUILD_DIR="${BUILD_DIR:-${RUN_ROOT}/build}"
INSTALL_PREFIX="${INSTALL_PREFIX:-${RUN_ROOT}/install}"
CONSUMER_DIR="${CONSUMER_DIR:-${RUN_ROOT}/consumer}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
JOBS="${JOBS:-$(nproc 2>/dev/null || printf '4')}"

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DCXL_VECTOR_BUILD_TESTS=OFF \
  -DCXL_VECTOR_BUILD_CONVERTERS=ON \
  -DCMAKE_INSTALL_BINDIR=bin \
  -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}"
cmake --build "${BUILD_DIR}" -j "${JOBS}"
cmake --install "${BUILD_DIR}"
"${INSTALL_PREFIX}/bin/cxl_vector_convert" --help
"${INSTALL_PREFIX}/bin/hnsw_native_float_to_uint8_repacker" --help

mkdir -p "${CONSUMER_DIR}"
cp "${ROOT_DIR}/tests/test_storage.cpp" "${CONSUMER_DIR}/"
cat > "${CONSUMER_DIR}/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.16)
project(cxl_vector_consumer_smoke LANGUAGES CXX)

find_package(cxl_vector CONFIG REQUIRED)

foreach(component cxl_vector core scheduler hnsw nsg converter)
    get_target_property(options cxl_vector::${component} INTERFACE_COMPILE_OPTIONS)
    if(options MATCHES "-m(arch|avx|fma)")
        message(FATAL_ERROR "${component} exports CPU flags: ${options}")
    endif()
endforeach()

add_executable(storage_and_kernels test_storage.cpp)
target_link_libraries(storage_and_kernels PRIVATE cxl_vector::hnsw)
add_executable(consumer_smoke main.cpp facade.cpp)
target_link_libraries(consumer_smoke PRIVATE cxl_vector::cxl_vector)
CMAKE

cat > "${CONSUMER_DIR}/facade.cpp" <<'CPP'
#include <cxl_vector.h>
#include <system_error>

// Exercise a compiled public symbol without allocating an index.
bool check_facade() {
  try {
    auto index = cxl_vector::Index::load_hnsw("", 1);
  } catch (const std::system_error &) {
    return true;
  }
  return false;
}
CPP

cat > "${CONSUMER_DIR}/main.cpp" <<'CPP'
#include "nsg/index.h"
#include "hnsw/index.h"
#include <cxl_vector.h>
#include "nsg/graph_adapter.h"
#include "hnsw/graph_adapter.h"

#if !defined(CXL_VECTOR_HAVE_NUMA) || CXL_VECTOR_HAVE_NUMA != 1
#error "The installed CXL-Vector package must enable NUMA detection for consumers"
#endif

bool check_facade();

int main() {
  if (!check_facade()) return 1;
  constexpr cxl_vector::SearchParams config{10,4};
  using HnswIndex = cxl_vector::hnsw::Index<float>;
  static_assert(sizeof(HnswIndex) > 0);
  static_assert(cxl_vector::SearchParams{50, 32}.effective_width() == 60);
  cxl_vector::nsg::Index index(16, 0, cxl_vector::Metric::L2);
  if (index.dim() != 16) return 1;
  return config.effective_width() == 12 ? 0 : 1;
}
CPP

cmake -S "${CONSUMER_DIR}" -B "${CONSUMER_DIR}/build" \
  -DCMAKE_PREFIX_PATH="${INSTALL_PREFIX}"
cmake --build "${CONSUMER_DIR}/build" -j "${JOBS}"
"${CONSUMER_DIR}/build/consumer_smoke"
"${CONSUMER_DIR}/build/storage_and_kernels"

echo "CXL-Vector package smoke passed: ${INSTALL_PREFIX}"
