#!/usr/bin/env bash
# Run one point per process. Usage is documented in benchmarks/README.md.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build_release}"
RUN_RESULTS_DIR="${RUN_RESULTS_DIR:-${ROOT_DIR}/run_results}"
if [[ $# != 10 ]]; then
  echo "Usage: $0 hnsw|nsg INDEX QUERIES GT f32|u8 l2|ip K WIDTH THREADS ITERS" >&2
  exit 2
fi
binary="${BINARY:-$BUILD_DIR/cxl_vector_benchmark}"
if [[ ! -x "$binary" ]]; then
  echo "Build the benchmark first. Missing executable $binary" >&2
  exit 1
fi

# Leave unspecified nodes to the library's topology and capacity checks.
cpu="${CPU_NODE:-${CXL_VECTOR_CPU_NODE:-${DRAM_NODE:-}}}"
cxl="${CXL_NODE:-${CXL_VECTOR_CXL_NODE:-${MEM_NODE:-}}}"
if [[ "${DRAM_NODE:-$cpu}" != "$cpu" ]]; then
  echo "The benchmark requires CPU and DRAM on the same NUMA node" >&2
  exit 1
fi
binding=()
if [[ -n "$cxl" ]]; then export CXL_VECTOR_CXL_NODE="$cxl"; fi
if [[ -n "${BENCH_CPUS:-}" ]]; then
  binding=(numactl --physcpubind="$BENCH_CPUS")
elif [[ -n "$cpu" ]]; then
  binding=(numactl --cpunodebind="$cpu")
fi
if [[ -n "$cpu" ]]; then
  export CXL_VECTOR_CPU_NODE="$cpu"
  binding+=(--membind="$cpu")
fi
export OMP_NUM_THREADS="$9"

USE_JEMALLOC="${USE_JEMALLOC:-1}"
JEMALLOC_SO="${JEMALLOC_SO:-}"
MALLOC_CONF_STR="${MALLOC_CONF_STR:-background_thread:true,metadata_thp:auto,narenas:56,tcache:true}"
preload=()
if [[ "$USE_JEMALLOC" == 1 ]]; then
  if [[ -z "$JEMALLOC_SO" ]]; then
    JEMALLOC_SO="$(ldconfig -p 2>/dev/null | awk '$1 == "libjemalloc.so.2" && !path {path=$NF} END {print path}' || true)"
  fi
  if [[ ! -f "$JEMALLOC_SO" ]]; then
    echo "Install jemalloc, set JEMALLOC_SO to its full path, or set USE_JEMALLOC=0." >&2
    exit 1
  fi
  JEMALLOC_SO="$(realpath "$JEMALLOC_SO")"
  # A build with only je_malloc can appear in /proc/maps while libc serves malloc.
  if ! nm -D --defined-only "$JEMALLOC_SO" |
      awk '$NF == "malloc" {m=1} $NF == "mallctl" {c=1} END {exit !(m && c)}'; then
    echo "JEMALLOC_SO must export malloc and mallctl. Set USE_JEMALLOC=0 to opt out." >&2
    exit 1
  fi
  if ldd "$binary" | grep -F 'libasan.so' >/dev/null; then
    echo "Use a Release binary without AddressSanitizer for jemalloc measurements." >&2
    exit 1
  fi
  preload=(
    "LD_PRELOAD=$JEMALLOC_SO${LD_PRELOAD:+:$LD_PRELOAD}"
    "LD_LIBRARY_PATH=${JEMALLOC_LD_PATH:-${JEMALLOC_SO%/*}}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "MALLOC_CONF=$MALLOC_CONF_STR"
  )
fi

grep -q '^CMAKE_BUILD_TYPE:STRING=Release$' "$BUILD_DIR/CMakeCache.txt"
mkdir -p "$RUN_RESULTS_DIR"
out="$(mktemp -d "$RUN_RESULTS_DIR/point-XXXXXXXX")"
echo "Run directory $out"
{
  if [[ -e "$ROOT_DIR/.git" ]]; then
    git -C "$ROOT_DIR" rev-parse HEAD
    git -C "$ROOT_DIR" diff HEAD | sha256sum
  fi
  echo "jemalloc_so=$JEMALLOC_SO malloc_conf=$MALLOC_CONF_STR"
  if [[ -f "$binary.revision" ]]; then cat "$binary.revision"; fi
  sha256sum "$binary" "$3" "$4"
  stat -c '%n %s %y' "$2"
  printf '%q ' "$binary" "$@"
  echo
  printf 'cpu=%s dram=%s cxl=%s cpus=%s jemalloc=%s\n' "${cpu:-auto}" "${cpu:-auto}" "${cxl:-auto}" "${BENCH_CPUS:-allowed}" "$USE_JEMALLOC"
  grep -E 'CMAKE_BUILD_TYPE|CMAKE_CXX_FLAGS|CXL_.*PROFILE' "$BUILD_DIR/CMakeCache.txt"
  cat /sys/devices/system/cpu/cpu*/cpufreq/{scaling_governor,energy_performance_preference} 2>/dev/null | sort | uniq -c || true
  cat /sys/devices/system/cpu/intel_pstate/no_turbo /sys/kernel/mm/transparent_hugepage/enabled || true
  ps -eo comm,pcpu --sort=-pcpu | sed -n '1,10p'
} > "$out/meta.txt"
export CXL_BENCH_READY_DIR="$out"
env "${preload[@]}" "${binding[@]}" "$binary" "$@" > "$out/run.log" 2>&1 &
pid=$!
# The runner waits after warmup so /proc sampling cannot affect QPS.
while kill -0 "$pid" 2>/dev/null; do
  if [[ -f "$out/ready" ]]; then
    for f in maps smaps numa_maps status; do
      cat "/proc/$pid/$f" > "$out/$f" 2>/dev/null || true
    done
    touch "$out/go"
    break
  fi
  sleep 0.01
done
status=0
wait "$pid" || status=$?
cat "$out/run.log"
if [[ "$status" == 0 && "$USE_JEMALLOC" == 1 ]] &&
    ! grep -Fq -- "$JEMALLOC_SO" "$out/maps"; then
  echo "The benchmark did not map the selected jemalloc library." >&2
  exit 1
fi
exit "$status"
