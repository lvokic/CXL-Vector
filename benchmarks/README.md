# Comparing HNSW and NSG

Start with [Run SIFT1M end to end](../README.md#run-sift1m-end-to-end).
It downloads the ANN-Benchmarks dataset, builds both native graphs, and
converts both to FP32. Keep the printed `$d` path. To resume
later, set `d` to that same directory. Run all commands from the repository root.

## Choose CPU and memory nodes

```bash
numactl --hardware
```

By default, the library picks a compute node within the process CPU affinity
and a CPU-less memory node. It prefers the shortest NUMA distance, then the
largest memory capacity. Check free memory before converting a large index.
The capacity check uses total memory.
For a local run without NUMA binding, use `CXL_VECTOR_MEMORY=dram`
and unset all node overrides. The benchmark then reports
`[placement] dram=-1 cxl=-1`. Keep these results separate from tiered runs.

HNSW and NSG use [CxlAllocator](../include/memory/allocator.h) to map
index segments. Each index owns its mappings and releases them on destruction.
The benchmark prints the nodes selected by `Index::numa_nodes()` on the
`[placement]` line. A selected node can have zero allocated bytes.
Check the process NUMA maps for actual page placement.

The example below uses four logical CPUs on node 0 and CXL memory on
node 2. Adjust these values to your host. Keep the CPU and DRAM on the
same node. `BENCH_CPUS` controls the CPU list for `scripts/benchmark.sh`.

```bash
unset CXL_VECTOR_MEMORY
export CXL_VECTOR_CPU_NODE=0 CXL_VECTOR_CXL_NODE=2 BENCH_CPUS=0-3
threads=4
```

jemalloc handles general heap allocations. The index allocator uses `mmap`
and `mbind` directly. The launcher uses `ldconfig` to locate jemalloc and
`nm` to check its symbols.
For a custom installation, set `JEMALLOC_SO` to the full library path.
The library must export `malloc` and `mallctl`. Set `USE_JEMALLOC=0` to skip
preloading. Use the same allocator in all runs that you compare.

## Run one point

The arguments are backend, index, queries, ground truth, dtype, metric,
K, search width, workers and timed iterations. Set width to HNSW `ef` or
NSG `L`. Both engines raise the width to at least `ceil(1.2 * K)`.
Patience is disabled. For K of 10, 50 and 100, the rerank limits are
12, 60 and 120.

```bash
scripts/benchmark.sh hnsw "$d/index.cxl_hnsw" "$d/queries.fbin" "$d/gt.ibin" f32 l2 10 32 "$threads" 60
```

For a 56-thread run on a compute node with logical CPUs `0-27,56-83`,
run `export BENCH_CPUS=0-27,56-83` and set `threads=56` before the command.

## Compare FP32 indexes

Use the same queries and ground truth for both backends. Each ground-truth
row must contain at least K IDs.

```bash
for k in 10 50 100; do
  scripts/benchmark.sh hnsw "$d/index.cxl_hnsw" "$d/queries.fbin" "$d/gt.ibin" f32 l2 "$k" 128 "$threads" 5
  scripts/benchmark.sh nsg "$d/index.cxl_nsg" "$d/queries.fbin" "$d/gt.ibin" f32 l2 "$k" 128 "$threads" 5
done
```

A common search width can yield different recall across backends.
For throughput comparisons, choose widths that reach the same recall target.

## Read the results

- Check the selected kernels on the `[simd]` line in `run.log`.
  For example, `fp32=avx512 bytes=avx_vnni` means 512-bit floating-point
  operations and 256-bit VNNI byte operations. An FP32 index uses both
  during SQ8 traversal and exact reranking.

- Each xbin file starts with two little-endian uint32 values for rows and
  columns. A contiguous row-major matrix follows. Ground truth contains
  uint32 IDs, optionally followed by a float32 distance matrix.
- Use matching float32 queries for `f32` and uint8 queries for `u8`.
  Float indexes support L2 and inner product (`ip`). Byte indexes require L2.
- The runner warms up once. It divides all timed queries by total wall time.
  Index loading, page snapshots, recall and logging are outside the timer.
  `amortized_us_per_query` is the reciprocal of throughput in microseconds.
- The library measures worker service times on a separate pass. These
  samples exclude time waiting in a request queue. Check the sample count
  before interpreting the 99.9th percentile.
- Recall counts each returned ID once against the first K ground-truth IDs.
  The label hash covers the ordered output of the last timed iteration.
- Inspect `run_results/point-*/` for settings, iteration times, allocator
  mappings, page coverage and NUMA placement. A successful madvise call
  alone does not establish huge-page coverage.

## Python and raw vectors

To build HNSW from raw vectors, enable [optional HNSW construction](../README.md#optional-hnsw-construction)
for the C++ benchmark and the [Python bindings](../README.md#python-bindings).
Skip construction when you already have a compact index. Both default runners
support `run`. Install `h5py` for HDF5 input. Use a new path for each output index.

```bash
python3 -m pip install h5py
data=data/sift1m
source_file="$data/sift-128-euclidean.hdf5"
python3 python/run_persistence.py build "$source_file" "$data/python.cxl_hnsw" --M 16 --efc 200
python3 python/run_persistence.py run "$source_file" "$data/python.cxl_hnsw" --ef 32 --k 10 --threads 56 --iters 3
```

For both raw-vector runners, `--threads 0` selects all available CPUs on
the compute node. The result line reports the selected thread count.

If you have separate TEXMEX files, both runners accept them directly.
The commands below assume you have the base, query and ground-truth files
in `data/sift1m`. Each record starts with a little-endian
int32 dimension. The coordinates are float32 in `.fvecs` or uint8 in `.bvecs`.
The raw-vector builders convert bytes to FP32. Use the native converter to
keep a uint8 index. Ground truth in `.ivecs` contains int32 IDs per query.

```bash
data=data/sift1m
base="$data/sift_base.fvecs"
query="$data/sift_query.fvecs"
gt="$data/sift_groundtruth.ivecs"
python3 python/run_persistence.py build "$base" "$data/raw.cxl_hnsw" --M 16 --efc 200
python3 python/run_persistence.py run "$query" "$data/raw.cxl_hnsw" --groundtruth "$gt" --ef 32 --k 10 --threads 56 --iters 3

binary=build_release/updates-enabled/cxl_vector_binary_benchmark
"$binary" build "$base" "$data/cpp.cxl_hnsw" --M 16 --efc 200
"$binary" run "$query" "$gt" "$data/cpp.cxl_hnsw" --ef 32 --k 10 --threads 56 --iters 3
```

## Optional uint8 conversion

For SIFT1M, add `--uint8` to the [preparation command](../README.md#2-build-hnsw-and-prepare-nsg-inputs)
in a fresh directory. Continue through the native NSG build.
The option also writes `base.u8bin` and `queries.u8bin`. It requires
integer coordinates in the range 0 to 255. Keep fractional vectors in FP32.

The repacker preserves HNSW labels and edges while changing the vector
encoding. For NSG, reuse the same graph with the byte base matrix.
Both searches use byte queries and the original ground truth.

```bash
convert=build_release/cxl_vector_convert
build_release/hnsw_native_float_to_uint8_repacker "$dim" "$d/index.hnsw" "$d/index-u8.hnsw"
"$convert" hnsw u8 l2 "$dim" "$d/index-u8.hnsw" "$d/index-u8.cxl_hnsw"
"$convert" nsg u8 l2 "$d/index.nsg" "$d/base.u8bin" "$d/index-u8.cxl_nsg"

scripts/benchmark.sh hnsw "$d/index-u8.cxl_hnsw" "$d/queries.u8bin" "$d/gt.ibin" u8 l2 10 32 "$threads" 5
scripts/benchmark.sh nsg "$d/index-u8.cxl_nsg" "$d/queries.u8bin" "$d/gt.ibin" u8 l2 10 32 "$threads" 5
```

HNSW scores byte vectors directly in DRAM and skips the second distance
pass. NSG reranks with byte vectors in CXL memory. For in-memory HNSW
conversion, pass `DataType::UInt8` to `Converter::from_hnswlib` in C++ or
`dtype=np.uint8` to `Index.from_hnswlib` in Python.

## BigANN

Get the base vectors, queries and matching ground truth from
[Big ANN Benchmarks](https://big-ann-benchmarks.com/neurips21.html).
For a native uint8 HNSW graph, set `HNSW` to its path. Use the converter
directly. The dimension is 128 for BigANN.

```bash
OMP_NUM_THREADS=32 build_release/cxl_vector_convert hnsw u8 l2 128 "$HNSW" bigann.cxl_hnsw
```

Start with a native NSG graph and the matching xbin base in original ID
order. The converter maps the input files read-only. Keep them unchanged
until conversion finishes. Allow space for the output layout, the graph
and codes in DRAM, the CSR offset table and the raw vectors in CXL memory.
A billion 128-dimensional byte vectors alone require 128 GB before alignment.

```bash
LAYOUT=bigann.cxl_nsg
build_release/cxl_vector_convert nsg u8 l2 "$GRAPH" "$BASE" "$LAYOUT"
for k in 10 50 100; do
  scripts/benchmark.sh nsg "$LAYOUT" "$QUERY" "$GT" u8 l2 "$k" 128 4 30
done
```

The loader accepts the existing float32 layout (v1) and native uint8
layout (v2). Conversion preserves self-loops and neighbor order. Supply the
native `.nsg` file. The intermediate k-nearest-neighbor `.graph` file has a
different format.
