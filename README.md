# CXL-Vector

CXL-Vector is a C++20 library for approximate nearest neighbor search.
It supports HNSW and NSG, native index conversion, and batch search from C++ or Python.

[Build](#build-on-linux) · [Datasets](#datasets) · [Run SIFT1M](#run-sift1m-end-to-end) · [Convert an index](#convert-a-native-index) · [C++ API](#search-api) · [Python](#python-bindings)

HNSW and NSG support FP32 vectors with L2 distance or inner product.
By default, the library keeps the graph and compact codes in DRAM.
It uses SQ8 scores to traverse the graph and reranks candidates with the
original FP32 vectors in CXL memory.

The [distance kernels](include/distance/) also include standalone
[SQ4](include/distance/sq4/) and [TurboQuant](include/distance/turboquant/) implementations.
The low-level HNSW storage API also supports SSD-backed FP32 vectors.
Set `config.placement.vec_ssd_path` on `cxl_vector::hnsw::Storage::Config`
to a dedicated scratch file. Initialization resizes the file and writes
the vectors through a memory map. Reads use `O_DIRECT` when the direct
open succeeds. Set `config.placement.vec_ssd_mmap_read = true` to read
through the mapping. Leave the path empty and set `vec_in_dram = true`
to keep raw vectors in DRAM.

## Build on Linux

Use GCC 11+ or Clang 14+ with C++20 on Linux x86-64, CMake 3.16+, OpenMP
and libnuma. C++ and Python select distance kernels automatically at runtime.
AVX-512 and VNNI are optional.
Tiered search needs a compute node with local DRAM and a CPU-less CXL
memory node. Allow memory binding if you run in a container.
The default `tiered` mode fails if it cannot select a matching pair.

For local use without CXL, run the following commands before conversion
or search. Both backends then follow the process memory policy without
changing CPU affinity or binding memory. `numa_nodes()` returns `{-1, -1}`.

```bash
unset CXL_VECTOR_CPU_NODE CXL_VECTOR_CXL_NODE
export CXL_VECTOR_MEMORY=dram
```

Use `unset CXL_VECTOR_MEMORY` to restore the default for new processes.
The library caches the selection on first use.

HNSW and NSG [select kernels](include/distance/simd/dispatch.h) for SQ8 scoring and candidate filtering once per batch. Both use the first supported kernel for each operation.

| Operation | Priority from highest to lowest |
| --- | --- |
| FP32 L2, inner product and candidate filtering | AVX-512F → AVX2 + FMA → SSE2 → scalar |
| SQ8 and preloaded SQ4 dot products, uint8 L2 | AVX-512 VNNI → AVX-VNNI (256-bit) → AVX-512BW → AVX2 → scalar |

The byte kernels prefer a VNNI dot product over a wider multiply-add sequence.
For example, a CPU with AVX-512BW and 256-bit AVX-VNNI but no AVX-512 VNNI
uses AVX-512 for FP32 and 256-bit VNNI for byte operations. Short tails may
use scalar code. Both benchmarks log the selected kernels before warmup.

The installed CMake targets do not add CPU instruction flags to consumer builds.
TurboQuant uses its compile-time feature checks and portable implementation.

Install the build tools and the dependencies for the SIFT1M example on Ubuntu.
Only the upstream NSG builder needs Boost and tcmalloc.

```bash
sudo apt-get install git curl build-essential cmake ninja-build libnuma-dev numactl \
  libjemalloc2 python3-dev python3-venv libboost-dev libgoogle-perftools-dev
```

Run these commands from the repository root. Keep the same shell for the
remaining steps. The build includes the converter and benchmark executables.

```bash
cmake -S . -B build_release -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCXL_VECTOR_BUILD_BENCHMARKS=ON -DCXL_VECTOR_BUILD_CONVERTERS=ON
cmake --build build_release -j4
numactl --hardware
```

## Datasets

[ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks#data-sets)
provides HDF5 files with base vectors, queries and ground-truth neighbors.
The preparation script reads dense L2 datasets and writes FP32 by default.

| Download | Base vectors | Dimensions | Queries |
| --- | ---: | ---: | ---: |
| [SIFT1M](https://ann-benchmarks.com/sift-128-euclidean.hdf5) | 1,000,000 | 128 | 10,000 |
| [GIST1M](https://ann-benchmarks.com/gist-960-euclidean.hdf5) | 1,000,000 | 960 | 1,000 |
| [MNIST](https://ann-benchmarks.com/mnist-784-euclidean.hdf5) | 60,000 | 784 | 10,000 |
| [Fashion-MNIST](https://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5) | 60,000 | 784 | 10,000 |

To use another file from the table, set `source_file` to its local path
and `dim` to its dimension. Start at [step 2](#2-build-hnsw-and-prepare-nsg-inputs).

For 100M and 1B datasets, see [Big ANN Benchmarks](https://big-ann-benchmarks.com/neurips21.html).
Use ground truth for the exact base size and query set. These downloads
use separate binary files. The HDF5 preparation script cannot read them.

## Run SIFT1M end to end

This example builds both indexes on the same 1,000,000 base vectors and
evaluates them on 10,000 queries. Each vector has 128 dimensions. Allow
about 8 GB of free disk space for the data, intermediate files and indexes.
If you already have a native index, see [Convert a native index](#convert-a-native-index).

### 1. Download SIFT1M

Check that `sha256sum` prints `OK` before continuing.

```bash
mkdir -p data/sift1m
source_file=data/sift1m/sift-128-euclidean.hdf5
dim=128
if [ ! -f "$source_file" ]; then
  curl -fL --retry 3 -C - -o "$source_file.part" https://ann-benchmarks.com/sift-128-euclidean.hdf5 &&
    mv "$source_file.part" "$source_file"
fi
echo "dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984  $source_file" | sha256sum -c -
```

### 2. Build HNSW and prepare NSG inputs

[prepare_hdf5.py](benchmarks/prepare_hdf5.py) builds `index.hnsw` with
[hnswlib](https://github.com/nmslib/hnswlib) using L2, `M=16` and
`ef_construction=200`. It writes FP32 vectors to `base.fbin` and
`queries.fbin`. It saves ground-truth IDs in `gt.ibin`.

```bash
python3 -m venv build_release/venv
build_release/venv/bin/python -m pip install numpy h5py hnswlib==0.8.0
d=$(mktemp -d "$(dirname "$source_file")/run-XXXXXXXX")
echo "$d"
threads=8
build_release/venv/bin/python benchmarks/prepare_hdf5.py "$source_file" "$d" \
  --threads "$threads" --nsg-inputs
```

`--nsg-inputs` also writes `base.fvecs` and `knn.graph`. The script queries
HNSW with `ef=256` for each base row and keeps 200 neighbors excluding the
row itself. For HNSW alone, omit this option and skip the NSG commands.

### 3. Build native NSG

Build the [upstream NSG tool](https://github.com/ZJULearning/nsg) at a pinned
revision. It prunes the intermediate neighbor graph and connects the result.
The three construction parameters below are `L=100`, `R=32` and `C=400`.

```bash
git clone https://github.com/ZJULearning/nsg.git "$d/nsg-src"
git -C "$d/nsg-src" checkout --detach 5ec8fadf6af71b6b48a486bbaa28c8b7cae34275
CMAKE_POLICY_VERSION_MINIMUM=3.5 cmake -S "$d/nsg-src" -B "$d/nsg-build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$d/nsg-build" --target test_nsg_index -j4
OMP_NUM_THREADS="$threads" "$d/nsg-build/tests/test_nsg_index" \
  "$d/base.fvecs" "$d/knn.graph" 100 32 400 "$d/index.nsg"
```

### 4. Convert and query FP32 indexes

HNSW stores the vectors in `index.hnsw`. NSG stores edges in `index.nsg`
and needs `base.fbin` in the same row order. Pass the final `.nsg` file
to the converter. The `.graph` file is input to the NSG builder only.

```bash
convert=build_release/cxl_vector_convert
"$convert" hnsw f32 l2 "$dim" "$d/index.hnsw" "$d/index.cxl_hnsw"
"$convert" nsg f32 l2 "$d/index.nsg" "$d/base.fbin" "$d/index.cxl_nsg"

scripts/benchmark.sh hnsw "$d/index.cxl_hnsw" "$d/queries.fbin" "$d/gt.ibin" f32 l2 10 32 "$threads" 5
scripts/benchmark.sh nsg "$d/index.cxl_nsg" "$d/queries.fbin" "$d/gt.ibin" f32 l2 10 32 "$threads" 5
```

Each benchmark requests 10 neighbors with search width 32 and times five
passes after warmup. For SIFT1M, check `[RESULT]` for `queries=10000`, `rerank=12`,
`recall@10` and `qps`. The separate `[service]` line reports latency.
The launcher uses jemalloc by default. See the [benchmark guide](benchmarks/README.md)
for allocator selection, CPU binding and repeated runs.

Reuse the saved indexes to repeat a measurement. Parallel builds can
produce different graphs. For a new build, create another empty `$d`.

## Search API

One live `Index` per process owns the worker pool. The first nonempty search
starts the pool. Concurrent `search` and `search_into` calls on the same index
queue at the batch boundary. Workers process rows in parallel within each batch.
Search width is local to each request. Changing `threads` resizes the pool
between batches. Use separate output buffers for simultaneous requests.

Wait for all callers to return before moving or destroying an index. Destruction
joins the workers. Destroy the index before loading another one. Applications
using `Index` should leave `Scheduler::setup` and `Scheduler::teardown` to the
library. Low-level scheduler callbacks cannot start nested batches or resize the pool.

Both serving indexes are read-only. HNSW traversal can use a deleted node
to reach its neighbors. Results exclude deleted nodes. Serving does not
allocate a reverse label map or per-node update locks.

```cpp
#include <cxl_vector.h>

void search(const float *queries, std::size_t count) {
  auto index = cxl_vector::Index::load_nsg("vectors.cxl_nsg");
  cxl_vector::SearchParams params{.k = 10, .search_width = 64, .threads = 4};
  std::vector<std::int64_t> labels(count * params.k);
  index.search_into(queries, count, params, labels.data());
}
```

Supply contiguous row-major queries of the index dtype and dimension.
Reuse the label buffer across batches. Pass an optional `float*` after the
labels to receive distances. Both output buffers need `count * k` entries.
The allocating `index.search()` convenience method keeps its original NSG
behavior and returns labels only. Python returns `(labels, None)` for NSG.
When fewer than `k` results exist, the library fills missing labels with
`-1` and missing distances with positive infinity.

`Index::save` writes a temporary file in the destination directory, then
atomically replaces the target after the write, data sync and close succeed.
Allow enough space for both copies when replacing a regular file.
The converter CLI still requires a new output path.

HNSW and NSG share a candidate budget of `ceil(6 * k / 5)`. For K of 10,
50 and 100 the limits are 12, 60 and 120. The engines raise the search
width to at least this budget and use the available candidates if fewer
remain. Patience is disabled. The normal frontier stop condition still
applies.

## Install the C++ package

The default build includes the library and converter. The following
commands use a separate build directory so the benchmark options stay local.

```bash
cmake -S . -B build_release/package -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build_release/package -j4
cmake --install build_release/package
```

Include `<cxl_vector.h>` and link `cxl_vector::cxl_vector` for the public API.
The target links the compiled `Index` implementation and both backends.
When migrating low-level code, use `<hnsw/index.h>` or `<nsg/index.h>`.
The query library and converter build without the hnswlib submodule.
The installed package excludes the optional builder.
The individual targets are `cxl_vector::core`, `cxl_vector::scheduler`,
`cxl_vector::hnsw` and `cxl_vector::nsg`.

```cmake
find_package(cxl_vector CONFIG REQUIRED)

add_executable(my_ann_app main.cpp)
target_link_libraries(my_ann_app PRIVATE cxl_vector::cxl_vector)
```

Run these commands from the consumer project directory.

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH="$HOME/.local"
cmake --build build -j"$(nproc)"
```

## Convert a native index

The default build includes `cxl_vector_convert`.
Set `-DCXL_VECTOR_BUILD_CONVERTERS=OFF` for a library-only build.
Conversion uses the same NUMA placement as the search API. Choose a new
output path and keep the input files unchanged during conversion.

```text
cxl_vector_convert hnsw f32 l2|ip DIM INPUT.hnsw OUTPUT.cxl_hnsw
cxl_vector_convert nsg  f32 l2|ip GRAPH.nsg BASE.fbin OUTPUT.cxl_nsg
```

- HNSW input uses the 64-bit Linux hnswlib `saveIndex` format. Supply the
  original dimension, metric and vector type. The file omits these fields.
  New `.cxl_hnsw` files record the metric. When loading an older file without
  a metric tag, supply the original metric. The loader cannot check it.
  Use unique external labels from `0` through `INT64_MAX` and no marked
  deletions.
- NSG input uses the final native `.nsg` graph and a base matrix in graph ID
  order. The xbin header contains two little-endian uint32 values for row
  count and dimension. Row-major vectors follow. Conversion preserves neighbor
  order and self-loops.
- Load FP32 indexes with `Index::load_hnsw` or `Index::load_nsg`.
- For C++ conversion, include `<cxl_vector_converter.h>` and link
  `cxl_vector::converter`. Call `cxl_vector::Converter::from_hnswlib(path, dim)`
  or `cxl_vector::Converter::from_nsg(path, base, count, dim)`. Both return
  an `Index`. Call `index.save(output_path)` to persist it.
- Python retains `Index.from_hnswlib(path, dim)` and `Index.from_nsg(path, base)`.

### Reuse HNSW level 0

The optional `nsg-from-hnsw` mode stores HNSW level 0 in an NSG-compatible layout.
The HNSW labels must be a permutation of the base row IDs. The converter
remaps the entry point and neighbors without pruning the graph. For native NSG
construction, use [the upstream builder](#3-build-native-nsg).

```bash
build_release/cxl_vector_convert nsg-from-hnsw f32 l2 "$d/index.hnsw" "$d/base.fbin" "$d/level0.cxl_nsg"
```

## Source layout

Use [`<cxl_vector.h>`](include/cxl_vector.h) for the public C++ API.
[`SearchParams`](include/cxl_vector_types.h) defines the search width,
thread count and reranking budget. [`src/index.cpp`](src/index.cpp) dispatches
each batch to the selected backend. Applications need no graph or SIMD headers.

| Component | HNSW | NSG |
| --- | --- | --- |
| Read-only index | [index.h](include/hnsw/index.h) | [index.h](include/nsg/index.h) |
| Graph traversal | [graph_adapter.h](include/hnsw/graph_adapter.h) | [graph_adapter.h](include/nsg/graph_adapter.h) |
| Batch search | [search.cpp](src/hnsw/search.cpp) | [search.cpp](src/nsg/search.cpp) |
| Graph and vector storage | [storage.cpp](src/hnsw/storage.cpp) | [storage.cpp](src/nsg/storage.cpp) |
| Compact file I/O | [persistence.cpp](src/hnsw/persistence.cpp) | [persistence.cpp](src/nsg/persistence.cpp) |
| Native input conversion | [hnsw.cpp](tools/convert/hnsw.cpp) | [nsg.cpp](tools/convert/nsg.cpp) |

HNSW descends the upper layers before searching level 0. NSG seeds its
frontier from the entry node and its neighbors. Both backends accept contiguous
rows through `search_into` and write results directly into caller buffers.
Both support FP32 for L2 and inner product, and uint8 for L2.
HNSW selects the distance type when it opens the graph. NSG reads the
vector type from the stored layout and checks each query batch against it.

- [Search](include/search/) handles batch execution, candidate filtering and reranking.
- The [scheduler](include/scheduler.h) owns the [worker pool](src/scheduler.cpp).
- [Utilities](include/utils/) provide heaps, Bloom filters, parallel loops and file I/O.
- [Memory management](include/memory/) handles NUMA binding and allocation.
- The [converter CLI](tools/convert/main.cpp) parses arguments and saves the index.
  C++, Python and the CLI share the [conversion library](tools/convert/cxl_vector_converter.h).
- [Offline HNSW code](updates/) contains construction and graph editing.
  The default build excludes this directory.

Each worker reuses [query buffers](include/search/query_state.h) for the
frontier, candidate heap, pending IDs, visited filter and [quantized query](include/distance/quantized_query.h).
Both backends use the same [SQ8 scorer](include/distance/sq8/distance.h).
The [FP32 reranker](include/search/rerank.h) replaces approximate scores in
the candidate buffer with exact distances. Both backends share result writing.
HNSW uses a heap for final selection. NSG partitions the candidates and sorts
the best K. Equal distances can produce different label orders.

## Verification

The deployment smoke test builds and installs the package with tests disabled.
It checks the installed converter and runs a separate CMake consumer.

```bash
scripts/release/package_smoke.sh
```

Enable the test and converter targets to check both native formats.
The `test_simd` executable checks every supported tier against scalar references.
The converter test uses Python 3. Enabling the benchmark adds query checks
against the converted files. The C++ tests do not require HDF5.

```bash
cmake -S . -B build_release -DCMAKE_BUILD_TYPE=Release \
  -DCXL_VECTOR_BUILD_TESTS=ON -DCXL_VECTOR_BUILD_CONVERTERS=ON -DCXL_VECTOR_BUILD_BENCHMARKS=ON
cmake --build build_release -j4
OMP_NUM_THREADS=4 ctest --test-dir build_release --output-on-failure
```

Without CXL hardware, run
`ctest --test-dir build_release -LE cxl --output-on-failure`.
This includes FP32 conversion, persistence and concurrent queries for both
backends in DRAM. Run only those two tests with
`ctest --test-dir build_release -L dram --output-on-failure`.
Run the full suite in tiered mode to check CXL placement.

## Python bindings

The default extension supports queries and native conversion for both backends.
Install the Python development headers
and pip for your interpreter. On Ubuntu, use `python3-dev` and `python3-pip`.

```bash
python3 -m pip install numpy pybind11 setuptools
(cd python && python3 setup.py build_ext --inplace)
```

Among the Python commands, only `run_persistence.py run` preloads jemalloc
by default. Install `libjemalloc2`, set `JEMALLOC_SO` to its path, or set
`USE_JEMALLOC=0` to use the system allocator.
The bindings, tests and build command work without it.

```bash
python3 python/test_bindings.py
python3 python/run_persistence.py --help
```

## Optional HNSW construction

Only construction from raw FP32 vectors needs the hnswlib submodule.
Use a separate build directory for this extension.

```bash
git submodule update --init third_party/hnswlib
cmake -S . -B build_release/updates-enabled -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCXL_VECTOR_BUILD_UPDATES=ON -DCXL_VECTOR_BUILD_BENCHMARKS=ON
cmake --build build_release/updates-enabled --target cxl_vector_binary_benchmark -j4
```

Inside the source tree, link `cxl_vector_updates`, include `<build.h>` and call
`cxl_vector::Builder::build_hnsw(data, count, dim)`. This option enables the
binary benchmark's `build` command. The `run` command works in both builds.

To enable Python's `Index.build_hnsw`, rebuild the extension after initializing
the submodule. Use `--force` whenever you switch modes.

```bash
(cd python && CXL_VECTOR_BUILD_UPDATES=1 python3 setup.py build_ext --inplace --force)
```

See [SIFT1M with Python and raw vectors](benchmarks/README.md#python-and-raw-vectors)
for the HDF5 and TEXMEX workflows.
