"""Smoke test for the `cxl_vector` pybind11 extension.

Each subprocess uses at most one live Index at a time.

Run directly:
    cd python && python3 test_bindings.py
"""
from pathlib import Path
import subprocess
import sys


_HNSW_SEARCH = r"""
import sys
from pathlib import Path
import numpy as np
import cxl_vector

folder = Path(sys.argv[1])
path = str(folder / "index.cxl_hnsw")
if hasattr(cxl_vector.Index, "build_hnsw"):
    n, dim, k = 2000, 32, 10
    data = np.random.default_rng(42).random((n, dim), dtype=np.float32)
    expected = np.arange(n)
else:
    raw = folder / "base.xbin"
    n, dim = map(int, np.fromfile(raw, dtype=np.uint32, count=2))
    data = np.fromfile(raw, dtype=np.float32, offset=8).reshape(n, dim)
    expected = np.arange(n) + 1000
    k = 4

if sys.argv[2] == "load":
    index = cxl_vector.Index.load_hnsw(path, dim)
elif hasattr(cxl_vector.Index, "build_hnsw"):
    index = cxl_vector.Index.build_hnsw(data, metric="l2")
else:
    index = cxl_vector.Index.from_hnswlib(str(folder / "input.hnsw"), dim)
assert index.backend == cxl_vector.Backend.HNSW, index.backend
assert index.metric == cxl_vector.Metric.L2, index.metric
assert index.dim == dim, index.dim
assert index.size == n, index.size
assert len(index) == n

nq = min(200, n)
queries = data[:nq]
labels, distances = index.search(queries, k=k, search_width=64)
assert labels.shape == (nq, k), labels.shape
assert labels.dtype == np.int64, labels.dtype
assert distances is not None
assert distances.shape == (nq, k), distances.shape
assert distances.dtype == np.float32, distances.dtype

hits = sum(1 for q in range(nq) if expected[q] in labels[q])
recall = hits / nq
print(f"[hnsw] self-recall@{k} = {recall:.3f}")
assert recall > 0.95, f"HNSW self-recall too low: {recall:.3f}"

# error-path checks: dtype / shape / contiguity validation.
try:
    index.search(data[:5].astype(np.float64))
    raise AssertionError("expected ValueError for wrong dtype")
except ValueError:
    pass

try:
    index.search(data[:5, : dim - 1])
    raise AssertionError("expected ValueError for wrong dim")
except ValueError:
    pass

try:
    index.search(data[:5].T)  # transposed view -> not C-contiguous
    raise AssertionError("expected ValueError for non-contiguous array")
except ValueError:
    pass

if sys.argv[2] == "save":
    index.save(path)
print("HNSW_OK")
"""


# NSG path: build a tiny chain-graph NSG over a line dataset (vector i is all
# i's, so the +/-4 neighbour chain is navigable), convert it and search.
_NSG_FROM = r"""
import struct, sys
import numpy as np
import cxl_vector

dtype = np.dtype(sys.argv[-1])
N, DIM = 224, 37
data = np.repeat(np.arange(N, dtype=dtype)[:, None], DIM, axis=1)
assert [cxl_vector.rerank_budget(k) for k in (10, 50, 100)] == [12, 60, 120]

layout_path, nsg_path = sys.argv[1], sys.argv[2]
with open(nsg_path, "wb") as f:
    f.write(struct.pack("I", 8))       # width
    f.write(struct.pack("I", N // 2))  # entry
    for i in range(N):
        nb = [i + d for d in range(-4, 5) if d != 0 and 0 <= i + d < N]
        f.write(struct.pack("I", len(nb)))
        f.write(struct.pack(f"{len(nb)}I", *nb))

index = cxl_vector.Index.from_nsg(nsg_path, data, metric="l2")
assert index.backend == cxl_vector.Backend.NSG, index.backend
assert index.dim == DIM, index.dim

labels, distances = index.search(data, k=4, search_width=64)
assert labels.shape == (N, 4), labels.shape
assert distances is None, "NSG search should return distances=None"
recall = sum(1 for q in range(N) if q in labels[q]) / N
print(f"[nsg] self-recall@4 = {recall:.3f}")
assert recall > 0.95, f"NSG self-recall too low: {recall:.3f}"
index.save(layout_path)
print("FROM_NSG_OK")
"""


_NSG_LOAD = r"""
import sys
import numpy as np
import cxl_vector

dtype = np.dtype(sys.argv[-1])
N, DIM = 224, 37
data = np.repeat(np.arange(N, dtype=dtype)[:, None], DIM, axis=1)
assert [cxl_vector.rerank_budget(k) for k in (10, 50, 100)] == [12, 60, 120]

index = cxl_vector.Index.load_nsg(sys.argv[1], metric="l2")
assert index.backend == cxl_vector.Backend.NSG
assert index.dim == DIM
labels, _ = index.search(data, k=4, search_width=64)
recall = sum(1 for q in range(N) if q in labels[q]) / N
print(f"[nsg reloaded] self-recall@4 = {recall:.3f}")
assert recall > 0.95, f"reloaded NSG self-recall too low: {recall:.3f}"
print("LOAD_NSG_OK")
"""


def run_child(script: str, *args: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", script, *args],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"child process failed (exit {proc.returncode})")
    print(proc.stdout, end="")
    return proc.stdout


def main() -> None:
    import os
    import tempfile
    import runpy

    print("=== HNSW search and persistence ===")
    with tempfile.TemporaryDirectory() as folder:
        converter_test = Path(__file__).resolve().parents[1] / "tests" / "test_converter.py"
        runpy.run_path(str(converter_test))["fixture"](Path(folder), "f32")
        for mode in ("save", "load"):
            out = run_child(_HNSW_SEARCH, folder, mode)
            assert "HNSW_OK" in out

    print("=== NSG from_nsg + load_nsg (separate subprocesses) ===")
    lfd, layout = tempfile.mkstemp(suffix=".cxl_nsg", dir="/tmp")
    os.close(lfd)
    os.remove(layout)
    nfd, nsg = tempfile.mkstemp(suffix=".nsg", dir="/tmp")
    os.close(nfd)
    os.remove(nsg)
    try:
        for dtype in ("float32", "uint8"):
            out = run_child(_NSG_FROM, layout, nsg, dtype)
            assert "FROM_NSG_OK" in out
            out = run_child(_NSG_LOAD, layout, dtype)
            assert "LOAD_NSG_OK" in out
    finally:
        for p in (layout, nsg):
            if os.path.exists(p):
                os.remove(p)

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
