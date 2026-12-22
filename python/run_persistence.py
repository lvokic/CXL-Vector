#!/usr/bin/env python3
"""Build and benchmark a persisted CXL-HNSW index through the Python facade.

The runner accepts either an ann-benchmarks HDF5 dataset or a raw vector file:

    python3 run_persistence.py build <base.{hdf5,h5,fvecs,bvecs}> <index.cxl_hnsw>
    python3 run_persistence.py run <query.{hdf5,h5,fvecs,bvecs}> <index.cxl_hnsw>
        [--groundtruth <neighbors.ivecs>] [--ef 64] [--k 10] [--threads 0]
        [--iters 3] [--query-limit 0]

For HDF5 input, ``build`` reads ``train`` and ``run`` reads ``test`` plus
``neighbors``.  For raw input, ``build`` consumes ``.fvecs`` or ``.bvecs``;
``run`` consumes query vectors plus an ``.ivecs`` ground-truth file.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import os
import time

import numpy as np

from vector_io import load_ivecs, load_vectors


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def _bindings():
    try:
        import cxl_vector
    except ImportError as exc:
        raise RuntimeError(
            "unable to import cxl_vector; build the extension first with "
            "'(cd python && python3 setup.py build_ext --inplace)'"
        ) from exc
    return cxl_vector


def _metric(name: str):
    cxl_vector = _bindings()
    try:
        return {"l2": cxl_vector.Metric.L2, "ip": cxl_vector.Metric.IP}[name.lower()]
    except KeyError as exc:
        raise ValueError("metric must be 'l2' or 'ip'") from exc


def _is_hdf5(path: Path) -> bool:
    return path.suffix.lower() in {".h5", ".hdf5"}


def _h5py():
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "HDF5 input requires h5py; install it with 'python3 -m pip install h5py', "
            "or use .fvecs/.bvecs input"
        ) from exc
    return h5py


def _load_build_vectors(source: Path) -> np.ndarray:
    if not _is_hdf5(source):
        return load_vectors(source)
    with _h5py().File(source, "r") as dataset:
        if "train" not in dataset:
            raise KeyError(f"HDF5 dataset has no 'train' matrix: {source}")
        return np.ascontiguousarray(dataset["train"][:], dtype=np.float32)


def _load_run_data(
    source: Path, groundtruth: Path | None, k: int, query_limit: int
) -> tuple[np.ndarray, np.ndarray]:
    if _is_hdf5(source):
        if groundtruth is not None:
            raise ValueError("--groundtruth is only valid for .fvecs/.bvecs input")
        with _h5py().File(source, "r") as dataset:
            if "test" not in dataset or "neighbors" not in dataset:
                raise KeyError(
                    f"HDF5 dataset requires 'test' and 'neighbors' matrices: {source}"
                )
            queries = np.ascontiguousarray(dataset["test"][:], dtype=np.float32)
            neighbors = dataset["neighbors"]
            if queries.ndim != 2 or neighbors.ndim != 2:
                raise ValueError("HDF5 test and neighbors must be 2D matrices")
            if not np.issubdtype(neighbors.dtype, np.integer):
                raise ValueError("HDF5 neighbor labels must be integers")
            if neighbors.shape[1] < k:
                raise ValueError(
                    f"HDF5 ground truth has only {neighbors.shape[1]} labels/query; k={k}"
                )
            ground_truth = np.ascontiguousarray(neighbors[:, :k], dtype=np.int64)
    else:
        if groundtruth is None:
            raise ValueError("raw .fvecs/.bvecs queries require --groundtruth <neighbors.ivecs>")
        queries = load_vectors(source)
        ground_truth = load_ivecs(groundtruth, k=k)

    if queries.shape[0] != ground_truth.shape[0]:
        raise ValueError(
            f"query count ({queries.shape[0]}) does not match ground-truth rows "
            f"({ground_truth.shape[0]})"
        )
    if query_limit > 0:
        limit = min(query_limit, queries.shape[0])
        queries = np.ascontiguousarray(queries[:limit])
        ground_truth = np.ascontiguousarray(ground_truth[:limit])
    if np.any(ground_truth < 0):
        raise ValueError("Negative ground-truth label")
    return queries, ground_truth


def cmd_build(args: argparse.Namespace) -> None:
    source = Path(args.source)
    if Path(args.index).exists() and source.samefile(args.index):
        raise ValueError("Output index would overwrite the input")
    cxl_vector = _bindings()
    if not hasattr(cxl_vector.Index, "build_hnsw"):
        raise RuntimeError("Rebuild the Python extension with CXL_VECTOR_BUILD_UPDATES=1 to enable construction")
    train = _load_build_vectors(source)
    if train.ndim != 2 or train.shape[0] == 0:
        raise ValueError(f"base vectors must be a non-empty 2D matrix: {source}")
    n, dim = train.shape
    print(
        f"[build] source={source} train={n}x{dim} metric={args.metric} "
        f"M={args.M} ef_construction={args.efc}"
    )
    t0 = time.perf_counter()
    index = cxl_vector.Index.build_hnsw(
        train, metric=_metric(args.metric), M=args.M, ef_construction=args.efc
    )
    build_s = time.perf_counter() - t0
    index.save(args.index)
    print(f"[build] built {index.size} vectors in {build_s:.1f}s -> {args.index}")


def cmd_run(args: argparse.Namespace) -> None:
    source = Path(args.source)
    groundtruth = Path(args.groundtruth) if args.groundtruth else None
    queries, ground_truth = _load_run_data(source, groundtruth, args.k, args.query_limit)
    nq, dim = queries.shape
    if nq == 0:
        raise ValueError("no queries selected")

    cxl_vector = _bindings()
    args.ef = max(args.ef, cxl_vector.rerank_budget(args.k))
    index = cxl_vector.Index.load_hnsw(args.index, dim, metric=_metric(args.metric))
    if args.k > index.size:
        raise ValueError("K exceeds index size")
    # Loading the index binds the caller to the selected compute CPUs.
    threads = args.threads or len(os.sched_getaffinity(0))
    print(
        f"[run] source={source} loaded={index.size}x{dim}; queries={nq} "
        f"k={args.k} ef={args.ef} threads={threads} rerank={cxl_vector.rerank_budget(args.k)}"
    )

    # Warm up worker-local buffers. Timed calls include NumPy output allocation.
    index.search(
        queries,
        k=args.k,
        search_width=args.ef,
        threads=threads,
    )

    elapsed_total = 0.0
    labels = None
    for _ in range(args.iters):
        t0 = time.perf_counter()
        labels, _ = index.search(
            queries,
            k=args.k,
            search_width=args.ef,
            threads=threads,
        )
        elapsed_total += time.perf_counter() - t0

    qps = nq * args.iters / elapsed_total
    assert labels is not None
    hits = sum(len(set(labels[q]) & set(ground_truth[q])) for q in range(nq))
    recall = hits / (nq * args.k)
    print(
        f"[RESULT] ef={args.ef} threads={threads} rerank={cxl_vector.rerank_budget(args.k)} "
        f"qps={qps:.2f} amortized_us_per_query={1e6 / qps:.2f} "
        f"recall@{args.k}={recall:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="cmd", required=True)

    build = subcommands.add_parser("build", help="build + persist a CXL-HNSW index")
    build.add_argument("source", help="base .hdf5/.h5/.fvecs/.bvecs file")
    build.add_argument("index", metavar="OUTPUT.cxl_hnsw", help="output persisted CXL-HNSW index")
    build.add_argument("--metric", default="l2")
    build.add_argument("--M", type=_positive_int, default=16)
    build.add_argument("--efc", type=_positive_int, default=200, help="ef_construction")
    build.set_defaults(func=cmd_build)

    run = subcommands.add_parser("run", help="load a persisted index and benchmark it")
    run.add_argument("source", help="query .hdf5/.h5/.fvecs/.bvecs file")
    run.add_argument("index", metavar="INPUT.cxl_hnsw", help="persisted CXL-HNSW index")
    run.add_argument("--groundtruth", help="required .ivecs file for raw query input")
    run.add_argument("--metric", default="l2")
    run.add_argument("--ef", type=_positive_int, default=64, help="search width")
    run.add_argument("--k", type=_positive_int, default=10)
    run.add_argument("--threads", type=_nonnegative_int, default=0, help="0 = compute-node CPUs")
    run.add_argument("--iters", type=_positive_int, default=3)
    run.add_argument("--query-limit", type=_nonnegative_int, default=0, help="0 = all queries")
    run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    if args.cmd == "run":
        from jemalloc_runtime import enable_jemalloc

        enable_jemalloc()
    args.func(args)


if __name__ == "__main__":
    main()
