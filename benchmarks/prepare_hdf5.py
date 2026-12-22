"""Prepare FP32 HNSW and optional NSG inputs from a dense ANN-Benchmarks L2 dataset."""
import argparse
from pathlib import Path

import h5py
import hnswlib
import numpy as np

NSG_DEGREE = 200


def load_dataset(path):
    with h5py.File(path, "r") as data:
        if data.attrs.get("distance") != "euclidean":
            raise ValueError("Expected an ANN-Benchmarks dataset with distance=euclidean")
        base, queries, truth = data["train"], data["test"], data["neighbors"]
        if (base.ndim != 2 or queries.ndim != 2 or not base.size or not queries.size
                or base.shape[1] != queries.shape[1]):
            raise ValueError("Expected nonempty train and test matrices with the same dimension")
        if (truth.ndim != 2 or len(truth) != len(queries) or not truth.size
                or not np.issubdtype(truth.dtype, np.integer)):
            raise ValueError("Expected one row of integer neighbor IDs per query")
        if any(max(m.shape) > np.iinfo(np.uint32).max for m in (base, queries, truth)):
            raise ValueError("Matrix shape exceeds the xbin uint32 header")
        ids = truth[:]
        if ids.min() < 0 or ids.max() >= len(base):
            raise ValueError("Ground-truth ID outside the base matrix")
        return (
            np.asarray(base, dtype="<f4"),
            np.asarray(queries, dtype="<f4"),
            ids.astype("<u4", copy=False),
        )


def write_matrix(path, data):
    with path.open("xb") as stream:
        np.asarray(data.shape, dtype="<u4").tofile(stream)
        data.tofile(stream)


def write_byte_matrices(dest, base, queries):
    base_u8 = base.astype(np.uint8)
    queries_u8 = queries.astype(np.uint8)
    if not np.array_equal(base, base_u8) or not np.array_equal(queries, queries_u8):
        raise ValueError("Cannot represent all coordinates losslessly as uint8")
    write_matrix(dest / "base.u8bin", base_u8)
    write_matrix(dest / "queries.u8bin", queries_u8)


def write_records(stream, data):
    # Both fvecs and the NSG input graph prefix each row with a uint32 count.
    rows, width = data.shape
    records = np.empty((rows, width + 1), dtype="<u4")
    records[:, 0] = width
    records[:, 1:] = data.view("<u4")
    records.tofile(stream)


def write_nsg_inputs(dest, base, index, threads):
    batch = 16_384
    index.set_ef(256)
    with (dest / "base.fvecs").open("xb") as vectors, (dest / "knn.graph").open("xb") as graph:
        for start in range(0, len(base), batch):
            block = base[start : start + batch]
            write_records(vectors, block)
            ids, _ = index.knn_query(block, k=NSG_DEGREE + 1, num_threads=threads)
            # Drop the self-match at any rank. If absent, drop the last result.
            keep = ids != np.arange(start, start + len(block))[:, None]
            keep[keep.all(axis=1), -1] = False
            neighbors = ids[keep].reshape(len(block), NSG_DEGREE)
            write_records(graph, neighbors.astype("<u4"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf5", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--nsg-inputs",
        action="store_true",
        help="write base.fvecs and knn.graph for the upstream NSG builder",
    )
    parser.add_argument(
        "--uint8",
        action="store_true",
        help="also export byte matrices if every coordinate is an integer in [0, 255]",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        parser.error("Choose an empty output directory")

    try:
        base, queries, truth = load_dataset(args.hdf5)
        if args.nsg_inputs and len(base) <= NSG_DEGREE:
            parser.error(f"--nsg-inputs requires at least {NSG_DEGREE + 1} base vectors")
        if args.uint8:
            write_byte_matrices(dest, base, queries)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))

    write_matrix(dest / "base.fbin", base)
    write_matrix(dest / "queries.fbin", queries)
    write_matrix(dest / "gt.ibin", truth)

    print(f"Building index.hnsw (rows={len(base)}, dim={base.shape[1]})", flush=True)
    index = hnswlib.Index(space="l2", dim=base.shape[1])
    index.init_index(max_elements=len(base), ef_construction=200, M=16, random_seed=1297)
    index.add_items(base, num_threads=args.threads)
    index.save_index(str(dest / "index.hnsw"))
    if args.nsg_inputs:
        print("Writing base.fvecs and knn.graph", flush=True)
        write_nsg_inputs(dest, base, index, args.threads)


if __name__ == "__main__":
    main()
