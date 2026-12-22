"""Readers for common ANN binary vector formats.

The TEXMEX-style formats used by SIFT/DEEP benchmarks store each record as a
little-endian int32 dimension followed by that record's payload.  ``.fvecs``
payloads are float32, ``.bvecs`` payloads are uint8, and ``.ivecs`` payloads
are int32 labels.  The readers validate every stored dimension before exposing
the data as contiguous NumPy arrays suitable for the CXL-Vector bindings.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class VectorFormatError(ValueError):
    """Raised when a binary vector file is truncated or malformed."""


def _record_layout(path: Path, payload_dtype: np.dtype) -> tuple[np.memmap, int, int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"vector file not found: {path}")

    byte_count = path.stat().st_size
    if byte_count < np.dtype("<i4").itemsize:
        raise VectorFormatError(f"vector file is empty or truncated: {path}")

    raw = np.memmap(path, mode="r", dtype=np.uint8)
    dim = int(np.ndarray((1,), dtype="<i4", buffer=raw)[0])
    if dim <= 0:
        raise VectorFormatError(f"invalid vector dimension {dim} in {path}")

    record_bytes = np.dtype("<i4").itemsize + dim * payload_dtype.itemsize
    if byte_count % record_bytes != 0:
        raise VectorFormatError(
            f"file size {byte_count} is not divisible by the {record_bytes}-byte "
            f"record layout implied by dimension {dim}: {path}"
        )

    rows = byte_count // record_bytes
    dimensions = np.ndarray(
        (rows,), dtype="<i4", buffer=raw, offset=0, strides=(record_bytes,)
    )
    if np.any(dimensions != dim):
        bad_row = int(np.flatnonzero(dimensions != dim)[0])
        raise VectorFormatError(
            f"inconsistent dimension at record {bad_row}: expected {dim}, "
            f"found {int(dimensions[bad_row])} in {path}"
        )
    return raw, int(rows), dim, record_bytes


def load_vectors(path: str | Path) -> np.ndarray:
    """Load ``.fvecs`` or ``.bvecs`` data as a contiguous ``float32`` matrix."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".fvecs":
        payload_dtype = np.dtype("<f4")
    elif suffix == ".bvecs":
        payload_dtype = np.dtype("u1")
    else:
        raise VectorFormatError(
            f"unsupported vector extension '{path.suffix}' for {path}; "
            "expected .fvecs or .bvecs"
        )

    raw, rows, dim, record_bytes = _record_layout(path, payload_dtype)
    payload = np.ndarray(
        (rows, dim),
        dtype=payload_dtype,
        buffer=raw,
        offset=np.dtype("<i4").itemsize,
        strides=(record_bytes, payload_dtype.itemsize),
    )
    return np.ascontiguousarray(payload, dtype=np.float32)


def load_ivecs(path: str | Path, k: int | None = None) -> np.ndarray:
    """Load top-``k`` labels from an ``.ivecs`` file as contiguous ``int64``."""
    path = Path(path)
    if path.suffix.lower() != ".ivecs":
        raise VectorFormatError(
            f"unsupported ground-truth extension '{path.suffix}' for {path}; "
            "expected .ivecs"
        )

    payload_dtype = np.dtype("<i4")
    raw, rows, dim, record_bytes = _record_layout(path, payload_dtype)
    if k is None:
        k = dim
    if k <= 0:
        raise ValueError("k must be > 0")
    if k > dim:
        raise VectorFormatError(
            f"requested top-{k}, but ground truth contains only {dim} labels per query: {path}"
        )

    payload = np.ndarray(
        (rows, dim),
        dtype=payload_dtype,
        buffer=raw,
        offset=np.dtype("<i4").itemsize,
        strides=(record_bytes, payload_dtype.itemsize),
    )
    return np.ascontiguousarray(payload[:, :k], dtype=np.int64)
