#!/usr/bin/env python3
"""Unit tests for the raw ``.fvecs``/``.bvecs``/``.ivecs`` readers."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from vector_io import VectorFormatError, load_ivecs, load_vectors


def _write_records(path: Path, rows: np.ndarray, payload_dtype: np.dtype) -> None:
    rows = np.asarray(rows, dtype=payload_dtype)
    with path.open("wb") as output:
        for row in rows:
            np.asarray([row.size], dtype="<i4").tofile(output)
            row.tofile(output)


class VectorIoTest(unittest.TestCase):
    def test_fvecs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "vectors.fvecs"
            expected = np.array([[1.5, -2.0], [3.25, 4.5]], dtype=np.float32)
            _write_records(path, expected, np.dtype("<f4"))
            loaded = load_vectors(path)
            self.assertEqual(loaded.dtype, np.float32)
            self.assertTrue(loaded.flags.c_contiguous)
            np.testing.assert_array_equal(loaded, expected)

    def test_bvecs_are_promoted_to_float32(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "vectors.bvecs"
            source = np.array([[0, 17, 255], [9, 3, 41]], dtype=np.uint8)
            _write_records(path, source, np.dtype("u1"))
            loaded = load_vectors(path)
            self.assertEqual(loaded.dtype, np.float32)
            np.testing.assert_array_equal(loaded, source.astype(np.float32))

    def test_ivecs_top_k(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "groundtruth.ivecs"
            source = np.array([[12, 4, 8], [3, 7, 1]], dtype=np.int32)
            _write_records(path, source, np.dtype("<i4"))
            loaded = load_ivecs(path, k=2)
            self.assertEqual(loaded.dtype, np.int64)
            np.testing.assert_array_equal(loaded, source[:, :2])

    def test_inconsistent_dimensions_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "broken.fvecs"
            with path.open("wb") as output:
                np.asarray([2], dtype="<i4").tofile(output)
                np.asarray([1.0, 2.0], dtype="<f4").tofile(output)
                np.asarray([3], dtype="<i4").tofile(output)
                np.asarray([3.0, 4.0, 5.0], dtype="<f4").tofile(output)
            with self.assertRaises(VectorFormatError):
                load_vectors(path)


if __name__ == "__main__":
    unittest.main()
