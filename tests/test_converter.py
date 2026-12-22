"""Round-trip native files through the installed CLI format and the public reader."""
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def run(*args, success=True):
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=30)
    if result.returncode != (0 if success else 1):
        raise RuntimeError(f"{args} exited with {result.returncode}\n{result.stdout}")
    return result.stdout


def fixture(folder, dtype, *, remap=False):
    # Complete graph with spare HNSW capacity and non-identity external labels.
    # Odd dimensions also exercise unaligned labels and adjacency lists.
    rows, dim, m = 8, 37, 4
    vector = struct.Struct("<" + str(dim) + ("B" if dtype == "u8" else "f"))
    offset = 4 * (1 + 2 * m)
    label = offset + vector.size
    native = bytearray(struct.pack("<6QiI3QdQ", 0, 32, rows, label + 8, label,
                                   offset, 0, rows - 1, m, 2 * m, m, 1 / math.log(m), 100))
    labels = list(reversed(range(rows))) if remap else list(range(1000, 1000 + rows))
    graph = bytearray(struct.pack("<II", 2 * m, 0))
    base = bytearray(struct.pack("<II", rows, dim))
    for i in range(rows):
        links = struct.pack("<8I", rows - 1, *(j for j in range(rows) if j != i))
        data = vector.pack(*([i + 1] * dim))
        if remap:
            graph += struct.pack("<8I", rows - 1, *(j for j in reversed(range(rows)) if j != i))
        else:
            graph += links
        base += data
        payload = vector.pack(*([labels[i] + 1] * dim)) if remap else data
        native += links.ljust(offset, b"\0") + payload + struct.pack("<Q", labels[i])
    native += bytes(4 * rows)
    (folder / "input.hnsw").write_bytes(native)
    (folder / "input.nsg").write_bytes(graph)
    (folder / "base.xbin").write_bytes(base)
    (folder / "queries").write_bytes(struct.pack("<II", 1, dim) + data)
    return str(dim)


def check_repack(folder, repacker):
    native, packed = folder / "input.hnsw", folder / "packed.hnsw"
    dim = fixture(folder, "f32")
    data = native.read_bytes()
    run(repacker, dim, native, packed)
    run(repacker, dim, native, packed, success=False)
    fixture(folder, "u8")
    assert packed.read_bytes() == native.read_bytes()
    packed.unlink()
    native.write_bytes(data[:-1])
    run(repacker, dim, native, packed, success=False)
    assert not packed.exists()
    for bad in (-1, 1e-7, 0.25, 256, math.nan):
        damaged = bytearray(data)
        struct.pack_into("<f", damaged, 96 + 36, bad)
        native.write_bytes(damaged)
        run(repacker, dim, native, packed, success=False)
        assert not packed.exists() and not list(folder.glob("*.tmp.*"))


def check(folder, converter, repacker, benchmark=None):
    check_repack(folder, repacker)
    native, graph, base = (folder / name for name in ("input.hnsw", "input.nsg", "base.xbin"))
    help_text = run(converter, "--help")
    assert "INPUT.hnsw OUTPUT.cxl_hnsw" in help_text
    assert "GRAPH.nsg BASE.xbin OUTPUT.cxl_nsg" in help_text
    truth = folder / "truth"
    for dtype, metric in [("f32", "l2"), ("f32", "ip"), ("u8", "l2")]:
        dim = fixture(folder, dtype)
        for backend, inputs, best in [("hnsw", (dim, native), 1007),
                                     ("nsg", (graph, base), 7)]:
            output = folder / f"index.cxl_{backend}"
            cmd = converter, backend, dtype, metric, *inputs, output
            run(*cmd)
            saved = output.read_bytes()
            run(*cmd, success=False)
            assert saved and output.read_bytes() == saved
            truth.write_bytes(struct.pack("<4I", 1, 2, best, best - 1))
            if benchmark:
                report = run(benchmark, backend, output, folder / "queries", truth,
                             dtype, metric, "2", "8", "1", "1")
                assert "recall@2=1 " in report, report
                if backend == "nsg" and dtype == "f32" and metric == "l2":
                    # Eight rows, nine uint64 CSR offsets, then uint32 neighbors.
                    start = struct.unpack_from("<I", saved, 20)[0]
                    for pos, fmt, value in [(start + 8, "<Q", 99),
                                             (start + 9 * 8, "<I", 8)]:
                        damaged = bytearray(saved)
                        struct.pack_into(fmt, damaged, pos, value)
                        output.write_bytes(damaged)
                        error = run(benchmark, backend, output, folder / "queries",
                                    truth, dtype, metric, "2", "8", "1", "1",
                                    success=False)
                        assert "Invalid CXL-NSG" in error, error
            output.unlink()

        # Remap reversed HNSW labels and compare against a direct NSG conversion.
        fixture(folder, dtype, remap=True)
        direct, mapped = folder / "direct.cxl_nsg", folder / "mapped.cxl_nsg"
        run(converter, "nsg", dtype, metric, graph, base, direct)
        run(converter, "nsg-from-hnsw", dtype, metric, native, base, mapped)
        assert direct.read_bytes() == mapped.read_bytes()
        direct.unlink()
        mapped.unlink()

    def reject(backend, dtype, metric, *inputs):
        output = folder / ("index.cxl_hnsw" if backend == "hnsw" else "index.cxl_nsg")
        run(converter, backend, dtype, metric, *inputs, output, success=False)
        assert not output.exists() and not list(folder.glob("*.tmp.*"))

    fixture(folder, "u8")
    reject("nsg-from-hnsw", "u8", "l2", native, base)
    reject("nsg", "u8", "ip", graph, base)
    reject("nsg", "f32", "l2", graph, base)
    reject("hnsw", "u8", "l2", "36", native)
    original = native.read_bytes()
    # Corrupt one field at a time in the first row after the 96-byte header.
    for offset, fmt, value in [(96 + 4, "<I", 8),       # Out-of-range neighbor
                               (96 + 2, "<B", 1),       # Deletion flag
                               (96 + 36 + 37, "<Q", 1001)]:  # Duplicate label
        damaged = bytearray(original)
        struct.pack_into(fmt, damaged, offset, value)
        native.write_bytes(damaged)
        reject("hnsw", "u8", "l2", dim, native)
    native.write_bytes(original[:-1])
    reject("hnsw", "u8", "l2", dim, native)
    graph.write_bytes(graph.read_bytes()[:-4])
    reject("nsg", "u8", "l2", graph, base)
    fixture(folder, "u8")
    base.write_bytes(base.read_bytes()[:-1])
    reject("nsg", "u8", "l2", graph, base)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(Path(directory), *sys.argv[1:])
