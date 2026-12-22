"""Process-start jemalloc injection for the Python benchmark."""
from __future__ import annotations

from ctypes import CDLL
from ctypes.util import find_library
import os
from pathlib import Path
import sys


_REEXEC_MARKER = "CXL_VECTOR_JEMALLOC_REEXEC"


def enable_jemalloc() -> None:
    """Re-exec the current Python command with jemalloc before native imports.

    CPython and pybind11 extensions allocate memory before an ordinary Python
    import hook can interpose malloc.  Re-executing here makes the dynamic
    loader apply LD_PRELOAD before the replacement interpreter starts.
    """

    if os.environ.get("USE_JEMALLOC", "1") != "1":
        return
    if os.environ.get(_REEXEC_MARKER) == "1":
        if not hasattr(CDLL(None), "mallctl"):
            raise RuntimeError("jemalloc preload failed. Select a JEMALLOC_SO that exports malloc and mallctl.")
        return

    jemalloc_so = os.environ.get("JEMALLOC_SO") or find_library("jemalloc")
    if not jemalloc_so or ("/" in jemalloc_so and not Path(jemalloc_so).is_file()):
        raise RuntimeError(
            f"jemalloc shared object not found: {jemalloc_so}. "
            "Set JEMALLOC_SO or disable automatic injection with USE_JEMALLOC=0."
        )

    env = os.environ.copy()
    env[_REEXEC_MARKER] = "1"
    env["LD_PRELOAD"] = ":".join(
        part for part in (jemalloc_so, env.get("LD_PRELOAD", "")) if part
    )
    jemalloc_ld_path = env.get("JEMALLOC_LD_PATH")
    if jemalloc_ld_path:
        env["LD_LIBRARY_PATH"] = ":".join(
            part for part in (jemalloc_ld_path, env.get("LD_LIBRARY_PATH")) if part
        )
    env["MALLOC_CONF"] = env.get(
        "MALLOC_CONF_STR",
        "background_thread:true,metadata_thp:auto,narenas:56,tcache:true",
    )

    original_argv = getattr(sys, "orig_argv", None)
    argv = [sys.executable, *(original_argv[1:] if original_argv else sys.argv)]
    os.execvpe(sys.executable, argv, env)
