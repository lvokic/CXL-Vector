"""pip-installable / in-place build for the `cxl_vector` pybind11 extension.

Build the query library and native converters without CMake.

    cd python && python3 setup.py build_ext --inplace

produces cxl_vector*.so directly in this directory (import cxl_vector).
"""
import os

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def path(*parts):
    return os.path.join(ROOT, *parts)


sources = [
    path("python", "cxl_vector_bindings.cpp"),
    path("src", "index.cpp"),
    path("src", "scheduler.cpp"),
    path("src", "utils", "file_io.cpp"),
    path("third_party", "roaring", "roaring.c"),
]
for backend in ("hnsw", "nsg"):
    sources.append(path("tools", "convert", backend + ".cpp"))
    for name in ("storage", "search", "persistence"):
        sources.append(path("src", backend, name + ".cpp"))

headers = [path("include"), path("tools", "convert"),
           path("third_party", "roaring")]
macros = [("CXL_VECTOR_HAVE_NUMA", "1")]
if os.environ.get("CXL_VECTOR_BUILD_UPDATES") == "1":
    sources.append(path("updates", "hnsw", "build.cpp"))
    headers.extend([path("updates"), path("third_party", "hnswlib")])
    macros.append(("CXL_VECTOR_BUILD_UPDATES", "1"))

ext = Pybind11Extension(
    "cxl_vector",
    sources=sources,
    include_dirs=headers,
    define_macros=macros,
    extra_compile_args=[
        "-O3",
        "-fopenmp",
    ],
    libraries=["numa"],
    extra_link_args=["-fopenmp"],
    cxx_std=20,
)

setup(
    name="cxl_vector",
    version="0.1.0",
    description="CXL-Vector unified ANN index (HNSW + NSG) Python bindings",
    ext_modules=[ext],
    cmdclass={"build_ext": build_ext},
    python_requires=">=3.8",
    install_requires=["numpy"],
)
