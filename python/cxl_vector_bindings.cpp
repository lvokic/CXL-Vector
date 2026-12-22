// pybind11 bindings for the cxl_vector::Index facade (include/cxl_vector.h).
//
// Exposes a single flat extension module named `cxl_vector` wrapping the
// move-only cxl_vector::Index. NumPy float32 or uint8 (n, dim) C-contiguous
// arrays in; search() returns (labels int64[nq,k], distances float32[nq,k] |
// None).
//
// Destroy the active index before constructing another in this process.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cctype>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "cxl_vector.h"
#include "cxl_vector_converter.h"
#ifdef CXL_VECTOR_BUILD_UPDATES
#include "build.h"
#endif

namespace py = pybind11;
using cxl_vector::Backend;
using cxl_vector::Index;
using cxl_vector::Metric;
using cxl_vector::SearchParams;
using cxl_vector::SearchResult;

namespace {

// Accepts either a Metric enum value or a case-insensitive "l2"/"ip" string.
Metric to_metric(const py::object &obj) {
  if (py::isinstance<py::str>(obj)) {
    std::string lowered = obj.cast<std::string>();
    for (char &c : lowered)
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lowered == "l2")
      return Metric::L2;
    if (lowered == "ip" || lowered == "inner_product")
      return Metric::IP;
    throw py::value_error("metric must be 'l2' or 'ip' (got '" + lowered +
                          "')");
  }
  try {
    return obj.cast<Metric>();
  } catch (const py::cast_error &) {
    throw py::type_error(
        "metric must be a cxl_vector.Metric value or one of 'l2'/'ip'");
  }
}

// A validated (data ptr, n, dim) view over a numpy array. Does not copy.
struct MatrixView {
  const void *data;
  bool u8;
  py::ssize_t n;
  py::ssize_t dim;
};

// Validates dtype, ndim == 2, and C-contiguity. Optionally checks
// the column count against an already-known index dimension. Raises
// py::value_error with a descriptive message on any mismatch (no silent
// coercion / copying).
MatrixView as_matrix(const py::array &arr, const char *name,
                     py::ssize_t expected_dim = -1) {
  const bool u8 = arr.dtype().is(py::dtype::of<uint8_t>());
  if (!u8 && !arr.dtype().is(py::dtype::of<float>()))
    throw py::value_error(
        std::string(name) +
        " must be a float32 or uint8 numpy array (got dtype '" +
        py::str(arr.dtype()).cast<std::string>() + "')");
  if (arr.ndim() != 2)
    throw py::value_error(std::string(name) +
                          " must be a 2D array of shape (n, dim), got " +
                          std::to_string(arr.ndim()) + "D");
  if ((arr.flags() & py::array::c_style) == 0)
    throw py::value_error(std::string(name) + " must be C-contiguous");
  const py::ssize_t n = arr.shape(0);
  const py::ssize_t dim = arr.shape(1);
  if (expected_dim >= 0 && dim != expected_dim)
    throw py::value_error(
        std::string(name) + " dim (" + std::to_string(dim) +
        ") does not match index dim (" + std::to_string(expected_dim) + ")");
  return MatrixView{arr.data(), u8, n, dim};
}

// Python-facing wrapper. Move-only, mirroring cxl_vector::Index; constructed
// only through the static factory methods bound below.
class PyIndex {
public:
  explicit PyIndex(Index &&idx) : idx_(std::move(idx)) {}
  PyIndex(PyIndex &&) noexcept = default;
  PyIndex &operator=(PyIndex &&) noexcept = default;
  PyIndex(const PyIndex &) = delete;
  PyIndex &operator=(const PyIndex &) = delete;

  static PyIndex load_hnsw(const std::string &path, std::size_t dim,
                           py::object metric) {
    const Metric m = to_metric(metric);
    py::gil_scoped_release release;
    return PyIndex(Index::load_hnsw(path, dim, m));
  }

  static PyIndex from_hnswlib(const std::string &hnswlib_path,
                              std::size_t dim, py::object metric,
                              py::object dtype_arg) {
    const Metric m = to_metric(metric);
    const auto dtype = py::dtype::from_args(dtype_arg);
    const bool bytes = dtype.is(py::dtype::of<uint8_t>());
    if (!bytes && !dtype.is(py::dtype::of<float>()))
      throw py::value_error("Native HNSW requires float32 or uint8");
    py::gil_scoped_release release;
    return PyIndex(cxl_vector::Converter::from_hnswlib(hnswlib_path, dim, m,
        bytes ? cxl_vector::DataType::UInt8 : cxl_vector::DataType::Float32));
  }

#ifdef CXL_VECTOR_BUILD_UPDATES
  static PyIndex build_hnsw(py::array data, py::object metric, std::size_t M,
                            std::size_t ef_construction) {
    const MatrixView view = as_matrix(data, "data");
    const Metric m = to_metric(metric);
    if (view.u8)
      throw py::value_error("build_hnsw requires float32");
    const auto *ptr = static_cast<const float *>(view.data);
    const auto n = static_cast<std::size_t>(view.n);
    const auto dim = static_cast<std::size_t>(view.dim);
    py::gil_scoped_release release;
    return PyIndex(cxl_vector::Builder::build_hnsw(ptr, n, dim, m, M, ef_construction));
  }
#endif

  static PyIndex load_nsg(const std::string &layout_path, py::object metric) {
    const Metric m = to_metric(metric);
    py::gil_scoped_release release;
    return PyIndex(Index::load_nsg(layout_path, m));
  }

  static PyIndex from_nsg(const std::string &nsg_path, py::array base,
                          py::object metric) {
    const MatrixView view = as_matrix(base, "base");
    const Metric m = to_metric(metric);
    const auto n = static_cast<std::size_t>(view.n);
    const auto dim = static_cast<std::size_t>(view.dim);
    py::gil_scoped_release release;
    if (view.u8)
      return PyIndex(cxl_vector::Converter::from_nsg(
          nsg_path, static_cast<const uint8_t *>(view.data), n, dim, m));
    return PyIndex(cxl_vector::Converter::from_nsg(
        nsg_path, static_cast<const float *>(view.data), n, dim, m));
  }

  void save(const std::string &path) const {
    py::gil_scoped_release release;
    idx_.save(path);
  }

  py::tuple search(py::array queries, std::size_t k, std::size_t search_width,
                   int threads) {
    const auto view = as_matrix(queries, "queries", idx_.dim());
    const SearchParams params{k, search_width, threads};
    if (!k || params.effective_width() > UINT32_MAX || threads < 0 ||
        view.u8 != idx_.is_uint8())
      throw py::value_error("Invalid k, search width, threads or query dtype");
    const std::vector<py::ssize_t> shape{view.n, static_cast<py::ssize_t>(k)};
    py::array_t<std::int64_t> labels(shape);
    auto *ids = labels.mutable_data();
    py::object distances = py::none();
    float *scores = nullptr;
    if (idx_.backend() == Backend::HNSW) {
      py::array_t<float> buffer(shape);
      scores = buffer.mutable_data();
      distances = std::move(buffer);
    }
    {
      py::gil_scoped_release release;
      if (view.u8)
        idx_.search_into(static_cast<const uint8_t *>(view.data), view.n,
                         params, ids, scores);
      else
        idx_.search_into(static_cast<const float *>(view.data), view.n, params,
                         ids, scores);
    }
    return py::make_tuple(labels, distances);
  }

  Backend backend() const noexcept { return idx_.backend(); }
  Metric metric() const noexcept { return idx_.metric(); }
  std::size_t dim() const noexcept { return idx_.dim(); }
  std::size_t size() const noexcept { return idx_.size(); }

private:
  Index idx_;
};

} // namespace

PYBIND11_MODULE(cxl_vector, m) {
  m.def("rerank_budget", &cxl_vector::rerank_budget);
  m.doc() = "CXL-Vector unified ANN index (HNSW + NSG) — pybind11 bindings "
            "for the cxl_vector::Index facade";

  py::enum_<Metric>(m, "Metric")
      .value("L2", Metric::L2)
      .value("IP", Metric::IP);

  py::enum_<Backend>(m, "Backend")
      .value("HNSW", Backend::HNSW)
      .value("NSG", Backend::NSG);

  py::class_<PyIndex>(m, "Index",
                      "Move-only ANN index. Construct via one of the static "
                      "factories (load_hnsw, from_hnswlib, "
                      "load_nsg, from_nsg). At most one Index may be alive "
                      "per process at a time.")
      .def_static("load_hnsw", &PyIndex::load_hnsw, py::arg("path"),
                  py::arg("dim"), py::arg("metric") = py::cast(Metric::L2),
                  "Load a persisted CXL-HNSW runtime index (as written by "
                  "save()).")
      .def_static("from_hnswlib", &PyIndex::from_hnswlib,
                  py::arg("hnswlib_path"), py::arg("dim"),
                  py::arg("metric") = py::cast(Metric::L2),
                  py::arg("dtype") = py::dtype::of<float>(),
                  "Convert a standard hnswlib index file into an in-memory "
                  "CXL-HNSW index.")
#ifdef CXL_VECTOR_BUILD_UPDATES
      .def_static("build_hnsw", &PyIndex::build_hnsw, py::arg("data"),
                  py::arg("metric") = py::cast(Metric::L2), py::arg("M") = 16,
                  py::arg("ef_construction") = 200,
                  "Build a CXL-HNSW index from a (n, dim) float32 array.")
#endif
      .def_static("load_nsg", &PyIndex::load_nsg, py::arg("layout_path"),
                  py::arg("metric") = py::cast(Metric::L2),
                  "Load a persisted CXL-NSG SQ8 layout (as written by "
                  "save()).")
      .def_static(
          "from_nsg", &PyIndex::from_nsg, py::arg("nsg_path"), py::arg("base"),
          py::arg("metric") = py::cast(Metric::L2),
          "Convert an NSG graph file (+ its (n, dim) float32 or uint8 base "
          "vectors) into an in-memory CXL-NSG index.")
      .def("save", &PyIndex::save, py::arg("path"))
      .def("search", &PyIndex::search, py::arg("queries"), py::arg("k") = 10,
           py::arg("search_width") = 64, py::arg("threads") = 0,
           "Batch search. `queries` is a (nq, dim) float32 or uint8 "
           "C-contiguous "
           "array. Returns (labels int64[nq,k], distances float32[nq,k] or "
           "None for NSG).")
      .def_property_readonly("backend", &PyIndex::backend)
      .def_property_readonly("metric", &PyIndex::metric)
      .def_property_readonly("dim", &PyIndex::dim)
      .def_property_readonly("size", &PyIndex::size)
      .def("__len__", &PyIndex::size);
}
