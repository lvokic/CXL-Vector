#pragma once

#include "materialize.h"
#include "utils/heap.h"
#include <hnswlib/hnswlib.h>
#include <hnswlib/visited_list_pool.h>

#include <algorithm>
#include <assert.h>
#include <atomic>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef USE_SSE
#include <xmmintrin.h>
#endif

namespace cxl_vector::hnsw {

using hnswlib::AlgorithmInterface;
using hnswlib::BaseFilterFunctor;
using hnswlib::BaseSearchStopCondition;
using hnswlib::DISTFUNC;
using hnswlib::labeltype;
using hnswlib::SpaceInterface;
using hnswlib::VisitedList;
using hnswlib::VisitedListPool;
using hnswlib::vl_type;

using hnswlib::linklistsizeint;
using hnswlib::tableint;
using LightweightResultHeap = utils::DynamicResultHeap;
using LightweightFrontierHeap = utils::DynamicFrontierHeap;
using LightweightValueType = utils::ValueType;

template <typename dist_t> class Builder : public AlgorithmInterface<dist_t> {
  static const tableint MAX_LABEL_OPERATION_LOCKS = 65536;
  static const unsigned char DELETE_MARK = 0x01;

  size_t max_elements_{0};
  mutable std::atomic<size_t> cur_element_count{0};
  mutable std::atomic<size_t> num_deleted_{0};

  size_t size_data_per_element_{0};
  size_t size_links_per_element_{0};

  size_t M_{0};
  size_t maxM_{0};
  size_t maxM0_{0};
  size_t ef_construction_{0};
  std::atomic<size_t> ef_{0};

  double mult_{0.0};
  double revSize_{0.0};

  int maxlevel_{-1};
  tableint enterpoint_node_{static_cast<tableint>(-1)};

  std::unique_ptr<VisitedListPool> visited_list_pool_{nullptr};

  mutable std::vector<std::mutex> label_op_locks_;
  mutable std::mutex label_lookup_lock;
  std::mutex global;

  std::vector<std::mutex> link_list_locks_;

  size_t size_links_level0_{0};
  size_t offsetData_{0};
  size_t offsetLevel0_{0};
  size_t label_offset_{0};

  char *data_level0_memory_{nullptr};
  char **linkLists_{nullptr};

  std::vector<int> element_levels_;

  size_t data_size_{0};

  DISTFUNC<dist_t> fstdistfunc_{nullptr};
  void *dist_func_param_{nullptr};

  std::unordered_map<labeltype, tableint> label_lookup_;

  std::default_random_engine level_generator_;
  std::default_random_engine update_probability_generator_;

  mutable std::atomic<long> metric_distance_computations{0};
  mutable std::atomic<long> metric_hops{0};

  bool allow_replace_deleted_{false};

  std::mutex deleted_elements_lock;
  std::unordered_set<tableint> deleted_elements;

public:
  struct CompareByFirst {
    constexpr bool
    operator()(const std::pair<dist_t, tableint> &a,
               const std::pair<dist_t, tableint> &b) const noexcept {
      return a.first < b.first;
    }
  };

  Builder(SpaceInterface<dist_t> *s) { (void)s; }

  Builder(SpaceInterface<dist_t> *s, const std::string &location,
          size_t max_elements = 0, bool allow_replace_deleted = false)
      : allow_replace_deleted_(allow_replace_deleted) {
    loadIndex(location, s, max_elements);
  }

  Builder(SpaceInterface<dist_t> *s, size_t max_elements, size_t M = 16,
          size_t ef_construction = 200, size_t random_seed = 100,
          bool allow_replace_deleted = false)
      : label_op_locks_(MAX_LABEL_OPERATION_LOCKS),
        link_list_locks_(max_elements), element_levels_(max_elements),
        allow_replace_deleted_(allow_replace_deleted) {
    max_elements_ = max_elements;
    num_deleted_ = 0;

    data_size_ = s->get_data_size();
    fstdistfunc_ = s->get_dist_func();
    dist_func_param_ = s->get_dist_func_param();

    if (M < 2 || M > 10000)
      throw std::invalid_argument("HNSW M must be in [2, 10000]");
    M_ = M;

    maxM_ = M_;
    maxM0_ = M_ * 2;
    ef_construction_ = std::max(ef_construction, M_);
    ef_ = 10;

    level_generator_.seed(random_seed);
    update_probability_generator_.seed(random_seed + 1);

    size_links_level0_ = maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);
    size_data_per_element_ =
        size_links_level0_ + data_size_ + sizeof(labeltype);
    offsetData_ = size_links_level0_;
    label_offset_ = size_links_level0_ + data_size_;
    offsetLevel0_ = 0;

    data_level0_memory_ =
        static_cast<char *>(malloc(max_elements_ * size_data_per_element_));
    if (data_level0_memory_ == nullptr) {
      throw std::runtime_error(
          "Not enough memory: failed to allocate level0 memory");
    }

    cur_element_count = 0;
    visited_list_pool_ =
        std::unique_ptr<VisitedListPool>(new VisitedListPool(1, max_elements));

    enterpoint_node_ = static_cast<tableint>(-1);
    maxlevel_ = -1;

    linkLists_ = static_cast<char **>(malloc(sizeof(void *) * max_elements_));
    if (linkLists_ == nullptr) {
      throw std::runtime_error(
          "Not enough memory: failed to allocate upper link pointer array");
    }
    std::memset(linkLists_, 0, sizeof(void *) * max_elements_);

    size_links_per_element_ =
        maxM_ * sizeof(tableint) + sizeof(linklistsizeint);

    mult_ = 1.0 / log(1.0 * M_);
    revSize_ = 1.0 / mult_;
  }

  ~Builder() override { clear(); }

  void clear() {
    if (data_level0_memory_ != nullptr) {
      free(data_level0_memory_);
      data_level0_memory_ = nullptr;
    }

    if (linkLists_ != nullptr) {
      size_t n = cur_element_count.load();
      for (size_t i = 0; i < n; i++) {
        if (i < element_levels_.size() && element_levels_[i] > 0 &&
            linkLists_[i] != nullptr) {
          free(linkLists_[i]);
        }
      }
      free(linkLists_);
      linkLists_ = nullptr;
    }

    label_lookup_.clear();
    deleted_elements.clear();

    cur_element_count = 0;
    num_deleted_ = 0;
    visited_list_pool_.reset(nullptr);
  }

  inline std::mutex &getLabelOpMutex(labeltype label) const {
    size_t lock_id = label & (MAX_LABEL_OPERATION_LOCKS - 1);
    return label_op_locks_[lock_id];
  }

  inline std::mutex &getLinkListMutex(tableint internal_id) const {
    return const_cast<std::vector<std::mutex> &>(link_list_locks_)[internal_id];
  }

  inline labeltype getExternalLabel(tableint internal_id) const {
    labeltype return_label;
    std::memcpy(&return_label,
                data_level0_memory_ + internal_id * size_data_per_element_ +
                    label_offset_,
                sizeof(labeltype));
    return return_label;
  }

  inline void setExternalLabel(tableint internal_id, labeltype label) const {
    std::memcpy(data_level0_memory_ + internal_id * size_data_per_element_ +
                    label_offset_,
                &label, sizeof(labeltype));
  }

  inline labeltype *getExternalLabeLp(tableint internal_id) const {
    return reinterpret_cast<labeltype *>(data_level0_memory_ +
                                         internal_id * size_data_per_element_ +
                                         label_offset_);
  }

  inline char *getDataByInternalId(tableint internal_id) const {
    return data_level0_memory_ + internal_id * size_data_per_element_ +
           offsetData_;
  }

  int getRandomLevel(double reverse_size) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    double r = -log(distribution(level_generator_)) * reverse_size;
    return static_cast<int>(r);
  }

  size_t getMaxElements() const { return max_elements_; }

  size_t getCurrentElementCount() const { return cur_element_count.load(); }

  size_t getDeletedCount() const { return num_deleted_.load(); }

  void setEf(size_t ef) { ef_.store(ef, std::memory_order_relaxed); }

  size_t getEf() const { return ef_.load(std::memory_order_relaxed); }

  size_t getM() const { return M_; }
  size_t getEfConstruction() const { return ef_construction_; }

  size_t getDataSize() const { return data_size_; }

  int getElementLevel(tableint id) const { return element_levels_[id]; }

  tableint getEnterPoint() const { return enterpoint_node_; }

  int getMaxLevel() const { return maxlevel_; }

  linklistsizeint *get_linklist0(tableint internal_id) const {
    return reinterpret_cast<linklistsizeint *>(
        data_level0_memory_ + internal_id * size_data_per_element_ +
        offsetLevel0_);
  }

  linklistsizeint *get_linklist(tableint internal_id, int level) const {
    return reinterpret_cast<linklistsizeint *>(
        linkLists_[internal_id] + (level - 1) * size_links_per_element_);
  }

  linklistsizeint *get_linklist_at_level(tableint internal_id,
                                         int level) const {
    return level == 0 ? get_linklist0(internal_id)
                      : get_linklist(internal_id, level);
  }

  unsigned short int getListCount(linklistsizeint *ptr) const {
    return *((unsigned short int *)ptr);
  }

  void setListCount(linklistsizeint *ptr, unsigned short int size) const {
    *((unsigned short int *)ptr) = *((unsigned short int *)&size);
  }

  bool isMarkedDeleted(tableint internalId) const {
    unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId)) + 2;
    return *ll_cur & DELETE_MARK;
  }

  void markDeletedInternal(tableint internalId);

  void unmarkDeletedInternal(tableint internalId);

  void markDelete(labeltype label);

  void unmarkDelete(labeltype label);

  std::vector<tableint> getConnectionsWithLock(tableint internalId, int level);

  LightweightResultHeap searchBaseLayer(tableint ep_id, const void *data_point,
                                        int layer);

  template <bool bare_bone_search = true, bool collect_metrics = false>
  std::priority_queue<std::pair<dist_t, tableint>,
                      std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
  searchBaseLayerST(
      tableint ep_id, const void *data_point, size_t ef,
      BaseFilterFunctor *isIdAllowed = nullptr,
      BaseSearchStopCondition<dist_t> *stop_condition = nullptr) const;

  void getNeighborsByHeuristic2(LightweightResultHeap &top_candidates,
                                const size_t M);

  tableint mutuallyConnectNewElement(const void * /*data_point*/,
                                     tableint cur_c,
                                     LightweightResultHeap &top_candidates,
                                     int level, bool isUpdate);

  void updatePoint(const void *dataPoint, tableint internalId,
                   float updateNeighborProbability);

  void repairConnectionsForUpdate(const void *dataPoint,
                                  tableint entryPointInternalId,
                                  tableint dataPointInternalId,
                                  int dataPointLevel, int maxLevel);

  void addPoint(const void *data_point, labeltype label,
                bool replace_deleted = false) override;

  tableint addPoint(const void *data_point, labeltype label, int level);

  std::priority_queue<std::pair<dist_t, labeltype>>
  searchKnn(const void *query_data, size_t k,
            BaseFilterFunctor *isIdAllowed = nullptr) const override;

  std::vector<std::pair<dist_t, labeltype>>
  searchStopConditionClosest(const void *query_data,
                             BaseSearchStopCondition<dist_t> &stop_condition,
                             BaseFilterFunctor *isIdAllowed = nullptr) const;

  template <typename data_t>
  std::vector<data_t> getDataByLabel(labeltype label) const;

  size_t indexFileSize() const;

  void saveIndex(const std::string &location) override;

  void loadIndex(const std::string &location, SpaceInterface<dist_t> *s,
                 size_t max_elements_i = 0);

  void resizeIndex(size_t new_max_elements);

  void checkIntegrity();

private:
  template <typename T>
  static void writeBinaryPOD(std::ostream &out, const T &val) {
    out.write(reinterpret_cast<const char *>(&val), sizeof(T));
  }

  template <typename T> static void readBinaryPOD(std::istream &in, T &val) {
    in.read(reinterpret_cast<char *>(&val), sizeof(T));
  }
};

} // namespace cxl_vector::hnsw

#include "insert.h"
#include "native_io.h"
#include "search.h"
#include "update.h"

namespace cxl_vector::hnsw {
namespace detail {
template <typename dist_t> class ExactBuildGraphSource {
public:
  explicit ExactBuildGraphSource(const Builder<dist_t> &builder)
      : builder_(builder) {}

  size_t max_elements() const { return builder_.getMaxElements(); }
  size_t current_element_count() const {
    return builder_.getCurrentElementCount();
  }
  size_t M() const { return builder_.getM(); }
  size_t ef_construction() const { return builder_.getEfConstruction(); }
  int max_level() const { return builder_.getMaxLevel(); }
  uint32_t entry_point() const { return builder_.getEnterPoint(); }
  int element_level(uint32_t node_id) const {
    return builder_.getElementLevel(node_id);
  }
  labeltype external_label(uint32_t node_id) const {
    return builder_.getExternalLabel(node_id);
  }
  const void *vector_data(uint32_t node_id) const {
    return builder_.getDataByInternalId(node_id);
  }
  Storage::NeighborSpan level_neighbors(uint32_t node_id, int level) const {
    auto *links = level == 0 ? builder_.get_linklist0(node_id)
                             : builder_.get_linklist(node_id, level);
    return {links + 1, builder_.getListCount(links)};
  }
  bool is_deleted(uint32_t node_id) const {
    return builder_.isMarkedDeleted(node_id);
  }

private:
  const Builder<dist_t> &builder_;
};

} // namespace detail

template <typename dist_t>
std::unique_ptr<Index<dist_t>>
convert_builder(const Builder<dist_t> &builder, size_t dim, Metric metric,
                std::unique_ptr<CxlAllocator> allocator = {}) {
  using Scalar = typename Index<dist_t>::Scalar;
  if (!dim || dim > UINT32_MAX ||
      builder.getDataSize() != dim * sizeof(Scalar) ||
      (std::is_same_v<Scalar, uint8_t> && metric != Metric::L2))
    throw std::invalid_argument("HNSW builder dimension or encoding mismatch");
  return materialize<dist_t>(detail::ExactBuildGraphSource<dist_t>(builder),
                             dim, metric, std::move(allocator));
}

} // namespace cxl_vector::hnsw
