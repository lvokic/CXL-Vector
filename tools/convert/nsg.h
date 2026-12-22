#pragma once

#include "nsg/index.h"

namespace cxl_vector::nsg {

class Importer {
public:
  template <class T>
  static void load(Index &index, const char *filename, const T *data,
                   const LayoutConfig &config);
};

} // namespace cxl_vector::nsg
