#pragma once

#include <cerrno>
#include <cstddef>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

namespace cxl_vector::detail {

// Non-owning views must not outlive the mapping. Keep input files unchanged
// during conversion so a concurrent truncation cannot invalidate the mapping.
template <class T = char> class MappedFile {
  struct Unmap {
    size_t bytes;
    void operator()(const T *p) const noexcept {
      ::munmap(const_cast<T *>(p), bytes);
    }
  };
  std::unique_ptr<const T[], Unmap> mapping_{nullptr, Unmap{0}};

public:
  MappedFile() = default;
  explicit MappedFile(const std::string &path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
      throw std::system_error(errno, std::generic_category(), path);
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      const int error = errno;
      ::close(fd);
      throw std::system_error(error, std::generic_category(), path);
    }
    if (!S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size % sizeof(T)) {
      ::close(fd);
      throw std::runtime_error("Invalid input file size: " + path);
    }
    const auto bytes = static_cast<size_t>(st.st_size);
    void *p = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    const int error = errno;
    ::close(fd);
    if (p == MAP_FAILED)
      throw std::system_error(error, std::generic_category(), path);
    mapping_ = decltype(mapping_)(static_cast<const T *>(p), Unmap{bytes});
    ::madvise(p, bytes, MADV_SEQUENTIAL);
  }

  const T *data() const noexcept { return mapping_.get(); }
  size_t bytes() const noexcept { return mapping_.get_deleter().bytes; }
};

} // namespace cxl_vector::detail
