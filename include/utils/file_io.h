#pragma once

#include <cerrno>
#include <cstddef>
#include <string>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cxl_vector::io {

class ScopedFD {
public:
  explicit ScopedFD(int fd) : fd_(fd) {}
  ScopedFD(const ScopedFD &) = delete;
  ScopedFD &operator=(const ScopedFD &) = delete;
  ~ScopedFD() {
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }
  int get() const { return fd_; }
  void close() {
    if (fd_ >= 0) {
      const int fd = std::exchange(fd_, -1);
      if (::close(fd) != 0) {
        throw std::system_error(errno, std::generic_category(), "close");
      }
    }
  }

private:
  int fd_{-1};
};

struct FileChunk {
  const char *src{nullptr};
  char *dst{nullptr};
  std::size_t size{0};
  off_t offset{0};
  const char *name{"unnamed"};
};

void write_exact(int fd, const char *src, size_t size, off_t offset,
                 const char *name = "index");
void read_exact(int fd, char *dst, size_t size, off_t offset);
// Publish a complete index only after all writes and close have succeeded.
void write_index(const std::string &path, const void *header,
                 std::size_t header_bytes,
                 const std::vector<FileChunk> &segments);
void read_chunks(int fd, const std::vector<FileChunk> &segments,
                 size_t total_bytes);

} // namespace cxl_vector::io
