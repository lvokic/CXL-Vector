#pragma once

#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>

namespace cxl_vector::tools {
inline size_t dimension(std::string_view text) {
  uint32_t dim = 0;
  const auto end = text.data() + text.size();
  auto result = std::from_chars(text.data(), end, dim);
  if (result.ec != std::errc{} || result.ptr != end || dim == 0)
    throw std::invalid_argument("Expected a positive HNSW dimension");
  return dim;
}

// Create a sibling file so that link() can publish it without replacing
// another writer's output. Unlink the temporary name on every exit path.
class TemporaryFile {
public:
  explicit TemporaryFile(const std::string &output)
      : path_(output + ".tmp.XXXXXX"), fd_(::mkstemp(path_.data())) {
    if (fd_ < 0)
      throw std::system_error(errno, std::generic_category(), output);
  }
  TemporaryFile(const TemporaryFile &) = delete;
  TemporaryFile &operator=(const TemporaryFile &) = delete;
  ~TemporaryFile() {
    ::close(fd_);
    ::unlink(path_.c_str());
  }

  const std::string &path() const { return path_; }
  int fd() const { return fd_; }

  void publish(const std::string &output) const {
    if (::link(path_.c_str(), output.c_str()) != 0)
      throw std::system_error(errno, std::generic_category(), output);
  }

private:
  std::string path_;
  int fd_;
};
} // namespace cxl_vector::tools
