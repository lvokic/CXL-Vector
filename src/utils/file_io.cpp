#include "utils/file_io.h"
#include "utils/parallel.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/stat.h>

namespace cxl_vector::io {
namespace {
constexpr std::size_t kParallelIOChunkBytes = 16ull << 20;
constexpr std::size_t kParallelIOMinBytes = 32ull << 20;
std::atomic<std::size_t> g_pwrite_staged_fallbacks{0};

std::string chunk_context(const char *op, const char *name, std::size_t size,
                          off_t offset, const char *ptr) {
  return std::string(op) + " segment=" + (name != nullptr ? name : "unnamed") +
         " offset=" + std::to_string(static_cast<long long>(offset)) +
         " size=" + std::to_string(size) +
         " ptr=" + std::to_string(reinterpret_cast<std::uintptr_t>(ptr));
}

void write_raw(int fd, const char *src, std::size_t size, off_t offset,
               const char *name) {
  std::size_t written = 0;
  while (written < size) {
    const ssize_t rc = ::pwrite(fd, src + written, size - written,
                                offset + static_cast<off_t>(written));
    if (rc < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int error = errno;
      throw std::system_error(
          error, std::generic_category(),
          chunk_context("pwrite", name, size - written,
                        offset + static_cast<off_t>(written), src + written));
    }
    if (rc == 0) {
      throw std::runtime_error("pwrite returned 0 before completion");
    }
    written += static_cast<std::size_t>(rc);
  }
}

void write_staged(int fd, const char *src, std::size_t size, off_t offset,
                  const char *name) {
  thread_local std::vector<char> staging;
  if (staging.size() < kParallelIOChunkBytes) {
    staging.resize(kParallelIOChunkBytes);
  }

  std::size_t copied = 0;
  while (copied < size) {
    const std::size_t todo =
        std::min<std::size_t>(kParallelIOChunkBytes, size - copied);
    std::memcpy(staging.data(), src + copied, todo);
    write_raw(fd, staging.data(), todo, offset + static_cast<off_t>(copied),
              name);
    copied += todo;
  }
}

// Keep small files serial. Large segments can span many independent chunks.
template <class Run>
void for_chunks(const std::vector<FileChunk> &segments, size_t total_bytes,
                Run run) {
  std::vector<FileChunk> chunks;
  for (auto part : segments) {
    size_t remaining = part.size;
    while (remaining) {
      part.size = std::min(remaining, kParallelIOChunkBytes);
      chunks.push_back(part);
      remaining -= part.size;
      part.offset += static_cast<off_t>(part.size);
      if (part.src)
        part.src += part.size;
      if (part.dst)
        part.dst += part.size;
    }
  }
  auto process = [&](size_t first, size_t last) {
    for (size_t i = first; i < last; ++i)
      run(chunks[i]);
  };
  if (total_bytes < kParallelIOMinBytes)
    process(0, chunks.size());
  else
    parallel::for_range(chunks.size(), process, 1);
}
} // namespace

void write_exact(int fd, const char *src, std::size_t size, off_t offset,
                 const char *name) {
  try {
    write_raw(fd, src, size, offset, name);
  } catch (const std::system_error &err) {
    if (err.code().value() != EFAULT) {
      throw;
    }
    const std::size_t fallback_idx =
        g_pwrite_staged_fallbacks.fetch_add(1, std::memory_order_relaxed);
    if (fallback_idx < 8) {
      std::cerr << "[CXL-Vector] pwrite EFAULT for "
                << (name != nullptr ? name : "unnamed")
                << " at file_offset=" << static_cast<long long>(offset)
                << " size=" << size
                << "; retrying through a DRAM staging buffer" << std::endl;
    }
    write_staged(fd, src, size, offset, name);
  }
}

void read_exact(int fd, char *dst, std::size_t size, off_t offset) {
  std::size_t read_bytes = 0;
  while (read_bytes < size) {
    const ssize_t rc = ::pread(fd, dst + read_bytes, size - read_bytes,
                               offset + static_cast<off_t>(read_bytes));
    if (rc < 0) {
      if (errno == EINTR) {
        continue;
      }
      throw std::system_error(errno, std::generic_category(), "pread");
    }
    if (rc == 0) {
      throw std::runtime_error("Unexpected EOF during index load");
    }
    read_bytes += static_cast<std::size_t>(rc);
  }
}

void write_index(const std::string &path, const void *header,
                 std::size_t header_bytes,
                 const std::vector<FileChunk> &segments) {
  if (path.empty() || path.find('\0') != std::string::npos)
    throw std::invalid_argument("Invalid index path");

  struct stat existing {};
  const bool replace = ::lstat(path.c_str(), &existing) == 0;
  if (!replace && errno != ENOENT)
    throw std::system_error(errno, std::generic_category(), path);
  if (replace && !S_ISREG(existing.st_mode))
    throw std::invalid_argument("Index destination must be a regular file");

  std::size_t bytes = header_bytes;
  for (const auto &segment : segments) {
    if (segment.size > std::numeric_limits<off_t>::max() - bytes)
      throw std::overflow_error("Index exceeds file size limit");
    bytes += segment.size;
  }

  // Keep both names on the same filesystem for atomic rename.
  std::string temp = path + ".tmp.XXXXXX";
  ScopedFD fd(::mkstemp(temp.data()));
  if (fd.get() < 0)
    throw std::system_error(errno, std::generic_category(), temp);
  try {
    if (::ftruncate(fd.get(), static_cast<off_t>(bytes)) != 0)
      throw std::system_error(errno, std::generic_category(), "ftruncate");
    write_exact(fd.get(), static_cast<const char *>(header), header_bytes, 0,
                "header");
    for_chunks(segments, bytes - header_bytes, [&](const FileChunk &chunk) {
      write_exact(fd.get(), chunk.src, chunk.size, chunk.offset, chunk.name);
    });
    if (replace && ::fchmod(fd.get(), existing.st_mode & 0777) != 0)
      throw std::system_error(errno, std::generic_category(), "fchmod");
    if (::fdatasync(fd.get()) != 0)
      throw std::system_error(errno, std::generic_category(), "fdatasync");
    fd.close();
    if (::rename(temp.c_str(), path.c_str()) != 0)
      throw std::system_error(errno, std::generic_category(), "rename index");
  } catch (...) {
    ::unlink(temp.c_str());
    throw;
  }
}

void read_chunks(int fd, const std::vector<FileChunk> &segments,
                 size_t total_bytes) {
  for_chunks(segments, total_bytes, [fd](const FileChunk &chunk) {
    read_exact(fd, chunk.dst, chunk.size, chunk.offset);
  });
}
} // namespace cxl_vector::io
