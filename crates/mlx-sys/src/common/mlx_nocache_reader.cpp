#include "mlx_nocache_reader.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef __APPLE__
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mlx_node {

namespace {

#ifdef __APPLE__

constexpr size_t kPageAlign = 16 * 1024;             // 16 KiB (Apple Silicon page size)
constexpr size_t kBounceBytes = 4 * 1024 * 1024;     // 4 MiB aligned bounce chunk
constexpr size_t kMaxBounceBuffers = 8;              // 32 MiB transient peak RSS
constexpr size_t kParallelReadMinBytes = 8 * 1024 * 1024;    // 8 MiB
constexpr size_t kParallelMinSliceBytes = 2 * 1024 * 1024;   // 2 MiB per worker slice
constexpr size_t kParallelWorkers = 4;
constexpr uint64_t kDefaultThresholdBytes = 1ULL << 20;  // 1 MiB

constexpr size_t align_up(size_t value, size_t alignment) noexcept {
  return (value + (alignment - 1)) & ~(alignment - 1);
}

std::string to_lower_ascii(const char* raw) {
  std::string out;
  if (!raw) {
    return out;
  }
  while (*raw != '\0') {
    out.push_back(static_cast<char>(
        std::tolower(static_cast<unsigned char>(*raw))));
    ++raw;
  }
  return out;
}

bool parse_u64_strict(const char* raw, uint64_t* out) noexcept {
  if (!raw || *raw == '\0') {
    return false;
  }
  // Reject leading signs or whitespace so "-1" never wraps.
  if (!std::isdigit(static_cast<unsigned char>(*raw))) {
    return false;
  }
  errno = 0;
  char* end = nullptr;
  unsigned long long val = std::strtoull(raw, &end, 10);
  if (errno != 0 || end == raw || *end != '\0') {
    return false;
  }
  *out = static_cast<uint64_t>(val);
  return true;
}

/// Bounded pool of 16 KiB-aligned 4 MiB bounce buffers.
/// Held via `std::weak_ptr` by active `NocacheFdReader` instances so all
/// buffers are freed automatically once model loading completes.
class AlignedBouncePool
    : public std::enable_shared_from_this<AlignedBouncePool> {
 public:
  class Lease {
   public:
    Lease(std::shared_ptr<AlignedBouncePool> pool, char* ptr) noexcept
        : pool_(std::move(pool)), ptr_(ptr) {}

    ~Lease() {
      if (pool_ && ptr_) {
        pool_->release(ptr_);
      }
    }

    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;

    Lease(Lease&& other) noexcept
        : pool_(std::move(other.pool_)), ptr_(other.ptr_) {
      other.ptr_ = nullptr;
    }

    Lease& operator=(Lease&& other) noexcept {
      if (this != &other) {
        if (pool_ && ptr_) {
          pool_->release(ptr_);
        }
        pool_ = std::move(other.pool_);
        ptr_ = other.ptr_;
        other.ptr_ = nullptr;
      }
      return *this;
    }

    char* data() const noexcept { return ptr_; }

   private:
    std::shared_ptr<AlignedBouncePool> pool_;
    char* ptr_ = nullptr;
  };

  AlignedBouncePool() = default;

  ~AlignedBouncePool() {
    for (char* ptr : free_list_) {
      std::free(ptr);
    }
  }

  AlignedBouncePool(const AlignedBouncePool&) = delete;
  AlignedBouncePool& operator=(const AlignedBouncePool&) = delete;

  Lease acquire() {
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
      if (!free_list_.empty()) {
        char* ptr = free_list_.back();
        free_list_.pop_back();
        return Lease(shared_from_this(), ptr);
      }
      if (allocated_ < kMaxBounceBuffers) {
        ++allocated_;
        lock.unlock();
        void* raw = nullptr;
        int rc = ::posix_memalign(&raw, kPageAlign, kBounceBytes);
        if (rc != 0 || !raw) {
          lock.lock();
          --allocated_;
          cv_.notify_one();
          throw std::bad_alloc();
        }
        return Lease(shared_from_this(), static_cast<char*>(raw));
      }
      cv_.wait(lock);
    }
  }

 private:
  void release(char* ptr) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    free_list_.push_back(ptr);
    cv_.notify_one();
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<char*> free_list_;
  size_t allocated_ = 0;
};

std::shared_ptr<AlignedBouncePool> acquire_bounce_pool() {
  static std::mutex mu;
  static std::weak_ptr<AlignedBouncePool> weak;
  std::lock_guard<std::mutex> lock(mu);
  auto pool = weak.lock();
  if (!pool) {
    pool = std::make_shared<AlignedBouncePool>();
    weak = pool;
  }
  return pool;
}

/// Dedicated worker pool for splitting single large tensors (>= 8 MiB) across
/// concurrent aligned `pread` calls. Kept separate from MLX's `io::thread_pool`
/// to prevent pool-starvation deadlock, and held via `std::weak_ptr` so worker
/// threads exit cleanly once all readers are dropped.
class ParallelReadPool {
 public:
  explicit ParallelReadPool(size_t num_workers) {
    workers_.reserve(num_workers);
    for (size_t i = 0; i < num_workers; ++i) {
      workers_.emplace_back([this]() { worker_loop(); });
    }
  }

  ~ParallelReadPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopping_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) {
        t.join();
      }
    }
  }

  ParallelReadPool(const ParallelReadPool&) = delete;
  ParallelReadPool& operator=(const ParallelReadPool&) = delete;

  template <typename Fn>
  std::future<void> submit(Fn&& fn) {
    auto task = std::make_shared<std::packaged_task<void()>>(
        std::forward<Fn>(fn));
    auto fut = task->get_future();
    {
      std::lock_guard<std::mutex> lock(mu_);
      tasks_.push([task = std::move(task)]() { (*task)(); });
    }
    cv_.notify_one();
    return fut;
  }

 private:
  void worker_loop() {
    for (;;) {
      std::function<void()> job;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this]() { return stopping_ || !tasks_.empty(); });
        if (stopping_ && tasks_.empty()) {
          return;
        }
        job = std::move(tasks_.front());
        tasks_.pop();
      }
      job();
    }
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::queue<std::function<void()>> tasks_;
  std::vector<std::thread> workers_;
  bool stopping_ = false;
};

std::shared_ptr<ParallelReadPool> acquire_parallel_pool() {
  static std::mutex mu;
  static std::weak_ptr<ParallelReadPool> weak;
  std::lock_guard<std::mutex> lock(mu);
  auto pool = weak.lock();
  if (!pool) {
    pool = std::make_shared<ParallelReadPool>(kParallelWorkers);
    weak = pool;
  }
  return pool;
}

/// Performs an aligned `pread` loop until `req_len` bytes are read or EOF.
/// Returns total bytes read; throws `std::runtime_error` on hard error or if
/// EOF is reached before `min_needed` bytes.
size_t pread_aligned_chunk(
    int fd,
    char* aligned_dst,
    size_t req_len,
    size_t aligned_off,
    size_t min_needed,
    const std::string& label) {
  size_t total = 0;
  while (total < req_len) {
    const ssize_t got = ::pread(
        fd,
        aligned_dst + total,
        req_len - total,
        static_cast<off_t>(aligned_off + total));
    if (got > 0) {
      total += static_cast<size_t>(got);
      continue;
    }
    if (got == 0) {
      break;  // EOF
    }
    if (errno == EINTR) {
      continue;
    }
    std::ostringstream msg;
    msg << "[NocacheFdReader] pread failed on " << label
        << " at offset " << (aligned_off + total)
        << ": " << std::strerror(errno);
    throw std::runtime_error(msg.str());
  }
  if (total < min_needed) {
    std::ostringstream msg;
    msg << "[NocacheFdReader] short read on " << label
        << " at offset " << aligned_off
        << " (got " << total << " bytes, needed " << min_needed << ")";
    throw std::runtime_error(msg.str());
  }
  return total;
}

class NocacheFdReader final : public mlx::core::io::Reader {
 public:
  using SliceHook = std::function<void(size_t offset, size_t len, bool is_final_slice)>;

  explicit NocacheFdReader(std::string path, SliceHook slice_hook = {})
      : path_(std::move(path)),
        bounce_pool_(acquire_bounce_pool()),
        parallel_pool_(acquire_parallel_pool()),
        slice_hook_(std::move(slice_hook)) {
    int fd = -1;
    do {
      fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
      good_.store(false, std::memory_order_release);
      return;
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
      ::close(fd);
      good_.store(false, std::memory_order_release);
      return;
    }

    // Best-effort macOS UBC bypass + disable speculative sequential readahead.
    // Ignore failures on exotic filesystems (e.g. NFS/FUSE) so loads still work.
    (void)::fcntl(fd, F_NOCACHE, 1);
    (void)::fcntl(fd, F_RDAHEAD, 0);

    fd_ = fd;
    file_size_ = static_cast<size_t>(st.st_size);
    good_.store(true, std::memory_order_release);
  }

  ~NocacheFdReader() override {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  NocacheFdReader(const NocacheFdReader&) = delete;
  NocacheFdReader& operator=(const NocacheFdReader&) = delete;

  bool is_open() const override { return fd_ >= 0; }

  bool good() const override {
    return fd_ >= 0 && good_.load(std::memory_order_acquire);
  }

  size_t file_size() const noexcept { return file_size_; }

  size_t tell() override {
    std::lock_guard<std::mutex> lock(pos_mu_);
    return pos_;
  }

  void seek(int64_t off, std::ios_base::seekdir way) override {
    if (fd_ < 0) {
      good_.store(false, std::memory_order_release);
      throw std::runtime_error("[NocacheFdReader] seek on closed reader " + path_);
    }
    std::lock_guard<std::mutex> lock(pos_mu_);
    int64_t base = 0;
    if (way == std::ios_base::beg) {
      base = 0;
    } else if (way == std::ios_base::cur) {
      base = static_cast<int64_t>(pos_);
    } else if (way == std::ios_base::end) {
      base = static_cast<int64_t>(file_size_);
    } else {
      good_.store(false, std::memory_order_release);
      throw std::runtime_error("[NocacheFdReader] invalid seekdir on " + path_);
    }
    const int64_t target = base + off;
    if (target < 0) {
      good_.store(false, std::memory_order_release);
      throw std::runtime_error("[NocacheFdReader] negative seek offset on " + path_);
    }
    pos_ = static_cast<size_t>(target);
  }

  void read(char* data, size_t n) override {
    size_t start_pos = 0;
    {
      std::lock_guard<std::mutex> lock(pos_mu_);
      start_pos = pos_;
    }
    read(data, n, start_pos);
    {
      std::lock_guard<std::mutex> lock(pos_mu_);
      pos_ = start_pos + n;
    }
  }

  void read(char* data, size_t n, size_t offset) override {
    if (n == 0) {
      return;
    }
    if (fd_ < 0) {
      good_.store(false, std::memory_order_release);
      throw std::runtime_error("[NocacheFdReader] read on closed reader " + path_);
    }
    if (offset > file_size_ || n > file_size_ - offset) {
      good_.store(false, std::memory_order_release);
      std::ostringstream msg;
      msg << "[NocacheFdReader] read range [" << offset << ", " << offset
          << "+" << n << ") exceeds file size " << file_size_
          << " for " << path_;
      throw std::runtime_error(msg.str());
    }

    try {
      if (n >= kParallelReadMinBytes && parallel_pool_) {
        read_range_parallel(data, n, offset);
      } else {
        read_range_single(data, n, offset);
      }
    } catch (...) {
      good_.store(false, std::memory_order_release);
      throw;
    }
  }

  std::string label() const override { return "nocache file " + path_; }

 private:
  void read_range_single(char* data, size_t n, size_t offset) const {
    size_t cur_off = offset;
    char* dst = data;
    size_t remaining = n;

    // Zero-copy direct fast path when offset and destination are 16 KiB-aligned.
    if ((cur_off & (kPageAlign - 1)) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) & (kPageAlign - 1)) == 0 &&
        remaining >= kPageAlign) {
      size_t bulk = remaining & ~(kPageAlign - 1);
      while (bulk > 0) {
        const size_t chunk = std::min(bulk, kBounceBytes);
        (void)pread_aligned_chunk(fd_, dst, chunk, cur_off, chunk, path_);
        cur_off += chunk;
        dst += chunk;
        bulk -= chunk;
        remaining -= chunk;
      }
      if (remaining == 0) {
        return;
      }
    }

    auto lease = bounce_pool_->acquire();
    char* bounce = lease.data();
    while (remaining > 0) {
      const size_t aligned_off = cur_off & ~(kPageAlign - 1);
      const size_t head_skip = cur_off - aligned_off;
      const size_t max_take = kBounceBytes - head_skip;
      const size_t take = std::min(remaining, max_take);
      const size_t min_needed = head_skip + take;
      // Always request a 16 KiB multiple so XNU keeps F_NOCACHE active even
      // on the final partial page at EOF (pread returns short up to file_size_).
      const size_t req_len =
          std::min(kBounceBytes, align_up(min_needed, kPageAlign));
      (void)pread_aligned_chunk(
          fd_, bounce, req_len, aligned_off, min_needed, path_);
      std::memcpy(dst, bounce + head_skip, take);
      cur_off += take;
      dst += take;
      remaining -= take;
    }
  }

  void read_range_parallel(char* data, size_t n, size_t offset) const {
    // Split into roughly equal slices (>= 2 MiB each, 16 KiB-aligned internal
    // boundaries) so worker threads never overlap on the same 16 KiB pages.
    const size_t raw_slice = (n + kParallelWorkers - 1) / kParallelWorkers;
    const size_t slice_step = std::max(kParallelMinSliceBytes, align_up(raw_slice, kPageAlign));
    std::vector<std::future<void>> futures;
    futures.reserve(kParallelWorkers);

    // RAII safety net: even if `submit()` throws mid-loop or the final slice
    // throws on the calling thread, EVERY already-submitted worker MUST finish
    // before this frame unwinds and the caller destroys `data` or `this`.
    struct FutureDrainGuard {
      std::vector<std::future<void>>& futs;
      ~FutureDrainGuard() noexcept {
        for (auto& fut : futs) {
          if (fut.valid()) {
            try {
              fut.wait();
            } catch (...) {
            }
          }
        }
      }
    } drain_guard{futures};

    std::exception_ptr first_error;
    size_t cur_off = offset;
    char* dst = data;
    size_t remaining = n;
    while (remaining > 0) {
      size_t slice = std::min(remaining, slice_step);
      // Snap slice end to a 16 KiB boundary if not at the end of the tensor so
      // adjacent workers don't double-read a shared boundary page.
      if (slice < remaining) {
        const size_t end_off = cur_off + slice;
        const size_t aligned_end = end_off & ~(kPageAlign - 1);
        if (aligned_end > cur_off) {
          slice = aligned_end - cur_off;
        }
      }
      if (remaining - slice == 0) {
        // Run the last slice on the calling thread to avoid idle wait, capturing
        // any exception so we still drain every submitted worker future below.
        try {
          if (slice_hook_) {
            slice_hook_(cur_off, slice, true);
          }
          read_range_single(dst, slice, cur_off);
        } catch (...) {
          if (!first_error) {
            first_error = std::current_exception();
          }
        }
        break;
      }
      futures.push_back(parallel_pool_->submit([this, dst, slice, cur_off]() {
        if (slice_hook_) {
          slice_hook_(cur_off, slice, false);
        }
        read_range_single(dst, slice, cur_off);
      }));
      cur_off += slice;
      dst += slice;
      remaining -= slice;
    }

    for (auto& fut : futures) {
      try {
        fut.get();
      } catch (...) {
        if (!first_error) {
          first_error = std::current_exception();
        }
      }
    }
    if (first_error) {
      std::rethrow_exception(first_error);
    }
  }

  std::string path_;
  int fd_ = -1;
  size_t file_size_ = 0;
  std::atomic<bool> good_{false};
  std::mutex pos_mu_;
  size_t pos_ = 0;
  std::shared_ptr<AlignedBouncePool> bounce_pool_;
  std::shared_ptr<ParallelReadPool> parallel_pool_;
  SliceHook slice_hook_;
};

#endif  // __APPLE__

}  // namespace

uint64_t safetensors_nocache_threshold_bytes() noexcept {
#ifdef __APPLE__
  const std::string mode = to_lower_ascii(std::getenv("MLX_SAFETENSORS_NOCACHE"));
  if (mode == "0" || mode == "false" || mode == "off" || mode == "no") {
    return std::numeric_limits<uint64_t>::max();
  }
  if (mode == "1" || mode == "true" || mode == "on" || mode == "yes") {
    return 0;
  }
  uint64_t parsed = 0;
  if (parse_u64_strict(
          std::getenv("MLX_SAFETENSORS_NOCACHE_THRESHOLD_BYTES"), &parsed)) {
    return parsed;
  }
  return kDefaultThresholdBytes;
#else
  return std::numeric_limits<uint64_t>::max();
#endif
}

bool should_use_nocache_reader(const char* path, int32_t mode) noexcept {
#ifdef __APPLE__
  if (!path || mode < 0) {
    return false;
  }
  if (mode > 0) {
    struct stat st {};
    return ::stat(path, &st) == 0 && S_ISREG(st.st_mode);
  }
  const uint64_t threshold = safetensors_nocache_threshold_bytes();
  if (threshold == std::numeric_limits<uint64_t>::max()) {
    return false;
  }
  struct stat st {};
  if (::stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
    return false;
  }
  return static_cast<uint64_t>(st.st_size) >= threshold;
#else
  (void)path;
  (void)mode;
  return false;
#endif
}

std::shared_ptr<mlx::core::io::Reader> make_nocache_fd_reader(
    const std::string& path) {
#ifdef __APPLE__
  return std::make_shared<NocacheFdReader>(path);
#else
  (void)path;
  throw std::runtime_error(
      "[NocacheFdReader] F_NOCACHE reader is only supported on Apple platforms");
#endif
}

bool nocache_read_raw_range(
    const char* path,
    uint64_t file_offset,
    uint8_t* out,
    size_t out_len) noexcept {
#ifdef __APPLE__
  if (!path || (!out && out_len > 0)) {
    return false;
  }
  try {
    NocacheFdReader reader(path);
    if (!reader.is_open() || !reader.good()) {
      std::cerr << "[MLX] mlx_safetensor_read_raw: cannot open " << path
                << std::endl;
      return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(reader.file_size());
    const uint64_t end = file_offset + static_cast<uint64_t>(out_len);
    if (end < file_offset /* overflow */ || end > file_size) {
      std::cerr << "[MLX] mlx_safetensor_read_raw: range [" << file_offset
                << ", " << end << ") exceeds file size " << file_size
                << " for " << path << std::endl;
      return false;
    }
    reader.read(
        reinterpret_cast<char*>(out),
        out_len,
        static_cast<size_t>(file_offset));
    return true;
  } catch (const std::exception& e) {
    std::cerr << "[MLX] mlx_safetensor_read_raw: " << e.what() << std::endl;
    return false;
  } catch (...) {
    std::cerr << "[MLX] mlx_safetensor_read_raw: unknown error" << std::endl;
    return false;
  }
#else
  (void)path;
  (void)file_offset;
  (void)out;
  (void)out_len;
  return false;
#endif
}

bool nocache_reader_selftest_parallel_exception_drain(const char* path) noexcept {
#ifdef __APPLE__
  if (!path) {
    return false;
  }
  try {
    constexpr size_t kTestBytes = kParallelReadMinBytes;  // 8 MiB -> 4 slices (3 worker + 1 final)
    // Case 1: calling-thread final slice throws immediately while all 3
    // background worker slices are still sleeping and about to write into `buf`.
    {
      std::atomic<int> active{0};
      std::atomic<int> completed{0};
      NocacheFdReader reader(
          std::string(path),
          [&active, &completed](size_t /*off*/, size_t /*len*/, bool is_final) {
            if (is_final) {
              throw std::runtime_error("injected final-slice read error");
            }
            active.fetch_add(1, std::memory_order_acq_rel);
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            completed.fetch_add(1, std::memory_order_acq_rel);
            active.fetch_sub(1, std::memory_order_acq_rel);
          });
      if (!reader.is_open() || reader.file_size() < kTestBytes) {
        return false;
      }
      std::vector<char> buf(kTestBytes, 0x5A);
      bool caught = false;
      try {
        reader.read(buf.data(), buf.size(), 0);
      } catch (const std::runtime_error&) {
        caught = true;
        // CRITICAL: all background workers MUST already have finished before
        // `read()` unwound and BEFORE `buf` / `reader` are destroyed.
        if (active.load(std::memory_order_acquire) != 0) {
          return false;
        }
        if (completed.load(std::memory_order_acquire) != 3) {
          return false;
        }
      }
      if (!caught || reader.good()) {
        return false;
      }
    }

    // Case 2: one worker slice throws immediately while sibling workers sleep.
    {
      std::atomic<int> active{0};
      std::atomic<int> completed{0};
      NocacheFdReader reader(
          std::string(path),
          [&active, &completed](size_t off, size_t /*len*/, bool is_final) {
            if (!is_final && off == 0) {
              throw std::runtime_error("injected worker-slice read error");
            }
            if (!is_final) {
              active.fetch_add(1, std::memory_order_acq_rel);
              std::this_thread::sleep_for(std::chrono::milliseconds(30));
              completed.fetch_add(1, std::memory_order_acq_rel);
              active.fetch_sub(1, std::memory_order_acq_rel);
            }
          });
      if (!reader.is_open() || reader.file_size() < kTestBytes) {
        return false;
      }
      std::vector<char> buf(kTestBytes, 0x3C);
      bool caught = false;
      try {
        reader.read(buf.data(), buf.size(), 0);
      } catch (const std::runtime_error&) {
        caught = true;
        if (active.load(std::memory_order_acquire) != 0) {
          return false;
        }
        if (completed.load(std::memory_order_acquire) != 2) {
          return false;
        }
      }
      if (!caught || reader.good()) {
        return false;
      }
    }
    return true;
  } catch (...) {
    return false;
  }
#else
  (void)path;
  return true;
#endif
}

}  // namespace mlx_node
