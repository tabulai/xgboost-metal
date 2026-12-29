#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace metalgb {
struct Extent { std::size_t x{1}, y{1}, z{1}; };

class Buffer {
 public:
  Buffer() = default;
  explicit Buffer(std::size_t bytes);
  Buffer(void const* data, std::size_t bytes);
  template <class T> explicit Buffer(std::span<T const> data) : Buffer(data.data(), data.size_bytes()) {}
  // Contents are unspecified until the producer has written every element.
  static Buffer for_overwrite(std::size_t bytes);
  static std::size_t page_size();
  // Wrap page-aligned host memory zero-copy when possible; falls back to copying.
  static Buffer view_readonly(void const* data, std::size_t bytes, bool* zero_copied = nullptr);
  // Wrap the enclosing VM pages of [data, data + bytes) zero-copy for synchronous
  // read-only GPU kernels, returning the sub-page byte offset into the buffer.
  static Buffer view_subrange_readonly(void const* data, std::size_t bytes,
                                       std::size_t& byte_offset, bool* zero_copied = nullptr,
                                       bool prefer_zero_copy = false);
  [[nodiscard]] void* data() const {
    return ptr_ ? static_cast<char*>(ptr_) + offset_ : nullptr;
  }
  [[nodiscard]] std::size_t size() const { return bytes_; }
  [[nodiscard]] std::size_t offset() const { return offset_; }
  [[nodiscard]] void* native() const { return object_.get(); }
  [[nodiscard]] Buffer prefix(std::size_t bytes) const;
  [[nodiscard]] Buffer subrange(std::size_t byte_offset, std::size_t bytes) const;
  // Grow geometrically, preserving only the initialized prefix. Returns true
  // when a new allocation was needed; size() is the resulting byte capacity.
  bool reserve(std::size_t bytes, std::size_t preserve_bytes);
  template <class T> [[nodiscard]] T* as() const { return static_cast<T*>(data()); }
  explicit operator bool() const { return static_cast<bool>(object_); }
  // Host references to the allocation, including prefixes. Committed Metal
  // commands retain the native buffer separately and are not counted.
  [[nodiscard]] long use_count() const { return object_.use_count(); }
  void zero() const { if (bytes_) std::memset(data(), 0, bytes_); }
 private:
  std::shared_ptr<void> object_;
  void* ptr_{nullptr};
  std::size_t offset_{0};
  std::size_t bytes_{0};
};

struct Timing { std::string label; double gpu_seconds; };
class Runtime {
 public:
  static Runtime& get();
  Runtime(Runtime const&) = delete;
  Runtime& operator=(Runtime const&) = delete;
  [[nodiscard]] std::string info() const;
  [[nodiscard]] void* device() const;
  [[nodiscard]] void* queue() const;
  [[nodiscard]] std::uint64_t recommended_working_set() const;
  [[nodiscard]] void* pipeline(std::string_view name);
  [[nodiscard]] bool fits_threadgroup_memory(std::string_view name);
  static void const* shared_mtl_buffer_contents(void* mtl_buffer);
 private:
  friend class Command;
  friend class Buffer;
  Runtime();
  ~Runtime();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class Command {
 public:
  explicit Command(std::string_view label, bool coalesce = false, bool compute_fill = false,
                   bool record_only = false);
  ~Command();
  Command(Command const&) = delete;
  Command& operator=(Command const&) = delete;
  void dispatch(std::string_view kernel, std::initializer_list<Buffer> buffers,
                void const* params, std::size_t size, Extent groups, Extent threads = {256, 1, 1},
                std::size_t threadgroup_bytes = 0);
  template<class P> void dispatch(std::string_view kernel, std::initializer_list<Buffer> buffers,
                                  P const& params, Extent groups, Extent threads = {256, 1, 1},
                                  std::size_t threadgroup_bytes = 0) {
    dispatch(kernel, buffers, &params, sizeof(P), groups, threads, threadgroup_bytes);
  }
  void dispatch_indirect(std::string_view kernel, std::initializer_list<Buffer> buffers,
                          void const* params, std::size_t size, Buffer const& arguments,
                          Extent threads = {256, 1, 1});
  template<class P> void dispatch_indirect(std::string_view kernel, std::initializer_list<Buffer> buffers,
                                          P const& params, Buffer const& arguments,
                                          Extent threads = {256, 1, 1}) {
    dispatch_indirect(kernel, buffers, &params, sizeof(P), arguments, threads);
  }
  void zero(Buffer const& buffer);
  void set_coalescing(bool enabled);
  // Open/close an MTLDispatchTypeConcurrent compute encoder so independent
  // dispatches (e.g., numeric and categorical split evaluators on disjoint
  // outputs) overlap on the GPU with full barriers before and after the span.
  void begin_concurrent(std::string_view profile_label = "concurrent");
  void end_concurrent();
  // Encode multiple independent recorded commands in lockstep inside one
  // MTLDispatchTypeConcurrent compute encoder with buffer barriers between steps.
  void replay_concurrent(std::span<Command const* const> lanes);
  // Submit the work encoded so far and continue in a new command buffer on
  // the same queue. Queue order and tracked buffers keep the dispatch order.
  void flush();
  // Submit without waiting. Encoding is no longer allowed; wait() still
  // reports completion, errors and GPU time for every submitted buffer.
  void commit();
  [[nodiscard]] bool completed() const;
  // Waits for the last command buffer and checks all of them. The result is
  // the sum of their GPU intervals, excluding idle time between them.
  double wait();
  [[nodiscard]] std::size_t encoder_count() const { return encoder_count_; }
 private:
  struct RecordedOp {
    bool indirect{false};
    char kernel[96]{};
    std::uint8_t kernel_len{0};
    Buffer buffers[32];
    std::uint8_t num_buffers{0};
    std::uint8_t params[256]{};
    std::uint16_t param_size{0};
    Buffer indirect_args;
    Extent groups{};
    Extent threads{256, 1, 1};
    std::size_t threadgroup_bytes{0};
  };
  void* begin_compute(std::string_view kernel);
  void end_compute();
  void submit_current();
  // Optional per-dispatch timestamps (METALGB_DISPATCH_PROFILE=<path>).
  struct Profile;
  std::unique_ptr<Profile> profile_;
  std::vector<void*> flushed_;
  std::vector<RecordedOp> recorded_;
  std::string label_;
  bool started_{false};
  bool record_only_{false};
  void* object_{nullptr};
  void* encoder_{nullptr};
  std::size_t encoder_count_{0};
  bool coalesce_{false}, compute_fill_{false}, concurrent_{false};
  bool submitted_{false};
};
inline std::size_t div_up(std::size_t n, std::size_t d) { return (n + d - 1) / d; }
}  // namespace metalgb
