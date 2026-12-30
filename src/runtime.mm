#include "metalgb/runtime.hpp"
#include "metal_library.hpp"
#include <nlohmann/json.hpp>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/vm_page_size.h>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace metalgb {
namespace {
std::string error_text(NSError* error) {
  return error ? std::string([[error localizedDescription] UTF8String]) : "unknown Metal error";
}
template <class Range>
unsigned bind_buffers(id<MTLComputeCommandEncoder> encoder, Range const& buffers) {
  // Bind the same contiguous argument range in one call. Keep the original
  // loop for larger lists instead of imposing a new limit on Command callers.
  constexpr std::size_t capacity = 32;
  unsigned index = 0;
  if (buffers.size() > capacity) {
    for (auto const& buffer : buffers)
      [encoder setBuffer:(id<MTLBuffer>)buffer.native() offset:buffer.offset() atIndex:index++];
    return index;
  }
  id<MTLBuffer> native_buffers[capacity];
  NSUInteger offsets[capacity]{};
  for (auto const& buffer : buffers) {
    native_buffers[index] = (id<MTLBuffer>)buffer.native();
    offsets[index] = buffer.offset();
    ++index;
  }
  if (index) [encoder setBuffers:native_buffers offsets:offsets withRange:NSMakeRange(0, index)];
  return index;
}
}
struct PipelineInfo {
  id<MTLComputePipelineState> state{nil};
  std::size_t max_threads{0};
  std::size_t static_tg_mem{0};
};
struct Runtime::Impl {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLLibrary> library;
  std::size_t max_tg_mem{0};
  std::uint64_t recommended_working_set{0};
  std::map<std::string, PipelineInfo, std::less<>> pipelines;
  std::mutex mutex;
  id<MTLHeap> storage{nil};
  std::mutex storage_mutex;
  ~Impl() {
    for (auto const& [name, info] : pipelines) [info.state release];
    [storage release];
    [library release]; [queue release]; [device release];
  }
  // Repeated matrix construction otherwise faults in and zeroes a fresh
  // allocation on every call. Metal's automatic heap recycles the pages
  // only after the *native* buffer is released, including all pending GPU
  // uses. Never alias live buffers or rely on the host reference count.
  id<MTLBuffer> allocate_storage(std::size_t bytes) {
    constexpr auto options = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked;
    // Two 128.5 MiB banks (depth 12, 32 columns, 256 bins) and
    // their split queues can share the same heap. Smaller jobs grow
    // it on demand, and the working-set fraction caps smaller devices.
    // Leave one-off allocations above 256 MiB outside this heap:
    // a single large sketch buffer would displace reusable storage.
    if (bytes > (256u << 20)) return nil;
    auto limit = std::min<std::size_t>(320u << 20, recommended_working_set / 64);
    if (bytes > limit) return nil;
    auto layout = [device heapBufferSizeAndAlignWithLength:bytes options:options];
    if (!layout.size || layout.size > limit) return nil;
    std::lock_guard lock(storage_mutex);
    if (!storage || storage.size < layout.size) {
      MTLHeapDescriptor* desc = [[MTLHeapDescriptor alloc] init];
      desc.storageMode = MTLStorageModeShared;
      desc.hazardTrackingMode = MTLHazardTrackingModeTracked;
      // Leave room for a second vector and small associated metadata
      // (for example CSR values, column indices and row offsets).
      auto target = layout.size * 2 + std::min<std::size_t>(layout.size, 1u << 20);
      desc.size = std::min<std::size_t>(limit, std::bit_ceil(target));
      auto next = [device newHeapWithDescriptor:desc];
      [desc release];
      if (!next) return nil;
      [storage release];
      storage = next;
    }
    if ([storage maxAvailableSizeWithAlignment:layout.align] < layout.size) return nil;
    return [storage newBufferWithLength:bytes options:options];
  }
  PipelineInfo lookup_pipeline(std::string_view name) {
    struct LocalSlot {
      char key[128];
      std::size_t len{0};
      PipelineInfo info{};
    };
    static constexpr std::size_t kSlots = 256;
    thread_local LocalSlot cache[kSlots];
    std::size_t h = 14695981039346656037ULL;
    for (char c : name) { h ^= static_cast<unsigned char>(c); h *= 1099511628211ULL; }
    if (name.size() <= sizeof(LocalSlot::key)) {
      auto& slot = cache[h & (kSlots - 1)];
      if (slot.info.state && slot.len == name.size() && std::memcmp(slot.key, name.data(), name.size()) == 0)
        return slot.info;
    }
    PipelineInfo result{};
    {
      std::lock_guard lock(mutex);
      if (auto it = pipelines.find(name); it != pipelines.end()) {
        result = it->second;
      } else {
        @autoreleasepool {
          NSString* symbol = [NSString stringWithUTF8String:std::string(name).c_str()];
          id<MTLFunction> function = [library newFunctionWithName:symbol];
          if (!function) throw std::runtime_error("Missing Metal kernel: " + std::string(name));
          NSError* error = nil;
          auto pipeline = [device newComputePipelineStateWithFunction:function error:&error];
          [function release];
          if (!pipeline) throw std::runtime_error("Metal pipeline " + std::string(name) + ": " + error_text(error));
          result = {pipeline, static_cast<std::size_t>(pipeline.maxTotalThreadsPerThreadgroup),
                    static_cast<std::size_t>(pipeline.staticThreadgroupMemoryLength)};
          pipelines.emplace(std::string(name), result);
        }
      }
    }
    if (name.size() <= sizeof(LocalSlot::key)) {
      auto& slot = cache[h & (kSlots - 1)];
      std::memcpy(slot.key, name.data(), name.size());
      slot.len = name.size();
      slot.info = result;
    }
    return result;
  }
};
Runtime& Runtime::get() { static Runtime runtime; return runtime; }
Runtime::Runtime() : impl_(std::make_unique<Impl>()) {
  @autoreleasepool {
    impl_->device = MTLCreateSystemDefaultDevice();
    if (!impl_->device || ![impl_->device hasUnifiedMemory] ||
        ![impl_->device supportsFamily:MTLGPUFamilyApple7])
      throw std::runtime_error("xgboost-metal requires an Apple silicon Metal GPU; no CPU fallback exists.");
    impl_->max_tg_mem = static_cast<std::size_t>([impl_->device maxThreadgroupMemoryLength]);
    impl_->recommended_working_set = static_cast<std::uint64_t>([impl_->device recommendedMaxWorkingSetSize]);
    impl_->queue = [impl_->device newCommandQueue];
    if (!impl_->queue) throw std::runtime_error("Cannot create the Metal command queue.");
    dispatch_data_t source = dispatch_data_create(kMetalLibrary, kMetalLibrarySize, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError* error = nil;
    impl_->library = [impl_->device newLibraryWithData:source error:&error];
    dispatch_release(source);
    if (!impl_->library) throw std::runtime_error("Cannot load embedded Metal kernels: " + error_text(error));
  }
}
Runtime::~Runtime() = default;
void* Runtime::device() const { return (void*)impl_->device; }
void* Runtime::queue() const { return (void*)impl_->queue; }
std::uint64_t Runtime::recommended_working_set() const { return impl_->recommended_working_set; }
void const* Runtime::shared_mtl_buffer_contents(void* mtl_buffer) {
  if (!mtl_buffer) return nullptr;
  id<MTLBuffer> buf = (id<MTLBuffer>)mtl_buffer;
  if ([buf storageMode] != MTLStorageModeShared) return nullptr;
  return [buf contents];
}
void* Runtime::pipeline(std::string_view name) {
  return (void*)impl_->lookup_pipeline(name).state;
}
bool Runtime::fits_threadgroup_memory(std::string_view name) {
  return impl_->lookup_pipeline(name).static_tg_mem <= impl_->max_tg_mem;
}
std::string Runtime::info() const {
  @autoreleasepool {
    nlohmann::json info{{"USE_METAL", true}, {"USE_CUDA", false}, {"USE_OPENMP", false},
      {"USE_NCCL", false}, {"USE_DLOPEN_NCCL", false}, {"USE_RMM", false},
      {"DEBUG", false}, {"BUILTIN_PREFETCH_PRESENT", false},
      {"METAL_DEVICE", [[impl_->device name] UTF8String]},
      {"METAL_UNIFIED_MEMORY", static_cast<bool>([impl_->device hasUnifiedMemory])},
      {"METAL_MAX_BUFFER_LENGTH", [impl_->device maxBufferLength]},
      {"METAL_MAX_THREADGROUP_MEMORY", [impl_->device maxThreadgroupMemoryLength]},
      {"METAL_RECOMMENDED_WORKING_SET", [impl_->device recommendedMaxWorkingSetSize]},
      {"BACKEND", "metal"}, {"XGBOOST_REFERENCE", "7b151b52ba9429e66d43a96ad6a9c40c39ed1ed2"}};
    return info.dump();
  }
}
Buffer::Buffer(std::size_t bytes) : bytes_(bytes) {
  @autoreleasepool {
    id<MTLDevice> device = (id<MTLDevice>)Runtime::get().device();
    if (bytes > [device maxBufferLength]) throw std::runtime_error("Requested buffer exceeds Metal maxBufferLength.");
    // Even an unused array must fit its element type for Metal argument validation.
    id<MTLBuffer> buffer = [device newBufferWithLength:std::max<std::size_t>(bytes, 64)
                                           options:MTLResourceStorageModeShared];
    if (!buffer) throw std::bad_alloc();
    ptr_ = [buffer contents];
    object_ = std::shared_ptr<void>((void*)buffer, [](void* p) { [(id<MTLBuffer>)p release]; });
  }
}
Buffer::Buffer(void const* data, std::size_t bytes) : Buffer(bytes) {
  if (bytes) std::memcpy(this->data(), data, bytes);
}
Buffer Buffer::for_overwrite(std::size_t bytes) {
  if (bytes >= 65536) {
    @autoreleasepool {
      if (auto buffer = Runtime::get().impl_->allocate_storage(bytes)) {
        Buffer result;
        result.bytes_ = bytes;
        result.ptr_ = [buffer contents];
        result.object_ = std::shared_ptr<void>((void*)buffer, [](void* p) { [(id<MTLBuffer>)p release]; });
        return result;
      }
    }
  }
  return Buffer(bytes);
}
std::size_t Buffer::page_size() { return static_cast<std::size_t>(vm_page_size); }
Buffer Buffer::view_readonly(void const* data, std::size_t bytes, bool* zero_copied) {
  if (zero_copied) *zero_copied = false;
  if (!data || !bytes) return Buffer(bytes);
  auto const page = static_cast<std::size_t>(vm_page_size);
  auto const addr = reinterpret_cast<std::uintptr_t>(data);
  if (page && (addr % page) == 0 && (bytes % page) == 0) {
    @autoreleasepool {
      id<MTLDevice> device = (id<MTLDevice>)Runtime::get().device();
      if (bytes <= [device maxBufferLength]) {
        id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:const_cast<void*>(data)
                                                         length:bytes
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
        if (buffer) {
          if (zero_copied) *zero_copied = true;
          Buffer result;
          result.bytes_ = bytes;
          result.ptr_ = [buffer contents];
          result.object_ = std::shared_ptr<void>((void*)buffer, [](void* p) { [(id<MTLBuffer>)p release]; });
          return result;
        }
      }
    }
  }
  return Buffer(data, bytes);
}
Buffer Buffer::view_subrange_readonly(void const* data, std::size_t bytes,
                                      std::size_t& byte_offset, bool* zero_copied,
                                      bool prefer_zero_copy) {
  byte_offset = 0;
  if (zero_copied) *zero_copied = false;
  if (!data || !bytes) return Buffer(bytes);
  auto const page = static_cast<std::size_t>(vm_page_size);
  // Wrap sub-page spans when page-aligned, explicitly flagged (e.g. MetalArray / kDLMetal),
  // or large enough (>= 64 KiB) to amortize VM page pinning.
  auto const addr = reinterpret_cast<std::uintptr_t>(data);
  bool page_aligned_start = page && (addr % page) == 0;
  if (page && (prefer_zero_copy || page_aligned_start || bytes >= 4 * page)) {
    auto const aligned_base = addr & ~(static_cast<std::uintptr_t>(page) - 1);
    auto const end_addr = addr + bytes;
    if (end_addr >= addr) {
      auto const rem = end_addr % page;
      auto const aligned_end = rem ? (end_addr + (page - rem)) : end_addr;
      if (aligned_end >= end_addr) {
        auto const aligned_len = static_cast<std::size_t>(aligned_end - aligned_base);
        @autoreleasepool {
          id<MTLDevice> device = (id<MTLDevice>)Runtime::get().device();
          if (aligned_len <= [device maxBufferLength]) {
            id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:reinterpret_cast<void*>(aligned_base)
                                                             length:aligned_len
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
            if (buffer) {
              byte_offset = static_cast<std::size_t>(addr - aligned_base);
              if (zero_copied) *zero_copied = true;
              Buffer result;
              result.bytes_ = aligned_len;
              result.ptr_ = [buffer contents];
              result.object_ = std::shared_ptr<void>((void*)buffer, [](void* p) { [(id<MTLBuffer>)p release]; });
              return result;
            }
          }
        }
      }
    }
  }
  return Buffer(data, bytes);
}
Buffer Buffer::prefix(std::size_t bytes) const {
  if (bytes > bytes_) throw std::invalid_argument("Buffer prefix exceeds its allocation.");
  Buffer result = *this;
  result.bytes_ = bytes;
  return result;
}
Buffer Buffer::subrange(std::size_t byte_offset, std::size_t bytes) const {
  if (byte_offset > bytes_ || bytes > bytes_ - byte_offset)
    throw std::invalid_argument("Buffer subrange exceeds its allocation.");
  Buffer result = *this;
  result.offset_ = offset_ + byte_offset;
  result.bytes_ = bytes;
  return result;
}
bool Buffer::reserve(std::size_t bytes, std::size_t preserve_bytes) {
  if (offset_) throw std::logic_error("Cannot reserve a subrange buffer.");
  if (preserve_bytes > bytes_ || preserve_bytes > bytes)
    throw std::invalid_argument("Buffer reserve prefix exceeds its size.");
  if (object_ && bytes <= bytes_) return false;
  auto device = (id<MTLDevice>)Runtime::get().device();
  auto limit = static_cast<std::size_t>(device.maxBufferLength);
  if (bytes > limit) throw std::runtime_error("Requested buffer exceeds Metal maxBufferLength.");
  auto capacity = std::max(bytes, std::max<std::size_t>(64, bytes_ > limit / 2 ? limit : bytes_ * 2));
  // The tail remains uninitialized until the caller appends to it.
  Buffer grown = for_overwrite(capacity);
  if (preserve_bytes) std::memcpy(grown.data(), data(), preserve_bytes);
  *this = std::move(grown);
  return true;
}
namespace {
// Diagnostic only: isolates every dispatch in its own encoder so that
// stage-boundary timestamps attribute GPU time to individual kernels.
struct DispatchTotals {
  struct Entry { std::uint64_t count{0}; double seconds{0}; };
  std::mutex mutex;
  std::map<std::string, Entry> kernels;
  std::string path;
  id<MTLCounterSet> counters{nil};
  static DispatchTotals* get() {
    static DispatchTotals* totals = [] () -> DispatchTotals* {
      char const* path = std::getenv("METALGB_DISPATCH_PROFILE");
      if (!path || !*path) return nullptr;
      auto result = new DispatchTotals;
      result->path = path;
      auto device = (id<MTLDevice>)Runtime::get().device();
      for (id<MTLCounterSet> set in device.counterSets)
        if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) result->counters = [set retain];
      if (!result->counters) throw std::runtime_error("No Metal timestamp counters.");
      std::atexit([] {
        auto t = DispatchTotals::get();
        nlohmann::json out = nlohmann::json::object();
        for (auto const& [name, e] : t->kernels) out[name] = {{"count", e.count}, {"seconds", e.seconds}};
        if (auto f = std::fopen(t->path.c_str(), "w")) { auto text = out.dump(1); std::fwrite(text.data(), 1, text.size(), f); std::fclose(f); }
      });
      return result;
    }();
    return totals;
  }
};
}
struct Command::Profile {
  // Metal caps live counter sample buffers per process (32 on M4) and a
  // buffer at 32 KB (4096 timestamps). Dispatches beyond that are counted
  // under "<kernel> (untimed)" instead of failing the command.
  static constexpr NSUInteger kSamples = 4096;
  std::vector<id<MTLCounterSampleBuffer>> buffers;
  std::vector<std::string> names, untimed;
  MTLTimestamp cpu0{0}, gpu0{0};
  ~Profile() { for (auto b : buffers) [b release]; }
  std::pair<id<MTLCounterSampleBuffer>, NSUInteger> next(std::string_view kernel) {
    auto index = names.size() * 2 % kSamples;
    if (index == 0) {
      auto descriptor = [[[MTLCounterSampleBufferDescriptor alloc] init] autorelease];
      descriptor.counterSet = DispatchTotals::get()->counters;
      descriptor.storageMode = MTLStorageModeShared;
      descriptor.sampleCount = kSamples;
      NSError* error = nil;
      auto buffer = [(id<MTLDevice>)Runtime::get().device() newCounterSampleBufferWithDescriptor:descriptor error:&error];
      if (!buffer) { untimed.emplace_back(kernel); return {nil, 0}; }
      buffers.push_back(buffer);
    }
    names.emplace_back(kernel);
    return {buffers.back(), index};
  }
  void finish() {
    MTLTimestamp cpu1 = 0, gpu1 = 0;
    [(id<MTLDevice>)Runtime::get().device() sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
    double scale = (gpu1 > gpu0 && cpu1 > cpu0) ? 1e-9 * double(cpu1 - cpu0) / double(gpu1 - gpu0) : 1e-9;
    auto totals = DispatchTotals::get();
    std::lock_guard lock(totals->mutex);
    for (std::size_t b = 0; b < buffers.size(); ++b) {
      auto first = b * (kSamples / 2);
      auto count = std::min<std::size_t>(kSamples / 2, names.size() - first);
      NSData* data = [buffers[b] resolveCounterRange:NSMakeRange(0, count * 2)];
      auto stamps = data ? static_cast<MTLCounterResultTimestamp const*>(data.bytes) : nullptr;
      for (std::size_t i = 0; i < count; ++i) {
        auto& entry = totals->kernels[names[first + i]];
        ++entry.count;
        if (!stamps) continue;
        auto begin = stamps[2 * i].timestamp, end = stamps[2 * i + 1].timestamp;
        if (begin && begin != MTLCounterErrorValue && end != MTLCounterErrorValue && end >= begin)
          entry.seconds += double(end - begin) * scale;
      }
    }
    for (auto const& name : untimed) ++totals->kernels[name + " (untimed)"].count;
  }
};
namespace {
id<MTLCommandBuffer> new_command_buffer(std::string const& label) {
  id<MTLCommandBuffer> command = [(id<MTLCommandQueue>)Runtime::get().queue() commandBuffer];
  if (!command) throw std::runtime_error("Cannot allocate Metal command buffer.");
  [command retain];
  command.label = [NSString stringWithUTF8String:label.c_str()];
  return command;
}
}
Command::Command(std::string_view label, bool coalesce, bool compute_fill, bool record_only)
    : label_(label), record_only_(record_only),
      coalesce_(coalesce), compute_fill_(record_only ? true : compute_fill) {
  if (record_only_) {
    recorded_.reserve(64);
    return;
  }
  @autoreleasepool {
    if (DispatchTotals::get()) { profile_ = std::make_unique<Profile>(); coalesce_ = false; }
    object_ = (void*)new_command_buffer(label_);
  }
}
Command::~Command() {
  end_compute();
  for (auto command : flushed_) [(id<MTLCommandBuffer>)command release];
  if (object_) [(id<MTLCommandBuffer>)object_ release];
}
void* Command::begin_compute(std::string_view kernel) {
  if (!encoder_) {
    // Serial encoders make each dispatch's writes visible to the next one,
    // including GPU-produced indirect arguments. No concurrent dispatches are
    // used here: the histogram and partition kernels depend on their inputs.
    @autoreleasepool {
      id<MTLComputeCommandEncoder> encoder;
      if (profile_) {
        auto [sample, index] = profile_->next(kernel);
        auto descriptor = [MTLComputePassDescriptor computePassDescriptor];
        descriptor.dispatchType = MTLDispatchTypeSerial;
        if (sample) {
          descriptor.sampleBufferAttachments[0].sampleBuffer = sample;
          descriptor.sampleBufferAttachments[0].startOfEncoderSampleIndex = index;
          descriptor.sampleBufferAttachments[0].endOfEncoderSampleIndex = index + 1;
        }
        encoder = [(id<MTLCommandBuffer>)object_ computeCommandEncoderWithDescriptor:descriptor];
      } else {
        encoder = [(id<MTLCommandBuffer>)object_ computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
      }
      if (!encoder) throw std::runtime_error("Cannot allocate Metal compute encoder.");
      [encoder retain];
      encoder_ = (void*)encoder;
      ++encoder_count_;
    }
  }
  return encoder_;
}
void Command::end_compute() {
  if (encoder_) {
    [(id<MTLComputeCommandEncoder>)encoder_ endEncoding];
    [(id<MTLComputeCommandEncoder>)encoder_ release];
    encoder_ = nullptr;
  }
  concurrent_ = false;
}
void Command::begin_concurrent(std::string_view profile_label) {
  if (submitted_) throw std::logic_error("Cannot encode a committed Metal command buffer.");
  if (record_only_ || concurrent_) return;
  end_compute();
  @autoreleasepool {
    id<MTLComputeCommandEncoder> encoder;
    if (profile_) {
      auto [sample, index] = profile_->next(profile_label);
      auto descriptor = [MTLComputePassDescriptor computePassDescriptor];
      descriptor.dispatchType = MTLDispatchTypeConcurrent;
      if (sample) {
        descriptor.sampleBufferAttachments[0].sampleBuffer = sample;
        descriptor.sampleBufferAttachments[0].startOfEncoderSampleIndex = index;
        descriptor.sampleBufferAttachments[0].endOfEncoderSampleIndex = index + 1;
      }
      encoder = [(id<MTLCommandBuffer>)object_ computeCommandEncoderWithDescriptor:descriptor];
    } else {
      encoder = [(id<MTLCommandBuffer>)object_ computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    }
    if (!encoder) throw std::runtime_error("Cannot allocate Metal concurrent compute encoder.");
    [encoder retain];
    encoder_ = (void*)encoder;
    concurrent_ = true;
    ++encoder_count_;
  }
}
void Command::end_concurrent() {
  if (!concurrent_) return;
  end_compute();
}
void Command::dispatch(std::string_view kernel, std::initializer_list<Buffer> buffers,
                       void const* params, std::size_t size, Extent groups, Extent threads,
                       std::size_t threadgroup_bytes) {
  if (submitted_) throw std::logic_error("Cannot encode a committed Metal command buffer.");
  if (!groups.x || !groups.y || !groups.z) return;
  if (record_only_) {
    if (kernel.size() > sizeof(RecordedOp::kernel) || buffers.size() > 32 || size > sizeof(RecordedOp::params))
      throw std::runtime_error("Recorded Metal dispatch exceeds inline limits.");
    auto& op = recorded_.emplace_back();
    op.indirect = false;
    std::memcpy(op.kernel, kernel.data(), kernel.size());
    op.kernel_len = static_cast<std::uint8_t>(kernel.size());
    std::uint8_t bi = 0;
    for (auto const& b : buffers) op.buffers[bi++] = b;
    op.num_buffers = bi;
    if (size) std::memcpy(op.params, params, size);
    op.param_size = static_cast<std::uint16_t>(size);
    op.groups = groups;
    op.threads = threads;
    op.threadgroup_bytes = threadgroup_bytes;
    ++encoder_count_;
    return;
  }
  auto& rt = Runtime::get();
  auto info = rt.impl_->lookup_pipeline(kernel);
  if (threads.x * threads.y * threads.z > info.max_threads)
    throw std::runtime_error("Threadgroup exceeds the Metal pipeline limit.");
  if (info.static_tg_mem > rt.impl_->max_tg_mem ||
      threadgroup_bytes > rt.impl_->max_tg_mem - info.static_tg_mem)
    throw std::runtime_error("Threadgroup memory exceeds the Metal device limit.");
  auto encoder = (id<MTLComputeCommandEncoder>)begin_compute(kernel);
  [encoder setComputePipelineState:info.state];
  auto index = bind_buffers(encoder, buffers);
  if (size) [encoder setBytes:params length:size atIndex:index];
  if (threadgroup_bytes) [encoder setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
  [encoder dispatchThreadgroups:MTLSizeMake(groups.x, groups.y, groups.z)
         threadsPerThreadgroup:MTLSizeMake(threads.x, threads.y, threads.z)];
  if (!coalesce_ && !concurrent_) end_compute();
}
void Command::dispatch_indirect(std::string_view kernel, std::initializer_list<Buffer> buffers,
                                void const* params, std::size_t size, Buffer const& arguments, Extent threads) {
  if (submitted_) throw std::logic_error("Cannot encode a committed Metal command buffer.");
  if (arguments.size() < sizeof(MTLDispatchThreadgroupsIndirectArguments))
    throw std::invalid_argument("Indirect dispatch requires three uint32 arguments.");
  if (record_only_) {
    if (kernel.size() > sizeof(RecordedOp::kernel) || buffers.size() > 32 || size > sizeof(RecordedOp::params))
      throw std::runtime_error("Recorded Metal dispatch exceeds inline limits.");
    auto& op = recorded_.emplace_back();
    op.indirect = true;
    std::memcpy(op.kernel, kernel.data(), kernel.size());
    op.kernel_len = static_cast<std::uint8_t>(kernel.size());
    std::uint8_t bi = 0;
    for (auto const& b : buffers) op.buffers[bi++] = b;
    op.num_buffers = bi;
    if (size) std::memcpy(op.params, params, size);
    op.param_size = static_cast<std::uint16_t>(size);
    op.indirect_args = arguments;
    op.threads = threads;
    ++encoder_count_;
    return;
  }
  auto& rt = Runtime::get();
  auto info = rt.impl_->lookup_pipeline(kernel);
  if (threads.x * threads.y * threads.z > info.max_threads)
    throw std::runtime_error("Threadgroup exceeds the Metal pipeline limit.");
  if (info.static_tg_mem > rt.impl_->max_tg_mem)
    throw std::runtime_error("Threadgroup memory exceeds the Metal device limit.");
  auto encoder = (id<MTLComputeCommandEncoder>)begin_compute(kernel);
  [encoder setComputePipelineState:info.state];
  auto index = bind_buffers(encoder, buffers);
  if (size) [encoder setBytes:params length:size atIndex:index];
  [encoder dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)arguments.native() indirectBufferOffset:arguments.offset()
                            threadsPerThreadgroup:MTLSizeMake(threads.x, threads.y, threads.z)];
  if (!coalesce_ && !concurrent_) end_compute();
}
void Command::zero(Buffer const& buffer) {
  if (submitted_) throw std::logic_error("Cannot encode a committed Metal command buffer.");
  if (!buffer.size()) return;
  if (compute_fill_) {
    auto bytes = buffer.size();
    dispatch("fill_zero", {buffer}, bytes, {std::min<std::size_t>(div_up(bytes, 16 * 256), 65535), 1, 1});
    return;
  }
  @autoreleasepool {
    end_compute();
    id<MTLBlitCommandEncoder> encoder;
    if (profile_) {
      auto [sample, index] = profile_->next("fill_buffer");
      auto descriptor = [MTLBlitPassDescriptor blitPassDescriptor];
      if (sample) {
        descriptor.sampleBufferAttachments[0].sampleBuffer = sample;
        descriptor.sampleBufferAttachments[0].startOfEncoderSampleIndex = index;
        descriptor.sampleBufferAttachments[0].endOfEncoderSampleIndex = index + 1;
      }
      encoder = [(id<MTLCommandBuffer>)object_ blitCommandEncoderWithDescriptor:descriptor];
    } else {
      encoder = [(id<MTLCommandBuffer>)object_ blitCommandEncoder];
    }
    if (!encoder) throw std::runtime_error("Cannot allocate Metal blit encoder.");
    ++encoder_count_;
    [encoder fillBuffer:(id<MTLBuffer>)buffer.native() range:NSMakeRange(buffer.offset(), buffer.size()) value:0];
    [encoder endEncoding];
  }
}
void Command::set_coalescing(bool enabled) {
  if (submitted_) throw std::logic_error("Cannot change a committed Metal command buffer.");
  if (profile_ || record_only_ || concurrent_) return;
  if (coalesce_ != enabled) { end_compute(); coalesce_ = enabled; }
}
void Command::replay_concurrent(std::span<Command const* const> lanes) {
  if (submitted_) throw std::logic_error("Cannot encode a committed Metal command buffer.");
  std::size_t max_steps = 0;
  for (auto const* lane : lanes) max_steps = std::max(max_steps, lane->recorded_.size());
  if (!max_steps) return;
  end_compute();
  @autoreleasepool {
    auto& rt = Runtime::get();
    if (profile_) {
      // Under dispatch profiling, emit one concurrent pass per step with one
      // encoder timestamp covering all lanes of that step.
      for (std::size_t s = 0; s < max_steps; ++s) {
        std::string_view step_name;
        for (auto const* lane : lanes)
          if (s < lane->recorded_.size()) {
            auto const& op = lane->recorded_[s];
            step_name = std::string_view(op.kernel, op.kernel_len);
            break;
          }
        auto [sample, sample_idx] = profile_->next(std::string(step_name) + " [concurrent]");
        auto descriptor = [MTLComputePassDescriptor computePassDescriptor];
        descriptor.dispatchType = MTLDispatchTypeConcurrent;
        if (sample) {
          descriptor.sampleBufferAttachments[0].sampleBuffer = sample;
          descriptor.sampleBufferAttachments[0].startOfEncoderSampleIndex = sample_idx;
          descriptor.sampleBufferAttachments[0].endOfEncoderSampleIndex = sample_idx + 1;
        }
        id<MTLComputeCommandEncoder> encoder =
            [(id<MTLCommandBuffer>)object_ computeCommandEncoderWithDescriptor:descriptor];
        if (!encoder) throw std::runtime_error("Cannot allocate Metal concurrent compute encoder.");
        ++encoder_count_;
        id<MTLComputePipelineState> cur_pipe = nil;
        for (auto const* lane : lanes) {
          if (s >= lane->recorded_.size()) continue;
          auto const& op = lane->recorded_[s];
          auto info = rt.impl_->lookup_pipeline(std::string_view(op.kernel, op.kernel_len));
          if (info.state != cur_pipe) { [encoder setComputePipelineState:info.state]; cur_pipe = info.state; }
          auto index = bind_buffers(encoder, std::span<Buffer const>(op.buffers, op.num_buffers));
          if (op.param_size) [encoder setBytes:op.params length:op.param_size atIndex:index];
          if (op.indirect) {
            [encoder dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)op.indirect_args.native()
                                       indirectBufferOffset:op.indirect_args.offset()
                                      threadsPerThreadgroup:MTLSizeMake(op.threads.x, op.threads.y, op.threads.z)];
          } else {
            if (op.threadgroup_bytes) [encoder setThreadgroupMemoryLength:op.threadgroup_bytes atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake(op.groups.x, op.groups.y, op.groups.z)
                    threadsPerThreadgroup:MTLSizeMake(op.threads.x, op.threads.y, op.threads.z)];
          }
        }
        [encoder endEncoding];
      }
      return;
    }
    id<MTLComputeCommandEncoder> encoder =
        [(id<MTLCommandBuffer>)object_ computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!encoder) throw std::runtime_error("Cannot allocate Metal concurrent compute encoder.");
    ++encoder_count_;
    id<MTLComputePipelineState> cur_pipe = nil;
    for (std::size_t s = 0; s < max_steps; ++s) {
      if (s > 0) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      for (auto const* lane : lanes) {
        if (s >= lane->recorded_.size()) continue;
        auto const& op = lane->recorded_[s];
        auto info = rt.impl_->lookup_pipeline(std::string_view(op.kernel, op.kernel_len));
        if (op.threads.x * op.threads.y * op.threads.z > info.max_threads)
          throw std::runtime_error("Threadgroup exceeds the Metal pipeline limit.");
        if (info.static_tg_mem > rt.impl_->max_tg_mem ||
            op.threadgroup_bytes > rt.impl_->max_tg_mem - info.static_tg_mem)
          throw std::runtime_error("Threadgroup memory exceeds the Metal device limit.");
        if (info.state != cur_pipe) { [encoder setComputePipelineState:info.state]; cur_pipe = info.state; }
        auto index = bind_buffers(encoder, std::span<Buffer const>(op.buffers, op.num_buffers));
        if (op.param_size) [encoder setBytes:op.params length:op.param_size atIndex:index];
        if (op.indirect) {
          [encoder dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)op.indirect_args.native()
                                     indirectBufferOffset:op.indirect_args.offset()
                                    threadsPerThreadgroup:MTLSizeMake(op.threads.x, op.threads.y, op.threads.z)];
        } else {
          if (op.threadgroup_bytes) [encoder setThreadgroupMemoryLength:op.threadgroup_bytes atIndex:0];
          [encoder dispatchThreadgroups:MTLSizeMake(op.groups.x, op.groups.y, op.groups.z)
                  threadsPerThreadgroup:MTLSizeMake(op.threads.x, op.threads.y, op.threads.z)];
        }
      }
    }
    [encoder endEncoding];
  }
}
void Command::submit_current() {
  if (record_only_) throw std::logic_error("Cannot submit a record-only Metal command.");
  end_compute();
  if (profile_ && !started_)
    [(id<MTLDevice>)Runtime::get().device() sampleTimestamps:&profile_->cpu0 gpuTimestamp:&profile_->gpu0];
  started_ = true;
  [(id<MTLCommandBuffer>)object_ commit];
}
void Command::flush() {
  if (submitted_) throw std::logic_error("Cannot flush a committed Metal command buffer.");
  @autoreleasepool {
    // Allocate first: a failed allocation leaves this command unchanged.
    auto next = new_command_buffer(label_);
    submit_current();
    flushed_.push_back(object_);
    object_ = (void*)next;
  }
}
void Command::commit() {
  if (submitted_) return;
  @autoreleasepool { submit_current(); submitted_ = true; }
}
bool Command::completed() const {
  if (!submitted_) return false;
  // One queue completes command buffers in submission order.
  return [(id<MTLCommandBuffer>)object_ status] >= MTLCommandBufferStatusCompleted;
}
double Command::wait() {
  @autoreleasepool {
    auto command = (id<MTLCommandBuffer>)object_;
    commit();
    [command waitUntilCompleted];
    if (profile_) { profile_->finish(); profile_.reset(); }
    double elapsed = 0;
    for (std::size_t i = 0; i <= flushed_.size(); ++i) {
      auto buffer = i < flushed_.size() ? (id<MTLCommandBuffer>)flushed_[i] : command;
      // Earlier buffers completed before the last one on this queue.
      if (buffer.status != MTLCommandBufferStatusCompleted && buffer.status != MTLCommandBufferStatusError)
        [buffer waitUntilCompleted];
      if (buffer.status == MTLCommandBufferStatusError)
        throw std::runtime_error("Metal execution failed: " + error_text(buffer.error));
      elapsed += buffer.GPUEndTime - buffer.GPUStartTime;
    }
    return elapsed;
  }
}
}  // namespace metalgb
