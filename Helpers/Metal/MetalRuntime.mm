/**
 * @file MetalRuntime.mm
 * @author GreenBean
 * @brief Metal backend runtime: device, shared-storage allocator, shader library, dispatch.
 * @version 0.1.0
 * @date 2026-12-07
 */
#if defined(USE_METAL)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "Helpers/Errors.h"
#include "Helpers/Metal/MetalRuntime.h"

namespace BeanTensor::Metal::detail {
    extern const char* const kShaderSource;
}

namespace BeanTensor::Metal {
    /**
     * @brief One bound kernel argument: a buffer slice, or inline bytes when buffer is nil.
     */
    struct ComputeCallArg {
        id<MTLBuffer> buffer = nil;
        size_t offset = 0;
        uintptr_t base = 0; // registry key of the allocation, for use tracking
        std::vector<uint8_t> bytes;
    };

    namespace {
        struct Allocation {
            id<MTLBuffer> buffer;
            size_t size;
            uint64_t last_seq = 0; // command buffer that last bound this allocation (0 = none)
        };

        struct Runtime {
            id<MTLDevice> device = nil;
            id<MTLCommandQueue> queue = nil;

            std::mutex alloc_mutex;
            std::map<uintptr_t, Allocation> allocations; // keyed by contents base address

            std::once_flag library_once;
            id<MTLLibrary> library = nil;
            std::string library_error;

            std::mutex pipeline_mutex;
            std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

            // Batched submission: dispatches append to one open command
            // buffer / serial compute encoder, committed every kFlushEvery
            // dispatches or at synchronize(). Guarded by encode_mutex.
            std::mutex encode_mutex;
            id<MTLCommandBuffer> open_cb = nil;
            id<MTLComputeCommandEncoder> open_enc = nil;
            size_t open_count = 0;
            uint64_t open_seq = 0;  // sequence number of open_cb
            uint64_t next_seq = 1;
            id<MTLCommandBuffer> last_committed = nil;
            // Orders command buffers on the GPU like a single stream: buffer
            // seq waits for the event to reach seq - 1 and signals seq when
            // done. Hazard tracking alone does not keep consecutive command
            // buffers from overlapping. A shared event, so a failed buffer's
            // signal can be raised from the CPU (see encode()).
            id<MTLSharedEvent> stream_event = nil;

            // Committed command buffers not yet completed, by sequence number.
            std::mutex inflight_mutex;
            std::map<uint64_t, id<MTLCommandBuffer>> inflight;
            // Failed command buffers whose stream_event value is still to be
            // raised from the CPU (guarded by inflight_mutex; see encode()).
            std::set<uint64_t> failed_unsignaled;

            // First asynchronous command-buffer failure, reported (and
            // cleared) by the next synchronize().
            std::mutex error_mutex;
            std::string async_error;

            Runtime() {
                @autoreleasepool {
                    device = MTLCreateSystemDefaultDevice();
                    // The reduction kernels assume Apple GPUs' 32-wide
                    // SIMD groups; Intel/AMD Mac GPUs read as no device.
                    if (device != nil && ![device supportsFamily:MTLGPUFamilyApple7]) {
                        device = nil;
                    }
                    if (device != nil) {
                        queue = [device newCommandQueue];
                        stream_event = [device newSharedEvent];
                    }
                }
            }
        };

        Runtime& runtime() {
            // Leaked on purpose: tensors with static storage duration may free
            // GPU memory during exit, after a function-local static would die.
            static auto* const rt = new Runtime();
            return *rt;
        }

        Runtime& require_runtime(const char* what) {
            auto& rt = runtime();
            if (rt.device == nil || rt.queue == nil) {
                throw ErrorHandling::GPUNotInitialized(std::string("no Metal device available (") + what + ")");
            }
            return rt;
        }

        std::string to_string(NSError* error) {
            if (error == nil) {
                return "unknown error";
            }
            const char* const s = [[error localizedDescription] UTF8String];
            return s != nullptr ? std::string(s) : std::string("unknown error");
        }

        /**
         * @brief Map a pointer (base or interior) to its allocation; caller holds alloc_mutex.
         * @return Iterator to the allocation, or end() when ptr is not GPU memory.
         */
        std::map<uintptr_t, Allocation>::const_iterator find_locked(const Runtime& rt, const void* ptr) {
            const auto addr = reinterpret_cast<uintptr_t>(ptr);
            auto it = rt.allocations.upper_bound(addr);
            if (it == rt.allocations.begin()) {
                return rt.allocations.end();
            }
            --it;
            // One-past-the-end is accepted: an empty view at the end of a buffer.
            if (addr - it->first > it->second.size) {
                return rt.allocations.end();
            }
            return it;
        }

        id<MTLLibrary> library(Runtime& rt) {
            std::call_once(rt.library_once, [&rt] {
                @autoreleasepool {
                    NSString* const src = [NSString stringWithUTF8String:detail::kShaderSource];
                    MTLCompileOptions* const opts = [MTLCompileOptions new];
                    // Kernels must round like the CPU reference: no fast-math
                    // reassociation or reciprocal approximations.
                    opts.mathMode = MTLMathModeSafe;
                    opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
                    NSError* error = nil;
                    rt.library = [rt.device newLibraryWithSource:src options:opts error:&error];
                    if (rt.library == nil) {
                        rt.library_error = to_string(error);
                    }
                }
            });
            if (rt.library == nil) {
                throw ErrorHandling::GPULibraryError("Metal shader library failed to compile: " + rt.library_error);
            }
            return rt.library;
        }

        id<MTLComputePipelineState> pipeline(Runtime& rt, const std::string& name) {
            {
                const std::lock_guard lock(rt.pipeline_mutex);
                if (const auto it = rt.pipelines.find(name); it != rt.pipelines.end()) {
                    return it->second;
                }
            }
            id<MTLLibrary> const lib = library(rt);
            // Exceptions are thrown outside @autoreleasepool so the pool drains.
            id<MTLComputePipelineState> state = nil;
            std::string failure;
            @autoreleasepool {
                NSString* const fn_name = [NSString stringWithUTF8String:name.c_str()];
                id<MTLFunction> const fn = [lib newFunctionWithName:fn_name];
                if (fn == nil) {
                    failure = "Metal kernel not found: " + name;
                } else {
                    NSError* error = nil;
                    state = [rt.device newComputePipelineStateWithFunction:fn error:&error];
                    if (state == nil) {
                        failure = "Metal pipeline creation failed for " + name + ": " + to_string(error);
                    }
                }
            }
            if (state == nil) {
                throw ErrorHandling::GPULibraryError(failure);
            }
            const std::lock_guard lock(rt.pipeline_mutex);
            return rt.pipelines.try_emplace(name, state).first->second;
        }
    }

    bool device_available() noexcept {
        const auto& rt = runtime();
        return rt.device != nil && rt.queue != nil;
    }

    std::string device_name() {
        const auto& rt = runtime();
        if (rt.device == nil) {
            return "";
        }
        return std::string([[rt.device name] UTF8String]);
    }

    void* allocate(const size_t bytes) {
        auto& rt = require_runtime("allocate");
        if (bytes == 0) {
            return nullptr;
        }
        id<MTLBuffer> buffer = nil;
        void* ptr = nullptr;
        // -contents returns an inner pointer, so ARC retains and autoreleases
        // the buffer around the call. The pool must drain here: pool workers
        // and plain C++ threads have no autorelease pool of their own, and an
        // undrained autorelease would keep every buffer alive forever.
        @autoreleasepool {
            buffer = [rt.device newBufferWithLength:bytes options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked];
            if (buffer != nil) {
                ptr = [buffer contents];
            }
        }
        if (buffer == nil) {
            throw ErrorHandling::GPUOutOfMemory("MTLDevice newBufferWithLength failed for " + std::to_string(bytes) + " bytes");
        }
        const std::lock_guard lock(rt.alloc_mutex);
        rt.allocations.emplace(reinterpret_cast<uintptr_t>(ptr), Allocation{buffer, bytes});
        return ptr;
    }

    void release(void* const ptr) {
        if (ptr == nullptr) {
            return;
        }
        auto& rt = runtime();
        id<MTLBuffer> doomed = nil;
        {
            const std::lock_guard lock(rt.alloc_mutex);
            const auto it = rt.allocations.find(reinterpret_cast<uintptr_t>(ptr));
            if (it == rt.allocations.end()) {
                throw ErrorHandling::GPUInvalidValue("Metal release of a pointer that is not a live allocation base");
            }
            doomed = it->second.buffer;
            rt.allocations.erase(it);
        }
        // Dropping the last strong reference frees the buffer; Metal keeps it
        // alive on its own while a committed command buffer still uses it.
        doomed = nil;
    }

    void release_quiet(void* const ptr) noexcept {
        try {
            release(ptr);
        } catch (...) {
            // Teardown: nothing actionable.
        }
    }

    bool owns(const void* const ptr) noexcept {
        auto& rt = runtime();
        const std::lock_guard lock(rt.alloc_mutex);
        return find_locked(rt, ptr) != rt.allocations.end();
    }

    void copy(void* const dst, const void* const src, const size_t bytes) {
        if (bytes == 0) {
            return;
        }
        if (dst == nullptr || src == nullptr) {
            throw ErrorHandling::GPUInvalidValue("Metal copy with a null pointer");
        }
        const auto d = reinterpret_cast<uintptr_t>(dst);
        const auto s = reinterpret_cast<uintptr_t>(src);
        const auto disjoint = d + bytes <= s || s + bytes <= d;
        if (disjoint && owns(dst) && owns(src)) {
            // Device to device: enqueue a copy kernel in stream order, so the
            // caller does not wait for the queue to drain. Host reads of dst
            // wait on it like on any other kernel output.
            const auto wide = (d | s | bytes) % 4 == 0;
            const auto count = wide ? bytes / 4 : bytes;
            if (count > std::numeric_limits<uint32_t>::max()) {
                throw ErrorHandling::DimensionTooLarge("Metal copy of " + std::to_string(bytes) + " bytes exceeds the 32-bit grid");
            }
            ComputeCall(wide ? "bt_copy_w4" : "bt_copy_w1").buffer(dst).buffer(src).run(count);
            return;
        }
        // Kernels run asynchronously: wait for any in-flight use of either buffer.
        synchronize(src);
        synchronize(dst);
        std::memmove(dst, src, bytes);
    }

    namespace {
        constexpr size_t kFlushEvery = 64;

        /**
         * @brief Close and commit the open command buffer; caller holds encode_mutex.
         */
        void flush_locked(Runtime& rt) {
            if (rt.open_cb == nil) {
                return;
            }
            @autoreleasepool { // callers may run on threads without a pool
                [rt.open_enc endEncoding];
                [rt.open_cb encodeSignalEvent:rt.stream_event value:rt.open_seq];
                {
                    const std::lock_guard lock(rt.inflight_mutex);
                    rt.inflight.emplace(rt.open_seq, rt.open_cb);
                }
                [rt.open_cb commit];
            }
            rt.last_committed = rt.open_cb;
            rt.open_enc = nil;
            rt.open_cb = nil;
            rt.open_count = 0;
        }
    }

    namespace {
        void rethrow_async_error(Runtime& rt) {
            std::string failure;
            {
                const std::lock_guard lock(rt.error_mutex);
                failure.swap(rt.async_error);
            }
            if (!failure.empty()) {
                throw ErrorHandling::GPULaunchFailure(failure);
            }
        }
    }

    void synchronize(const void* const ptr) {
        auto& rt = runtime();
        if (rt.queue == nil || ptr == nullptr) {
            return;
        }
        uint64_t seq = 0;
        {
            const std::lock_guard lock(rt.alloc_mutex);
            const auto it = find_locked(rt, ptr);
            if (it == rt.allocations.end()) {
                return; // host memory: nothing on the GPU can be using it
            }
            seq = it->second.last_seq;
        }
        if (seq == 0) {
            return;
        }
        {
            const std::lock_guard lock(rt.encode_mutex);
            if (rt.open_cb != nil && rt.open_seq == seq) {
                flush_locked(rt);
            }
        }
        // Command buffers on one queue start in order but may overlap and
        // complete out of order when no hazard links them (two readers of the
        // same buffer, for one). Wait for every command buffer up to and
        // including the last one that used ptr, not only that one.
        std::vector<id<MTLCommandBuffer>> wait_on;
        {
            const std::lock_guard lock(rt.inflight_mutex);
            for (auto it = rt.inflight.begin(); it != rt.inflight.end() && it->first <= seq; ++it) {
                wait_on.push_back(it->second);
            }
        }
        @autoreleasepool {
            for (id<MTLCommandBuffer> cb : wait_on) {
                [cb waitUntilCompleted];
            }
        }
        rethrow_async_error(rt);
    }

    bool busy(const void* const ptr) {
        auto& rt = runtime();
        if (rt.queue == nil || ptr == nullptr) {
            return false;
        }
        uint64_t seq = 0;
        {
            const std::lock_guard lock(rt.alloc_mutex);
            const auto it = find_locked(rt, ptr);
            if (it == rt.allocations.end()) {
                return false;
            }
            seq = it->second.last_seq;
        }
        if (seq == 0) {
            return false;
        }
        {
            const std::lock_guard lock(rt.encode_mutex);
            if (rt.open_cb != nil && rt.open_seq == seq) {
                return true;
            }
        }
        // Any earlier command buffer still running may use it too (see synchronize(ptr)).
        const std::lock_guard lock(rt.inflight_mutex);
        return !rt.inflight.empty() && rt.inflight.begin()->first <= seq;
    }

    void synchronize() {
        auto& rt = runtime();
        if (rt.queue == nil) {
            return;
        }
        id<MTLCommandBuffer> wait_on = nil;
        {
            const std::lock_guard lock(rt.encode_mutex);
            flush_locked(rt);
            wait_on = rt.last_committed;
        }
        // The queue executes command buffers in commit order, so the last one
        // completing means every earlier one has.
        if (wait_on != nil) {
            @autoreleasepool {
                [wait_on waitUntilCompleted];
            }
        }
        rethrow_async_error(rt);
    }

    MemoryInfo memory_info() {
        auto& rt = require_runtime("memory_info");
        MemoryInfo info;
        info.total_bytes = static_cast<size_t>([rt.device recommendedMaxWorkingSetSize]);
        const auto used = static_cast<size_t>([rt.device currentAllocatedSize]);
        info.free_bytes = used < info.total_bytes ? info.total_bytes - used : 0;
        return info;
    }

    struct ComputeCall::Impl {
        using Arg = ComputeCallArg;
        Runtime* rt = nullptr;
        std::string name;
        id<MTLComputePipelineState> state = nil;
        std::vector<Arg> args;
    };

    ComputeCall::ComputeCall(const std::string_view name) : impl_(new Impl()) {
        try {
            auto& rt = require_runtime("kernel launch");
            impl_->rt = &rt;
            impl_->name = std::string(name);
            impl_->state = pipeline(rt, impl_->name);
        } catch (...) {
            delete impl_;
            throw;
        }
    }

    ComputeCall::~ComputeCall() {
        delete impl_;
    }

    ComputeCall& ComputeCall::buffer(const void* const ptr) {
        auto& rt = *impl_->rt;
        Impl::Arg arg;
        {
            const std::lock_guard lock(rt.alloc_mutex);
            const auto it = find_locked(rt, ptr);
            if (ptr == nullptr || it == rt.allocations.end()) {
                throw ErrorHandling::GPUInvalidValue("Metal kernel " + impl_->name + ": argument " +
                                                     std::to_string(impl_->args.size()) + " is not GPU memory");
            }
            arg.buffer = it->second.buffer;
            arg.offset = reinterpret_cast<uintptr_t>(ptr) - it->first;
            arg.base = it->first;
        }
        impl_->args.push_back(std::move(arg));
        return *this;
    }

    ComputeCall& ComputeCall::bytes(const void* const data, const size_t size) {
        if (size > 4096) {
            throw ErrorHandling::GPUInvalidValue("Metal kernel " + impl_->name + ": inline constant exceeds 4 KiB");
        }
        Impl::Arg arg;
        const auto* const p = static_cast<const uint8_t*>(data);
        arg.bytes.assign(p, p + size);
        impl_->args.push_back(std::move(arg));
        return *this;
    }

    namespace {
        /**
         * BT_METAL_PROFILE=1: every dispatch runs in its own command buffer
         * and is waited for; GPU time is summed per kernel and printed to
         * stderr at exit. A diagnostic mode: it serializes the GPU.
         * @brief Per-kernel GPU time accounting.
         */
        struct KernelProfile {
            std::mutex mutex;
            std::map<std::string, std::pair<double, size_t>> totals; // seconds, dispatches
            KernelProfile() = default;
            KernelProfile(const KernelProfile&) = delete;
            KernelProfile& operator=(const KernelProfile&) = delete;
            ~KernelProfile() {
                if (totals.empty()) {
                    return;
                }
                std::vector<std::pair<std::string, std::pair<double, size_t>>> rows(totals.begin(), totals.end());
                std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
                auto total = 0.0;
                for (const auto& row : rows) {
                    total += row.second.first;
                }
                std::fprintf(stderr, "\nBT_METAL_PROFILE: %.3f s GPU time\n", total);
                for (const auto& [name, t] : rows) {
                    std::fprintf(stderr, "  %10.3f ms  %8zu x  %s\n", t.first * 1e3, t.second, name.c_str());
                }
            }
        };

        [[nodiscard]] bool profiling() {
            static const bool on = [] {
                const char* const v = std::getenv("BT_METAL_PROFILE");
                return v != nullptr && v[0] != '\0' && v[0] != '0';
            }();
            return on;
        }

        KernelProfile& kernel_profile() {
            static KernelProfile profile;
            return profile;
        }
    }

    namespace {
        /**
         * Appends to the open command buffer (opening one if needed) under
         * encode_mutex; serial dispatch type orders every dispatch after the
         * previous one. Does not wait: synchronize() drains.
         * @brief Encode one dispatch into the batched command stream.
         */
        template<typename Dispatch>
        void encode(Runtime& rt, const std::string& name, id<MTLComputePipelineState> state,
                    const std::vector<ComputeCallArg>& args, Dispatch&& dispatch) {
            const std::lock_guard lock(rt.encode_mutex);
            @autoreleasepool {
                if (rt.open_cb == nil) {
                    rt.open_cb = [rt.queue commandBuffer];
                    rt.open_seq = rt.next_seq++;
                    Runtime* const rtp = &rt;
                    const uint64_t seq = rt.open_seq;
                    [rt.open_cb addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                        const bool failed = [cb status] == MTLCommandBufferStatusError;
                        if (failed) {
                            const std::lock_guard elock(rtp->error_mutex);
                            if (rtp->async_error.empty()) {
                                rtp->async_error = "Metal command buffer failed: " + to_string([cb error]);
                            }
                        }
                        const std::lock_guard ilock(rtp->inflight_mutex);
                        rtp->inflight.erase(seq);
                        if (failed) {
                            rtp->failed_unsignaled.insert(seq);
                        }
                        // A failed buffer may never reach its signal, which
                        // would stall every later buffer. Raise it from the
                        // CPU once every lower-numbered buffer has completed:
                        // their own signals have then executed, so the value
                        // only moves forward.
                        while (!rtp->failed_unsignaled.empty()) {
                            const uint64_t f = *rtp->failed_unsignaled.begin();
                            if (!rtp->inflight.empty() && rtp->inflight.begin()->first < f) {
                                break;
                            }
                            if ([rtp->stream_event signaledValue] < f) {
                                rtp->stream_event.signaledValue = f;
                            }
                            rtp->failed_unsignaled.erase(rtp->failed_unsignaled.begin());
                        }
                    }];
                    [rt.open_cb encodeWaitForEvent:rt.stream_event value:seq - 1];
                    rt.open_enc = [rt.open_cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
                }
                id<MTLComputeCommandEncoder> const enc = rt.open_enc;
                [enc setComputePipelineState:state];
                for (NSUInteger i = 0; i < args.size(); ++i) {
                    const auto& arg = args[i];
                    if (arg.buffer != nil) {
                        [enc setBuffer:arg.buffer offset:arg.offset atIndex:i];
                    } else {
                        [enc setBytes:arg.bytes.data() length:arg.bytes.size() atIndex:i];
                    }
                }
                dispatch(enc);
                {
                    const std::lock_guard alock(rt.alloc_mutex);
                    for (const auto& arg : args) {
                        if (arg.buffer != nil) {
                            if (const auto it = rt.allocations.find(arg.base); it != rt.allocations.end()) {
                                it->second.last_seq = rt.open_seq;
                            }
                        }
                    }
                }
                if (profiling()) {
                    id<MTLCommandBuffer> const cb = rt.open_cb;
                    flush_locked(rt);
                    [cb waitUntilCompleted];
                    auto& profile = kernel_profile();
                    const std::lock_guard plock(profile.mutex);
                    auto& entry = profile.totals[name];
                    entry.first += [cb GPUEndTime] - [cb GPUStartTime];
                    entry.second += 1;
                } else if (++rt.open_count >= kFlushEvery) {
                    flush_locked(rt);
                }
            }
        }
    }

    void ComputeCall::run_groups(const size_t (&groups)[3], const size_t (&threads)[3]) {
        if (groups[0] == 0 || groups[1] == 0 || groups[2] == 0) {
            return;
        }
        const auto max_group = static_cast<size_t>([impl_->state maxTotalThreadsPerThreadgroup]);
        if (threads[0] * threads[1] * threads[2] > max_group) {
            throw ErrorHandling::GPUInvalidValue("Metal kernel " + impl_->name + ": threadgroup exceeds the pipeline maximum " + std::to_string(max_group));
        }
        encode(*impl_->rt, impl_->name, impl_->state, impl_->args, [&](id<MTLComputeCommandEncoder> enc) {
            [enc dispatchThreadgroups:MTLSizeMake(groups[0], groups[1], groups[2])
                threadsPerThreadgroup:MTLSizeMake(threads[0], threads[1], threads[2])];
        });
    }

    void ComputeCall::run(const size_t threads, const size_t group) {
        if (threads == 0) {
            return;
        }
        auto& rt = *impl_->rt;
        const auto max_group = static_cast<size_t>([impl_->state maxTotalThreadsPerThreadgroup]);
        const size_t width = group != 0 ? group : std::min<size_t>(max_group, 256);
        if (width > max_group) {
            throw ErrorHandling::GPUInvalidValue("Metal kernel " + impl_->name + ": threadgroup of " +
                                                 std::to_string(width) + " exceeds the pipeline maximum " + std::to_string(max_group));
        }
        encode(rt, impl_->name, impl_->state, impl_->args, [&](id<MTLComputeCommandEncoder> enc) {
            [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        });
    }
}
#endif
