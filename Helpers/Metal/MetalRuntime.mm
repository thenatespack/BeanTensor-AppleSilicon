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
#include <cstring>
#include <map>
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
    namespace {
        struct Allocation {
            id<MTLBuffer> buffer;
            size_t size;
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

            Runtime() {
                @autoreleasepool {
                    device = MTLCreateSystemDefaultDevice();
                    if (device != nil) {
                        queue = [device newCommandQueue];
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
        @autoreleasepool {
            buffer = [rt.device newBufferWithLength:bytes options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked];
        }
        if (buffer == nil) {
            throw ErrorHandling::GPUOutOfMemory("MTLDevice newBufferWithLength failed for " + std::to_string(bytes) + " bytes");
        }
        void* const ptr = [buffer contents];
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
        std::memmove(dst, src, bytes);
    }

    void synchronize() {
        auto& rt = runtime();
        if (rt.queue == nil) {
            return;
        }
        // The queue executes in submission order, so an empty command buffer
        // completes only after everything committed before it.
        @autoreleasepool {
            id<MTLCommandBuffer> const cb = [rt.queue commandBuffer];
            [cb commit];
            [cb waitUntilCompleted];
        }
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
        struct Arg {
            id<MTLBuffer> buffer = nil;
            size_t offset = 0;
            std::vector<uint8_t> bytes;
        };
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
        std::string failure;
        @autoreleasepool {
            id<MTLCommandBuffer> const cb = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> const enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:impl_->state];
            for (NSUInteger i = 0; i < impl_->args.size(); ++i) {
                const auto& arg = impl_->args[i];
                if (arg.buffer != nil) {
                    [enc setBuffer:arg.buffer offset:arg.offset atIndex:i];
                } else {
                    [enc setBytes:arg.bytes.data() length:arg.bytes.size() atIndex:i];
                }
            }
            [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] == MTLCommandBufferStatusError) {
                failure = to_string([cb error]);
            }
        }
        if (!failure.empty()) {
            throw ErrorHandling::GPULaunchFailure("Metal kernel " + impl_->name + ": " + failure);
        }
    }
}
#endif
