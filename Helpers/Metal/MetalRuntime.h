/**
 * @file MetalRuntime.h
 * @author GreenBean
 * @brief Plain C++ interface to the Metal backend runtime (device, memory, kernel dispatch).
 * @internal
 * Implemented in MetalRuntime.mm (Objective-C++); this header stays free of
 * Objective-C so every C++ TU can include it.
 *
 * Memory model: every Device::GPU allocation is an MTLBuffer in shared storage,
 * so the pointer a tensor holds is the buffer's CPU-visible contents pointer.
 * Kernels name buffers by that pointer; the runtime maps it (or any interior
 * pointer, for views) back to its MTLBuffer and byte offset.
 *
 * Ordering: ComputeCall::run() commits its command buffer and waits for it, so
 * once it returns the results are visible to the CPU. GPU ops run inside
 * thread-pool tasks exactly as on CUDA/HIP; the tensor's futures carry the
 * ordering, and copy() needs no extra fence.
 * @endinternal
 * @version 0.1.0
 * @date 2026-12-07
 */
#pragma once

#if defined(USE_METAL)
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace BeanTensor::Metal {

    /**
     * @brief True when a Metal device exists and the runtime initialized.
     */
    [[nodiscard]] bool device_available() noexcept;

    /**
     * @brief Name of the Metal device ("Apple M5"), or "" when none is available.
     */
    [[nodiscard]] std::string device_name();

    /**
     * Returns nullptr for bytes == 0, like cudaMalloc. The pointer is at least
     * 256-byte aligned (MTLBuffer contents are page aligned).
     * @brief Allocate a shared-storage GPU buffer.
     * @throws ErrorHandling::GPUNotInitialized when no Metal device is available.
     * @throws ErrorHandling::GPUOutOfMemory when the allocation fails.
     */
    [[nodiscard]] void* allocate(size_t bytes);

    /**
     * @brief Free a pointer returned by allocate(). nullptr is a no-op.
     * @throws ErrorHandling::GPUInvalidValue for a pointer allocate() did not return.
     */
    void release(void* ptr);

    /**
     * For noexcept teardown paths (destructors, failure cleanup): an unknown
     * pointer is ignored instead of thrown.
     * @brief release() that never throws.
     */
    void release_quiet(void* ptr) noexcept;

    /**
     * Any direction (host<->device, device<->device): all GPU memory is CPU
     * visible, so this is a memcpy that first validates device pointers.
     * @brief Copy bytes between two buffers.
     */
    void copy(void* dst, const void* src, size_t bytes);

    /**
     * @brief Block until every command buffer submitted so far has completed.
     */
    void synchronize();

    /**
     * @brief Device memory budget: total = recommendedMaxWorkingSetSize, used = currentAllocatedSize.
     */
    struct MemoryInfo {
        size_t total_bytes = 0;
        size_t free_bytes = 0;
    };
    [[nodiscard]] MemoryInfo memory_info();

    /**
     * @brief True when ptr lies inside a live allocation made by allocate().
     */
    [[nodiscard]] bool owns(const void* ptr) noexcept;

    /**
     * One kernel launch. Arguments bind to consecutive [[buffer(i)]] slots in
     * call order. run() dispatches a 1-D grid of `threads` threads (non-uniform
     * threadgroups, so no bounds rounding is needed in the kernel), commits, and
     * waits; a kernel fault surfaces as ErrorHandling::GPULaunchFailure.
     *
     * Example:
     * @code
     * Metal::ComputeCall("bt_fill_u32").buffer(t.data).value(bits).run(t.numel);
     * @endcode
     * @brief Builder for a single compute-kernel dispatch.
     */
    class ComputeCall {
    public:
        /**
         * @brief Look up (and on first use compile) the kernel function `name`.
         * @throws ErrorHandling::GPULibraryError if the shader library or the function is missing.
         */
        explicit ComputeCall(std::string_view name);
        ~ComputeCall();
        ComputeCall(const ComputeCall&) = delete;
        ComputeCall& operator=(const ComputeCall&) = delete;

        /**
         * @brief Bind a device pointer (base or interior) to the next slot.
         * @throws ErrorHandling::GPUInvalidValue if ptr is not GPU memory.
         */
        ComputeCall& buffer(const void* ptr);

        /**
         * @brief Bind a small constant (<= 4 KiB) by value to the next slot.
         */
        ComputeCall& bytes(const void* data, size_t size);

        template<typename T>
        ComputeCall& value(const T& v) {
            return bytes(&v, sizeof(T));
        }

        /**
         * @brief Dispatch `threads` threads, commit, and wait. threads == 0 is a no-op.
         * @param threads Grid size.
         * @param group Threads per threadgroup; 0 picks the pipeline's maximum, capped at 256.
         */
        void run(size_t threads, size_t group = 0);

    private:
        struct Impl;
        Impl* impl_;
    };
}
#endif
