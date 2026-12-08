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
 * Ordering: ComputeCall::run() appends the dispatch to one batched command
 * stream (a serial compute encoder, committed every few dozen dispatches) and
 * returns without waiting, like a CUDA launch on the default stream. GPU ops
 * run inside thread-pool tasks exactly as on CUDA/HIP, so the tensors' futures
 * order the launches. Any CPU access to GPU memory must call synchronize()
 * first; copy() does so itself.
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
     * visible, so this is synchronize() followed by a memcpy.
     * @brief Copy bytes between two buffers.
     */
    void copy(void* dst, const void* src, size_t bytes);

    /**
     * Commits the open batch first. Rethrows the first asynchronous kernel
     * failure since the last call as ErrorHandling::GPULaunchFailure.
     * @brief Block until every dispatch enqueued so far has completed.
     */
    void synchronize();

    /**
     * Waits only for the command buffer that last used the allocation
     * containing ptr (if it is still in flight); host pointers return at once.
     * Use before the CPU reads or writes a GPU buffer directly.
     * @brief Block until no enqueued dispatch still uses ptr's buffer.
     */
    void synchronize(const void* ptr);

    /**
     * False for host memory and for a buffer no queued or running command
     * buffer uses, so the host may read and write it without waiting.
     * @brief Whether GPU work still pending may touch the allocation holding ptr.
     */
    [[nodiscard]] bool busy(const void* ptr);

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
     * threadgroups, so no bounds rounding is needed in the kernel) into the
     * batched command stream without waiting; a kernel fault surfaces as
     * ErrorHandling::GPULaunchFailure from the next synchronize().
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
         * @brief Enqueue a dispatch of `threads` threads. threads == 0 is a no-op.
         * @param threads Grid size.
         * @param group Threads per threadgroup; 0 picks the pipeline's maximum, capped at 256.
         */
        void run(size_t threads, size_t group = 0);

        /**
         * For kernels that index by threadgroup (row reductions, tiled GEMM).
         * A zero group count is a no-op.
         * @brief Enqueue a dispatch of a grid of whole threadgroups.
         * @param groups Threadgroup counts (x, y, z).
         * @param threads Threads per threadgroup (x, y, z).
         */
        void run_groups(const size_t (&groups)[3], const size_t (&threads)[3]);

    private:
        struct Impl;
        Impl* impl_;
    };
}
#endif
