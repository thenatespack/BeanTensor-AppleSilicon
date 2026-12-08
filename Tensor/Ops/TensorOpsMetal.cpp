/**
 * @file TensorOpsMetal.cpp
 * @author GreenBean
 * @brief Metal host wrappers for the basic tensor operations (fill, random, device moves, dtype conversion).
 * @internal
 * Metal GPU memory is shared-storage and CPU visible, so the operations whose
 * result must match the CPU bit for bit (random fill, dtype conversion) run the
 * CPU reference code directly on the GPU buffer; fills run a Metal kernel that
 * stores a host-computed bit pattern. Async contract matches CUDA/HIP: each op
 * syncs the tensor, then queues its work as a pool task the tensor waits on.
 * @endinternal
 * @version 0.1.0
 * @date 2026-12-07
 */
#if defined(USE_METAL)
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "Tensor/Tensor.h"
#include "Tensor/DTypes.h"
#include "TensorOps.h"

#include "Helpers/Alloc.h"
#include "Helpers/CPUThreading.h"
#include "Helpers/Metal/MetalRuntime.h"
#include "Intrinsics/Dispatcher.h"
#include "Intrinsics/Native/DTypeConversions.h"

namespace BeanTensor::Tensors::detail {
    using namespace BeanTensor::Intrinsics::detail;

    namespace {
        template<typename Bits>
        void launch_fill(void* const data, const size_t numel, const Bits bits) {
            static_assert(sizeof(Bits) == 1 || sizeof(Bits) == 2 || sizeof(Bits) == 4 || sizeof(Bits) == 8);
            if (numel == 0) {
                return;
            }
            if (numel > std::numeric_limits<uint32_t>::max()) {
                throw ErrorHandling::NotImplemented("Metal fill of more than 2^32 - 1 elements");
            }
            const char* const kernel = sizeof(Bits) == 1 ? "bt_fill_u8"
                                     : sizeof(Bits) == 2 ? "bt_fill_u16"
                                     : sizeof(Bits) == 4 ? "bt_fill_u32"
                                                         : "bt_fill_u64";
            Metal::ComputeCall(kernel).buffer(data).value(bits).run(numel);
        }

        template<typename T>
        auto bits_of(const T v) {
            if constexpr (sizeof(T) == 1) {
                return bit_cast_memcpy<uint8_t>(v);
            } else if constexpr (sizeof(T) == 2) {
                return bit_cast_memcpy<uint16_t>(v);
            } else if constexpr (sizeof(T) == 4) {
                return bit_cast_memcpy<uint32_t>(v);
            } else {
                return bit_cast_memcpy<uint64_t>(v);
            }
        }

        /**
         * Same value casts as the CUDA/HIP launch_set_static: integers by
         * static_cast, fp16/bf16 through fp32 with round-to-nearest-even, packed
         * dtypes duplicate the lane, Int4x2 clamps to [-8, 7] in both lanes.
         * @brief Fill a GPU buffer with `amount` converted to `dtype`.
         */
        template<typename Val>
        void set_static(void* const data, const size_t numel, const DataTypes::DType dtype, const Val amount) {
            using DType = DataTypes::DType;
            bool ignored = false;
            switch (dtype) {
                case DType::Int8:    launch_fill(data, numel, bits_of(static_cast<int8_t>(amount))); break;
                case DType::Int16:   launch_fill(data, numel, bits_of(static_cast<int16_t>(amount))); break;
                case DType::Int32:   launch_fill(data, numel, bits_of(static_cast<int32_t>(amount))); break;
                case DType::Int64:   launch_fill(data, numel, bits_of(static_cast<int64_t>(amount))); break;
                case DType::UInt8:   launch_fill(data, numel, bits_of(static_cast<uint8_t>(amount))); break;
                case DType::UInt16:  launch_fill(data, numel, bits_of(static_cast<uint16_t>(amount))); break;
                case DType::UInt32:  launch_fill(data, numel, bits_of(static_cast<uint32_t>(amount))); break;
                case DType::UInt64:  launch_fill(data, numel, bits_of(static_cast<uint64_t>(amount))); break;
                case DType::Float32: launch_fill(data, numel, bits_of(static_cast<float32_t>(amount))); break;
                case DType::Float64: launch_fill(data, numel, bits_of(static_cast<float64_t>(amount))); break;
                case DType::Float16:
                    launch_fill(data, numel, bits_of(unaccel_fp32_to_fp16_tracked(static_cast<float32_t>(amount), ignored)));
                    break;
                case DType::BFloat16:
                    launch_fill(data, numel, bits_of(unaccel_fp32_to_bf16_tracked(static_cast<float32_t>(amount), ignored)));
                    break;
                case DType::Float16x2: {
                    const auto lane = static_cast<uint32_t>(bits_of(unaccel_fp32_to_fp16_tracked(static_cast<float32_t>(amount), ignored)));
                    launch_fill(data, numel, static_cast<uint32_t>(lane | (lane << 16)));
                    break;
                }
                case DType::BFloat16x2: {
                    const auto lane = static_cast<uint32_t>(bits_of(unaccel_fp32_to_bf16_tracked(static_cast<float32_t>(amount), ignored)));
                    launch_fill(data, numel, static_cast<uint32_t>(lane | (lane << 16)));
                    break;
                }
                case DType::Int4x2: {
                    auto lane = int8_t{0};
                    if constexpr (std::is_unsigned_v<Val>) {
                        lane = amount > static_cast<Val>(7) ? int8_t{7} : static_cast<int8_t>(amount);
                    } else {
                        if (amount > static_cast<Val>(7)) {
                            lane = int8_t{7};
                        } else if (amount < static_cast<Val>(-8)) {
                            lane = int8_t{-8};
                        } else {
                            lane = static_cast<int8_t>(amount);
                        }
                    }
                    launch_fill(data, numel, bits_of(pack_int4x2(lane, lane)));
                    break;
                }
                [[unlikely]] default:
                    throw ErrorHandling::NotImplemented();
            }
        }
    }

    void set_amount_gpu(Tensor& t, const int64_t amount) {
        if (t.device != Device::GPU) {
            throw ErrorHandling::DirectFunctionCallOnWrongDataSource("GPU", stringify_device_source(t.device));
        }
        t.sync();
        auto& pool = Threading::GetCPUThreadPool();
        const auto future = pool.submit([&t, amount] {
            set_static(t.data, t.numel, t.dtype, amount);
        }, Threading::TaskPriority::High).share();
        t.give_future(future);
    }

    void set_amount_gpu(Tensor& t, const uint64_t amount) {
        if (t.device != Device::GPU) {
            throw ErrorHandling::DirectFunctionCallOnWrongDataSource("GPU", stringify_device_source(t.device));
        }
        t.sync();
        auto& pool = Threading::GetCPUThreadPool();
        const auto future = pool.submit([&t, amount] {
            set_static(t.data, t.numel, t.dtype, amount);
        }, Threading::TaskPriority::High).share();
        t.give_future(future);
    }

    void set_amount_gpu(Tensor& t, const float64_t amount) {
        if (t.device != Device::GPU) {
            throw ErrorHandling::DirectFunctionCallOnWrongDataSource("GPU", stringify_device_source(t.device));
        }
        t.sync();
        auto& pool = Threading::GetCPUThreadPool();
        const auto future = pool.submit([&t, amount] {
            set_static(t.data, t.numel, t.dtype, amount);
        }, Threading::TaskPriority::High).share();
        t.give_future(future);
    }

    /**
     * Generated on the CPU with the CPU generator, then copied, exactly like
     * CUDA/HIP, so a seed gives the same values on every backend.
     * @brief Fill a GPU tensor with uniformly distributed random values.
     */
    void set_random_gpu(Tensor& t, const float64_t min, const float64_t max, const std::int64_t seed) {
        if (t.device != Device::GPU) {
            throw ErrorHandling::DirectFunctionCallOnWrongDataSource("GPU", stringify_device_source(t.device));
        }
        t.sync();
        const auto worker = [&t, min, max, seed] {
            auto temp = Tensor({t.numel}, t.dtype, Device::CPU, false);
            temp.random(min, max, seed);
            // A helping wait: this pool worker keeps executing pool tasks (the
            // fill's own chunks included) until temp's futures are ready.
            auto& pool = Threading::GetCPUThreadPool();
            const auto tasks = std::move(temp.pending_tasks);
            temp.pending_tasks.clear();
            pool.HelpWait(tasks);
            for (const auto& f : tasks) {
                f.get();
            }
            // Never call sync() inside a tensor's own worker (documented deadlock).
            Metal::copy(t.data, temp.data, t.nbytes);
        };
        auto& pool = Threading::GetCPUThreadPool();
        const auto future = pool.submit(worker, Threading::TaskPriority::High).share();
        t.give_future(future);
    }

    void move_to_gpu(Tensor& t) {
        if (t.device != Device::CPU) {
            throw ErrorHandling::DirectFunctionCallOnWrongDataSource("CPU", stringify_device_source(t.device));
        }
        t.sync();
        t.kill_buffer();
        const auto worker = [&t] {
            void* const buffer = Metal::allocate(t.nbytes);
            Metal::copy(buffer, t.data, t.nbytes);
            t.kill_cpu_data();
            t.data = buffer;
            t.device = Device::GPU;
        };
        auto& pool = Threading::GetCPUThreadPool();
        const auto future = pool.submit(worker, Threading::TaskPriority::High).share();
        t.give_future(future);
    }

    void move_to_cpu(Tensor& t) {
        if (t.device != Device::GPU) {
            throw ErrorHandling::DirectFunctionCallOnWrongDataSource("GPU", stringify_device_source(t.device));
        }
        t.sync();
        t.kill_buffer();
        const auto worker = [&t] {
            void* const buffer = bt_aligned_alloc(t.nbytes);
            if (buffer == nullptr && t.nbytes != 0) {
                throw ErrorHandling::OutOfMemory();
            }
            Metal::copy(buffer, t.data, t.nbytes);
            Metal::release(t.data);
            t.data = buffer;
            t.device = Device::CPU;
        };
        auto& pool = Threading::GetCPUThreadPool();
        const auto future = pool.submit(worker, Threading::TaskPriority::High).share();
        t.give_future(future);
    }

    /**
     * Runs the CPU scalar conversion (convert_to_dst) over the shared GPU
     * buffers, so results are bit-identical to a CPU convert_dtype.
     * @brief Convert a GPU tensor's dtype.
     */
    void convert_gpu(Tensor& t, const DataTypes::DType& new_dtype, const ConversionClampMethod method) {
        if (t.device != Device::GPU) return;
        if (t.dtype == new_dtype) return;
        t.sync();
        t.kill_buffer();
        // new_dtype/method by value: the worker outlives the caller's temporaries.
        const auto worker = [&t, new_dtype, method] {
            const size_t target_bytes = t.numel * DataTypes::dtype_bytes(new_dtype);
            if (t.convert_buffer == nullptr || t.convert_buffer_size < target_bytes) {
                Metal::release(t.convert_buffer);
                t.convert_buffer = nullptr;
                t.convert_buffer = Metal::allocate(target_bytes);
                t.convert_buffer_size = target_bytes;
            }
            // The CPU conversion reads and writes the buffers directly.
            Metal::synchronize(t.data);
            Metal::synchronize(t.convert_buffer);
            std::atomic<bool> flag{false};
            std::vector<std::shared_future<void>> futures;
            using DType = DataTypes::DType;
            switch (t.dtype) {
                case DType::BFloat16:   convert_to_dst<bfloat16_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                case DType::BFloat16x2: convert_to_dst<bfloat16x2_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                case DType::Float16:    convert_to_dst<float16_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                case DType::Float16x2:  convert_to_dst<float16x2_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                case DType::Float32:    convert_to_dst<float32_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                case DType::Float64:    convert_to_dst<float64_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                case DType::Int64:      convert_to_dst<int64_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                case DType::Int32:      convert_to_dst<int32_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                case DType::Int16:      convert_to_dst<int16_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                case DType::Int8:       convert_to_dst<int8_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                case DType::UInt64:     convert_to_dst<uint64_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                case DType::UInt32:     convert_to_dst<uint32_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                case DType::UInt16:     convert_to_dst<uint16_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                case DType::UInt8:      convert_to_dst<uint8_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                case DType::Int4x2:     convert_to_dst<int4x2_t>(new_dtype, t.data, t.convert_buffer, t.numel, flag, method, futures); break;
                [[unlikely]] default: throw ErrorHandling::NotImplemented();
            }
            Threading::GetCPUThreadPool().HelpWait(futures);
            for (const auto& f : futures) {
                f.get();
            }
            if (flag.load(std::memory_order_relaxed)) {
                throw std::range_error("convert_gpu: conversion event the active ConversionClampMethod rejects (NaN/Inf/out-of-range)");
            }
            void* const old_data = t.data;
            t.data = t.convert_buffer;
            t.convert_buffer = old_data;
            t.convert_buffer_size = t.nbytes;
            t.dtype = new_dtype;
            t.nbytes = target_bytes;
            t.owns_data = true;
        };
        auto& pool = Threading::GetCPUThreadPool();
        const auto future = pool.submit(worker, Threading::TaskPriority::High).share();
        t.give_future(future);
    }
}
#endif
