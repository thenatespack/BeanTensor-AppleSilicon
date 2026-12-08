/**
 * @file MetalOps.h
 * @author GreenBean
 * @brief Shared host-side plumbing for the Metal implementations of the *_gpu entry points.
 * @internal
 * Every Metal entry point follows the CUDA/HIP contract: validate devices,
 * capture raw storage by value, queue the launch on the CPU thread pool, and
 * hand the future to every tensor involved so teardown and later reads drain
 * it. MetalAccess is the one friend of Tensor these files need.
 *
 * Kernel names are "bt_<op>_<tag>" with the tag from dtype_tag(); the MSL side
 * instantiates one kernel per supported storage type (Metal/Kernels/).
 * @endinternal
 * @version 0.1.0
 * @date 2026-12-07
 */
#pragma once

#if defined(USE_METAL)
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <utility>
#include <vector>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>

#include "Helpers/CPUThreading.h"
#include "Helpers/Errors.h"
#include "Helpers/Metal/MetalRuntime.h"
#include "Math/Shape/Indexing/IndexingShared.h"
#include "Tensor/Tensor.h"

namespace BeanTensor::Tensors::detail {
    struct MetalAccess {
        /**
         * @brief Pointer to the tensor's first element (data + offset), as a kernel buffer argument.
         */
        [[nodiscard]] static void* at(const Tensor& t) {
            return static_cast<uint8_t*>(t.data) + t.offset * DataTypes::dtype_bytes(t.dtype);
        }
        [[nodiscard]] static DataTypes::DType dtype(const Tensor& t) { return t.dtype; }
        [[nodiscard]] static size_t numel(const Tensor& t) { return t.numel; }
        [[nodiscard]] static size_t ndim(const Tensor& t) { return t.ndim; }
        [[nodiscard]] static size_t dim(const Tensor& t, const size_t i) { return t.shape[i]; }
        [[nodiscard]] static size_t stride(const Tensor& t, const size_t i) { return t.dims[i]; }
        [[nodiscard]] static Device device(const Tensor& t) { return t.device; }
        [[nodiscard]] static bool contiguous(const Tensor& t) { return t.is_contiguous; }

        /**
         * Same storage, shape, strides, offset, and dtype; Device::CPU and
         * owns_data = false, so its destructor never frees the GPU buffer.
         * Valid because every Metal buffer is CPU visible.
         * @brief A non-owning CPU-device view of a GPU tensor's shared buffer.
         */
        [[nodiscard]] static std::unique_ptr<Tensor> host_alias(const Tensor& t) {
            auto a = std::make_unique<Tensor>(std::vector<size_t>{1}, t.dtype, Device::CPU);
            a->kill_cpu_data();
            for (size_t i = 0; i < BT_TENSOR_MAX_DIMS; ++i) {
                a->shape[i] = t.shape[i];
                a->dims[i] = t.dims[i];
            }
            a->ndim = t.ndim;
            a->numel = t.numel;
            a->nbytes = t.nbytes;
            a->offset = t.offset;
            a->data = t.data;
            a->is_contiguous = t.is_contiguous;
            a->owns_data = false;
            return a;
        }
    };

    namespace metal {
        /**
         * Short names used in kernel names: "f32", "f16", "bf16", "i32", ...
         * @brief Kernel-name tag for a dtype.
         */
        [[nodiscard]] inline const char* dtype_tag(const DataTypes::DType dtype) {
            using DType = DataTypes::DType;
            switch (dtype) {
                case DType::Float32: return "f32";
                case DType::Float16: return "f16";
                case DType::BFloat16: return "bf16";
                case DType::Float64: return "f64";
                case DType::Float16x2: return "f16x2";
                case DType::BFloat16x2: return "bf16x2";
                case DType::Int64: return "i64";
                case DType::Int32: return "i32";
                case DType::Int16: return "i16";
                case DType::Int8: return "i8";
                case DType::UInt64: return "u64";
                case DType::UInt32: return "u32";
                case DType::UInt16: return "u16";
                case DType::UInt8: return "u8";
                case DType::Int4x2: return "i4x2";
                default: return "unknown";
            }
        }

        /**
         * @brief True for the dtypes the float Metal kernels instantiate: Float32, Float16, BFloat16.
         */
        [[nodiscard]] inline bool is_float_storage(const DataTypes::DType dtype) {
            using DType = DataTypes::DType;
            return dtype == DType::Float32 || dtype == DType::Float16 || dtype == DType::BFloat16;
        }

        /**
         * True when every listed tensor has the same dtype and it is one the
         * float kernels instantiate; anything else takes the host fallback.
         * @brief Whether the float Metal kernels cover this call.
         */
        [[nodiscard]] inline bool uniform_float(std::initializer_list<const Tensor*> tensors) {
            const auto dtype = MetalAccess::dtype(**tensors.begin());
            if (!is_float_storage(dtype)) {
                return false;
            }
            for (const auto* const t : tensors) {
                if (MetalAccess::dtype(*t) != dtype) {
                    return false;
                }
            }
            return true;
        }

        /**
         * @brief "bt_<op>_<tag>".
         */
        [[nodiscard]] inline std::string kernel(const char* op, const DataTypes::DType dtype) {
            return std::string("bt_") + op + "_" + dtype_tag(dtype);
        }

        /**
         * @brief Throw DirectFunctionCallOnWrongDataSource unless every tensor is on the GPU.
         */
        inline void require_gpu(std::initializer_list<const Tensor*> tensors) {
            for (const auto* const t : tensors) {
                if (MetalAccess::device(*t) != Device::GPU) {
                    throw ErrorHandling::DirectFunctionCallOnWrongDataSource("GPU", stringify_device_source(MetalAccess::device(*t)));
                }
            }
        }

        /**
         * @brief Grid sizes are 32-bit in the kernels; reject larger launches.
         */
        inline uint32_t grid32(const size_t n, const char* op) {
            if (n > std::numeric_limits<uint32_t>::max()) {
                throw ErrorHandling::DimensionTooLarge(std::string(op) + ": more than 2^32 - 1 elements on the Metal backend");
            }
            return static_cast<uint32_t>(n);
        }

        /**
         * @brief A temporary GPU buffer released on scope exit.
         */
        class Scratch {
        public:
            explicit Scratch(const size_t bytes) : ptr_(Metal::allocate(bytes == 0 ? 1 : bytes)) {}
            ~Scratch() { Metal::release_quiet(ptr_); }
            Scratch(const Scratch&) = delete;
            Scratch& operator=(const Scratch&) = delete;
            template<typename T = void>
            [[nodiscard]] T* get() const { return static_cast<T*>(ptr_); }
        private:
            void* ptr_;
        };

        /**
         * Reads an integer index tensor (CPU visible: Metal memory is shared),
         * range-checks every entry against [0, extent) with the same rule as
         * the CPU/CUDA paths (IndexOutOfRange on a negative or too-large
         * index), and writes them as uint32 into a scratch buffer for the
         * kernel. Run inside the pool worker, after the index tensor is synced.
         * @brief Stage integer indices as a uint32 GPU buffer.
         */
        [[nodiscard]] inline std::unique_ptr<Scratch> stage_indices(const void* data, const DataTypes::DType dtype,
                                                                     const size_t count, const size_t extent) {
            if (extent > std::numeric_limits<uint32_t>::max()) {
                throw ErrorHandling::DimensionTooLarge("index extent exceeds 2^32 - 1 on the Metal backend");
            }
            // The indices may have just been written by a kernel still in flight.
            Metal::synchronize(data);
            auto out = std::make_unique<Scratch>(count * sizeof(uint32_t));
            auto* const dst = out->get<uint32_t>();
            const auto copy = [&]<typename I>(const I* src) {
                for (size_t j = 0; j < count; ++j) {
                    dst[j] = static_cast<uint32_t>(indexing_shared::checked_axis_index(src, j, extent));
                }
            };
            using DType = DataTypes::DType;
            switch (dtype) {
                case DType::Int8: copy(static_cast<const int8_t*>(data)); break;
                case DType::UInt8: copy(static_cast<const uint8_t*>(data)); break;
                case DType::Int16: copy(static_cast<const int16_t*>(data)); break;
                case DType::UInt16: copy(static_cast<const uint16_t*>(data)); break;
                case DType::Int32: copy(static_cast<const int32_t*>(data)); break;
                case DType::UInt32: copy(static_cast<const uint32_t*>(data)); break;
                case DType::Int64: copy(static_cast<const int64_t*>(data)); break;
                case DType::UInt64: copy(static_cast<const uint64_t*>(data)); break;
                default:
                    throw ErrorHandling::NotImplemented(std::string("index dtype ") + dtype_tag(dtype) + " on the Metal backend");
            }
            return out;
        }

        /**
         * C {m, n} = A {m, k} x B {k, n} per batch (row-major, contiguous,
         * float accumulation), on the 64x64-tile bt_gemm kernel.
         * @brief Encode one (batched) GEMM; call from inside a pool worker.
         */
        inline void encode_gemm(void* const c, const void* const a, const void* const b, const uint32_t m, const uint32_t k,
                                const uint32_t n, const size_t batch, const DataTypes::DType dtype) {
            struct Dims {
                uint32_t m, k, n;
            };
            constexpr size_t tile = 64;
            if (m == 0 || n == 0 || batch == 0) {
                return;
            }
            const size_t tiles = ((n + tile - 1) / tile) * ((m + tile - 1) / tile);
            // Few output tiles over a long k leave most of the GPU idle: split k
            // into chunks of at least 512 so there are ~128 threadgroups.
            constexpr size_t kMinChunk = 512;
            constexpr size_t kTargetGroups = 128;
            if (batch == 1 && tiles < kTargetGroups / 2 && k >= 2 * kMinChunk) {
                const auto splits = std::min<size_t>((k + kMinChunk - 1) / kMinChunk, (kTargetGroups + tiles - 1) / tiles);
                const auto chunk = static_cast<uint32_t>((((k + splits - 1) / splits) + 15) / 16 * 16);
                const auto used = static_cast<uint32_t>((k + chunk - 1) / chunk);
                const auto mn = static_cast<uint32_t>(size_t{m} * n);
                Scratch partials(size_t{used} * mn * sizeof(float));
                Metal::ComputeCall(kernel("gemm_splitk", dtype)).buffer(partials.get()).buffer(a).buffer(b).value(Dims{m, k, n}).value(chunk)
                    .run_groups({(n + tile - 1) / tile, (m + tile - 1) / tile, used}, {16, 16, 1});
                Metal::ComputeCall(kernel("gemm_reduce", dtype)).buffer(c).buffer(partials.get()).value(mn).value(used).run(mn);
                return;
            }
            Metal::ComputeCall(kernel("gemm", dtype)).buffer(c).buffer(a).buffer(b).value(Dims{m, k, n})
                .run_groups({(n + tile - 1) / tile, (m + tile - 1) / tile, batch}, {16, 16, 1});
        }

        /**
         * The work runs on the pool; its future lands on every tensor listed,
         * exactly like the CUDA/HIP wrappers.
         * @brief Queue `work` and attach its future to the tensors.
         */
        inline void submit(std::initializer_list<const Tensor*> tensors, std::function<void()> work) {
            auto& pool = Threading::GetCPUThreadPool();
            const auto future = pool.submit(std::move(work), Threading::TaskPriority::High).share();
            for (const auto* const t : tensors) {
                t->give_future(future);
            }
        }

        /**
         * Host fallback for an op, or a dtype, with no Metal kernel. Every
         * Tensor argument is drained (its pool work, then any GPU command
         * buffer still using its buffer) and replaced by a CPU-device alias of
         * the same shared memory; other arguments pass through. `fn` (normally
         * the op's *_cpu twin) runs on the aliases and is waited for, so its
         * results are in place, bit identical to the CPU backend, and its
         * errors are thrown here, when this returns.
         * @brief Run a CPU implementation directly over GPU tensors' shared buffers.
         */
        template<typename Fn, typename... Args>
        void on_host(Fn&& fn, Args&&... args) {
            std::vector<std::unique_ptr<Tensor>> aliases;
            aliases.reserve(sizeof...(Args));
            const auto map = [&]<typename X>(X&& x) -> decltype(auto) {
                if constexpr (std::is_same_v<std::remove_cvref_t<X>, Tensor>) {
                    x.sync();
                    Metal::synchronize(MetalAccess::at(x));
                    aliases.push_back(MetalAccess::host_alias(x));
                    return static_cast<Tensor&>(*aliases.back());
                } else if constexpr (std::is_pointer_v<std::remove_cvref_t<X>> &&
                                     std::is_same_v<std::remove_cv_t<std::remove_pointer_t<std::remove_cvref_t<X>>>, Tensor>) {
                    // Optional tensors (a nullable bias) pass as pointers.
                    if (x == nullptr) {
                        return static_cast<Tensor*>(nullptr);
                    }
                    x->sync();
                    Metal::synchronize(MetalAccess::at(*x));
                    aliases.push_back(MetalAccess::host_alias(*x));
                    return static_cast<Tensor*>(aliases.back().get());
                } else {
                    return std::forward<X>(x);
                }
            };
            std::forward<Fn>(fn)(map(std::forward<Args>(args))...);
            for (const auto& alias : aliases) {
                alias->sync();
            }
        }
    }
}

/**
 * Calls the CPU twin `cpu_fn` on the given arguments through metal::on_host.
 * @brief Host fallback to a *_cpu function from a Metal *_gpu entry point.
 */
#define BT_METAL_ON_HOST(cpu_fn, ...) \
    ::BeanTensor::Tensors::detail::metal::on_host([](auto&&... bt_args) { cpu_fn(bt_args...); }, __VA_ARGS__)
#endif
