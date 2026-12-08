/**
 * @file IndexingMetal.cpp
 * @author GreenBean
 * @brief Metal cat and gather: byte copies over the shared GPU buffers.
 * @internal
 * The CUDA/HIP forwards of these ops are host-driven device-to-device copies
 * (cudaMemcpy per slab / per element). Metal buffers are CPU visible and every
 * earlier kernel has completed by the time this pool task runs (the tensors'
 * futures order it), so the same copies are plain memcpy calls here.
 * @endinternal
 * @version 0.1.0
 * @date 2026-12-07
 */
#if defined(USE_METAL)
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "Math/Shape/Indexing/Indexing.h"
#include "Metal/MetalOps.h"

namespace BeanTensor::Tensors::detail {
    void cat_gpu(const std::vector<Tensor>& tensors, const Tensor& out, const size_t axis) {
        for (const auto& t : tensors) {
            metal::require_gpu({&t});
        }
        metal::require_gpu({&out});
        auto* const out_data = static_cast<uint8_t*>(MetalAccess::at(out));
        const auto elem = DataTypes::dtype_bytes(MetalAccess::dtype(out));
        auto outer = size_t{1};
        for (size_t d = 0; d < axis; ++d) {
            outer *= MetalAccess::dim(out, d);
        }
        auto inner = size_t{1};
        for (auto d = axis + 1; d < MetalAccess::ndim(out); ++d) {
            inner *= MetalAccess::dim(out, d);
        }
        const auto out_extent = MetalAccess::dim(out, axis);
        std::vector<std::pair<const uint8_t*, size_t>> inputs;
        inputs.reserve(tensors.size());
        for (const auto& t : tensors) {
            inputs.emplace_back(static_cast<const uint8_t*>(MetalAccess::at(t)), MetalAccess::dim(t, axis));
        }
        auto& pool = Threading::GetCPUThreadPool();
        const auto future = pool.submit([=] {
            // Earlier kernels may still be using these buffers.
            Metal::synchronize(out_data);
            for (const auto& input : inputs) {
                Metal::synchronize(input.first);
            }
            auto running = size_t{0};
            for (const auto& [src, extent] : inputs) {
                for (size_t o = 0; o < outer; ++o) {
                    std::memcpy(out_data + (o * out_extent + running) * inner * elem, src + o * extent * inner * elem, extent * inner * elem);
                }
                running += extent;
            }
        }, Threading::TaskPriority::High).share();
        for (const auto& t : tensors) {
            t.give_future(future);
        }
        out.give_future(future);
    }

    void gather_gpu(const Tensor& t, const Tensor& idx, const Tensor& out, const size_t axis) {
        metal::require_gpu({&t, &idx, &out});
        const auto* const t_data = static_cast<const uint8_t*>(MetalAccess::at(t));
        const void* const idx_data = MetalAccess::at(idx);
        auto* const out_data = static_cast<uint8_t*>(MetalAccess::at(out));
        const auto idx_dtype = MetalAccess::dtype(idx);
        const auto elem = DataTypes::dtype_bytes(MetalAccess::dtype(t));
        const auto extent = MetalAccess::dim(t, axis);
        const auto ndim = MetalAccess::ndim(t);
        const auto numel = MetalAccess::numel(out);
        std::vector<size_t> t_dims(ndim);
        std::vector<size_t> out_dims(ndim);
        for (size_t d = 0; d < ndim; ++d) {
            t_dims[d] = MetalAccess::stride(t, d);
            out_dims[d] = MetalAccess::stride(out, d);
        }
        metal::submit({&t, &idx, &out}, [=] {
            // Earlier kernels may still be using these buffers.
            Metal::synchronize(t_data);
            Metal::synchronize(idx_data);
            Metal::synchronize(out_data);
            const auto run = [&]<typename I>(const I* iptr) {
                for (size_t flat = 0; flat < numel; ++flat) {
                    const auto sel = indexing_shared::checked_axis_index(iptr, flat, extent);
                    auto rem = flat;
                    auto src_off = size_t{0};
                    for (size_t d = 0; d < ndim; ++d) {
                        const auto coord = rem / out_dims[d];
                        rem %= out_dims[d];
                        src_off += (d == axis ? sel : coord) * t_dims[d];
                    }
                    std::memcpy(out_data + flat * elem, t_data + src_off * elem, elem);
                }
            };
            using DType = DataTypes::DType;
            switch (idx_dtype) {
                case DType::Int8: run(static_cast<const int8_t*>(idx_data)); break;
                case DType::UInt8: run(static_cast<const uint8_t*>(idx_data)); break;
                case DType::Int16: run(static_cast<const int16_t*>(idx_data)); break;
                case DType::UInt16: run(static_cast<const uint16_t*>(idx_data)); break;
                case DType::Int32: run(static_cast<const int32_t*>(idx_data)); break;
                case DType::UInt32: run(static_cast<const uint32_t*>(idx_data)); break;
                case DType::Int64: run(static_cast<const int64_t*>(idx_data)); break;
                case DType::UInt64: run(static_cast<const uint64_t*>(idx_data)); break;
                [[unlikely]] default: throw ErrorHandling::UnReachableCode();
            }
        });
    }
}
#endif
