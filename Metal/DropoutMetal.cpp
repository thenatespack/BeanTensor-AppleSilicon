/**
 * @file DropoutMetal.cpp
 * @author GreenBean
 * @brief Metal backend for the inverted dropout mask (train_mask_gpu).
 * @internal
 * The mask is built by the CPU implementation over a host alias of x's
 * metadata (the same seeded stream, so the mask equals the CPU backend's bit
 * for bit) and copied into a new GPU tensor.
 * @endinternal
 * @version 0.1.0
 * @date 2026-12-07
 */
#if defined(USE_METAL)
#include <vector>

#include "Math/Dropout/Dropout.h"
#include "Math/Dropout/DropoutShared.h"
#include "Metal/MetalOps.h"

namespace BeanTensor::Math::Dropout {
    Tensors::Tensor train_mask_gpu(const Tensors::Tensor& x, const float64_t p, const int64_t seed) {
        using Tensors::detail::MetalAccess;
        if (x.device != Tensors::Device::GPU) {
            throw ErrorHandling::DirectFunctionCallOnWrongDataSource("GPU", stringify_device_source(x.device));
        }
        const auto host_x = MetalAccess::host_alias(x);
        auto mask = train_mask_cpu(*host_x, p, seed);
        mask.sync();
        auto out = Tensors::Tensor(std::vector(x.shape, x.shape + x.ndim), x.dtype, Tensors::Device::GPU, false);
        Metal::copy(MetalAccess::at(out), MetalAccess::at(mask), x.nbytes);
        return out;
    }
}
#endif
