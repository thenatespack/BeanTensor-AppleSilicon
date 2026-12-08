/**
 * @file PoolMetal.cpp
 * @author GreenBean
 * @brief Metal MaxPool2d forward and backward.
 * @internal
 * Float32 / Float16 / BFloat16 run Metal kernels (Metal/Kernels/Pool.metal)
 * that follow the CPU window rule exactly. The backward kernel covers
 * non-overlapping windows (stride >= kernel); overlapping windows and other
 * dtypes take the CPU implementation over the shared buffers.
 * @endinternal
 * @version 0.1.0
 * @date 2026-12-07
 */
#if defined(USE_METAL)
#include <cstdint>

#include "Math/Spatial/MaxPool2d/MaxPool2d.h"
#include "Metal/MetalOps.h"

namespace BeanTensor::Tensors::detail {
    namespace {
        /**
         * @brief Mirror of BtPool in Metal/Kernels/Pool.metal.
         */
        struct BtPool {
            uint32_t N, C, H, W, Hout, Wout, kernel_size, stride;
        };

        BtPool pool_dims(const Tensor& x, const Tensor& y, const uint32_t kernel, const uint32_t stride, const char* op) {
            metal::grid32(MetalAccess::numel(x), op);
            metal::grid32(MetalAccess::numel(y), op);
            return {static_cast<uint32_t>(MetalAccess::dim(x, 0)), static_cast<uint32_t>(MetalAccess::dim(x, 1)),
                    static_cast<uint32_t>(MetalAccess::dim(x, 2)), static_cast<uint32_t>(MetalAccess::dim(x, 3)),
                    static_cast<uint32_t>(MetalAccess::dim(y, 2)), static_cast<uint32_t>(MetalAccess::dim(y, 3)), kernel, stride};
        }
    }

    void max_pool2d_gpu(const Tensor& t, Tensor& out, const uint32_t kernel, const uint32_t stride) {
        metal::require_gpu({&t, &out});
        if (!metal::uniform_float({&t, &out})) {
            BT_METAL_ON_HOST(max_pool2d_cpu, t, out, kernel, stride);
            return;
        }
        const auto p = pool_dims(t, out, kernel, stride, "max_pool2d");
        const auto dtype = MetalAccess::dtype(t);
        const auto n = MetalAccess::numel(out);
        const void* const in_p = MetalAccess::at(t);
        void* const out_p = MetalAccess::at(out);
        metal::submit({&t, &out}, [=] {
            if (n > 0) {
                Metal::ComputeCall(metal::kernel("max_pool2d", dtype)).buffer(in_p).buffer(out_p).value(p).run(n);
            }
        });
    }

    void max_pool2d_g_gpu(const Tensor& dy, const Tensor& x, Tensor& dx, const uint32_t kernel, const uint32_t stride) {
        metal::require_gpu({&dy, &x, &dx});
        if (!metal::uniform_float({&dy, &x, &dx}) || stride < kernel) {
            BT_METAL_ON_HOST(max_pool2d_g_cpu, dy, x, dx, kernel, stride);
            return;
        }
        const auto p = pool_dims(x, dy, kernel, stride, "max_pool2d backward");
        const auto dtype = MetalAccess::dtype(x);
        const auto n = MetalAccess::numel(dy);
        const auto dx_bytes = MetalAccess::numel(dx) * DataTypes::dtype_bytes(dtype);
        const void* const dy_p = MetalAccess::at(dy);
        const void* const x_p = MetalAccess::at(x);
        void* const dx_p = MetalAccess::at(dx);
        metal::submit({&dy, &x, &dx}, [=] {
            if (dx_bytes == 0) {
                return;
            }
            // dx = 0, then each window routes its dy (the element width is 2 or 4 bytes).
            const uint8_t zero = 0;
            Metal::ComputeCall("bt_fill_u8").buffer(dx_p).value(zero).run(dx_bytes);
            if (n > 0) {
                Metal::ComputeCall(metal::kernel("max_pool2d_g", dtype)).buffer(dy_p).buffer(x_p).buffer(dx_p).value(p).run(n);
            }
        });
    }
}
#endif
