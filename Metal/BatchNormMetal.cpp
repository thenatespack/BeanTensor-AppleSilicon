/**
 * @file BatchNormMetal.cpp
 * @author GreenBean
 * @brief Metal batch normalization: forward (train / eval) and the backward launchers.
 * @internal
 * Kernels in Metal/Kernels/Norm.metal, structured like the CUDA backend:
 * per-channel (mean, invstd) into a scratch buffer, then elementwise passes.
 * Float32 / Float16 / BFloat16 run on the GPU with a float working precision;
 * other dtypes (and mixed input / gradient dtypes) take the CPU implementation
 * over the shared buffers.
 * @endinternal
 * @version 0.1.0
 * @date 2026-12-07
 */
#if defined(USE_METAL)
#include <cstdint>

#include "Math/Autograd/BatchNormG/BatchNormG.h"
#include "Math/Normalization/BatchNorm/BatchNorm.h"
#include "Metal/MetalOps.h"

namespace BeanTensor::Tensors::detail {
    namespace {
        constexpr size_t kBnThreads = 256;

        /**
         * @brief Mirror of BtBnParams in Metal/Kernels/Norm.metal.
         */
        struct BtBnParams {
            uint32_t inner, channels, count;
            float32_t m, eps, momentum;
        };

        BtBnParams bn_params(const size_t channels, const size_t inner, const size_t count, const float64_t eps,
                             const float64_t momentum, const char* op) {
            return {static_cast<uint32_t>(inner), metal::grid32(channels, op), metal::grid32(count, op),
                    static_cast<float32_t>(count / channels), static_cast<float32_t>(eps), static_cast<float32_t>(momentum)};
        }
    }

    void batch_norm_gpu(const Tensor& x, const Tensor& gamma, const Tensor& beta, const Tensor& out,
                        Tensor& running_mean, Tensor& running_var, const bool training,
                        const float64_t momentum, const float64_t eps) {
        metal::require_gpu({&x, &gamma, &beta, &out, &running_mean, &running_var});
        if (!metal::uniform_float({&x, &gamma, &beta, &out, &running_mean, &running_var})) {
            BT_METAL_ON_HOST(batch_norm_cpu, x, gamma, beta, out, running_mean, running_var, training, momentum, eps);
            return;
        }
        const auto channels = MetalAccess::dim(x, 1);
        const auto count = MetalAccess::numel(x);
        if (channels == 0 || count == 0) {
            return;
        }
        const auto inner = count / (MetalAccess::dim(x, 0) * channels);
        const auto p = bn_params(channels, inner, count, eps, momentum, "batch_norm");
        const auto dtype = MetalAccess::dtype(x);
        const void* const x_p = MetalAccess::at(x);
        const void* const g_p = MetalAccess::at(gamma);
        const void* const b_p = MetalAccess::at(beta);
        void* const o_p = MetalAccess::at(out);
        void* const rm_p = MetalAccess::at(running_mean);
        void* const rv_p = MetalAccess::at(running_var);
        metal::submit({&x, &gamma, &beta, &out, &running_mean, &running_var}, [=] {
            metal::Scratch stats(size_t{p.channels} * 2 * sizeof(float32_t));
            if (training) {
                const uint32_t update = 1;
                Metal::ComputeCall(metal::kernel("bn_stats", dtype)).buffer(x_p).buffer(stats.get()).buffer(rm_p).buffer(rv_p)
                    .value(p).value(update).run_groups({p.channels, 1, 1}, {kBnThreads, 1, 1});
            } else {
                Metal::ComputeCall(metal::kernel("bn_eval_stats", dtype)).buffer(rm_p).buffer(rv_p).buffer(stats.get())
                    .value(p).run(p.channels);
            }
            Metal::ComputeCall(metal::kernel("bn_normalize", dtype)).buffer(x_p).buffer(g_p).buffer(b_p).buffer(o_p)
                .buffer(stats.get()).value(p).run(p.count);
        });
    }

    namespace {
        /**
         * The caller (batch_norm_g_node) has drained every input; the kernels
         * are encoded in stream order, so the deltas are complete before any
         * later kernel or host read of them.
         */
        void run_batch_norm_g(const BatchNormGArgs& a, const bool training) {
            if (a.channels == 0 || a.count == 0) {
                return;
            }
            const auto p = bn_params(a.channels, a.inner, a.count, a.eps, 0.0, "batch_norm backward");
            const auto dtype = a.in_dtype;
            metal::Scratch stats(size_t{p.channels} * 2 * sizeof(float32_t));
            metal::Scratch sums(size_t{p.channels} * 2 * sizeof(float32_t));
            if (training) {
                const uint32_t update = 0;
                // rm / rv are not touched with update = 0; bind the scratch in their slots.
                Metal::ComputeCall(metal::kernel("bn_stats", dtype)).buffer(a.x).buffer(stats.get()).buffer(sums.get()).buffer(sums.get())
                    .value(p).value(update).run_groups({p.channels, 1, 1}, {kBnThreads, 1, 1});
            } else {
                Metal::ComputeCall(metal::kernel("bn_eval_stats", dtype)).buffer(a.running_mean).buffer(a.running_var).buffer(stats.get())
                    .value(p).run(p.channels);
            }
            if (training || a.dgamma != nullptr || a.dbeta != nullptr) {
                const uint32_t flags = (a.dgamma != nullptr ? 1u : 0u) | (a.dbeta != nullptr ? 2u : 0u);
                const void* const dg = a.dgamma != nullptr ? a.dgamma : sums.get();
                const void* const db = a.dbeta != nullptr ? a.dbeta : sums.get();
                Metal::ComputeCall(metal::kernel("bn_dysums", dtype)).buffer(a.x).buffer(a.dy).buffer(stats.get()).buffer(sums.get())
                    .buffer(dg).buffer(db).value(p).value(flags).run_groups({p.channels, 1, 1}, {kBnThreads, 1, 1});
            }
            if (a.dx != nullptr) {
                if (training) {
                    Metal::ComputeCall(metal::kernel("bn_train_dx", dtype)).buffer(a.x).buffer(a.dy).buffer(a.gamma).buffer(stats.get())
                        .buffer(sums.get()).buffer(a.dx).value(p).run(p.count);
                } else {
                    Metal::ComputeCall(metal::kernel("bn_eval_dx", dtype)).buffer(a.dy).buffer(a.gamma).buffer(stats.get())
                        .buffer(a.dx).value(p).run(p.count);
                }
            }
        }
    }

    void batch_norm_g_train_gpu(const BatchNormGArgs& a) {
        run_batch_norm_g(a, true);
    }

    void batch_norm_g_eval_gpu(const BatchNormGArgs& a) {
        run_batch_norm_g(a, false);
    }
}
#endif
