/**
 * @file NnMetal.cpp
 * @author GreenBean
 * @brief Metal entry points for relu, bias add, gradient accumulation, optimizers, and transpose.
 * @version 0.1.0
 * @date 2026-12-07
 */
#if defined(USE_METAL)
#include <cstdint>

#include "Math/Activations/Relu/Relu.h"
#include "Math/Autograd/BiasAddG/BiasAddG.h"
#include "Math/Autograd/GradAcc/GradAcc.h"
#include "Math/Autograd/ReluG/ReluG.h"
#include "Math/Autograd/TransposeLast2/TransposeLast2.h"
#include "Math/LinearAlgebra/BiasAdd/BiasAdd.h"
#include "Math/Optimization/Adam/Adam.h"
#include "Math/Optimization/SgdUpdate/SgdUpdate.h"
#include "Metal/MetalOps.h"

namespace BeanTensor::Tensors::detail {
    void relu_gpu(const Tensor& t, const Tensor& out) {
        metal::require_gpu({&t, &out});
        const auto dtype = MetalAccess::dtype(t);
        if (!metal::uniform_float({&t, &out})) {
            BT_METAL_ON_HOST(relu_cpu, t, out);
            return;
        }
        const auto n = metal::grid32(MetalAccess::numel(t), "relu");
        void* const out_p = MetalAccess::at(out);
        const void* const in_p = MetalAccess::at(t);
        const auto name = metal::kernel("relu", dtype);
        metal::submit({&t, &out}, [=] {
            Metal::ComputeCall(name).buffer(out_p).buffer(in_p).run(n);
        });
    }

    void relu_g_gpu(const Tensor& dy, const Tensor& x, const Tensor& dx) {
        metal::require_gpu({&dy, &x, &dx});
        const auto dtype = MetalAccess::dtype(x);
        if (!metal::uniform_float({&dy, &x, &dx})) {
            BT_METAL_ON_HOST(relu_g_cpu, dy, x, dx);
            return;
        }
        const auto n = metal::grid32(MetalAccess::numel(x), "relu_g");
        void* const dx_p = MetalAccess::at(dx);
        const void* const x_p = MetalAccess::at(x);
        const void* const dy_p = MetalAccess::at(dy);
        const auto name = metal::kernel("relu_g", dtype);
        metal::submit({&dy, &x, &dx}, [=] {
            Metal::ComputeCall(name).buffer(dx_p).buffer(x_p).buffer(dy_p).run(n);
        });
    }

    void bias_add_gpu(const Tensor& t, const Tensor& bias, const Tensor& out) {
        metal::require_gpu({&t, &bias, &out});
        const auto dtype = MetalAccess::dtype(t);
        if (!metal::uniform_float({&t, &bias, &out})) {
            BT_METAL_ON_HOST(bias_add_cpu, t, bias, out);
            return;
        }
        const auto n = metal::grid32(MetalAccess::numel(t), "bias_add");
        const auto cols = metal::grid32(MetalAccess::dim(t, MetalAccess::ndim(t) - 1), "bias_add");
        void* const out_p = MetalAccess::at(out);
        const void* const in_p = MetalAccess::at(t);
        const void* const b_p = MetalAccess::at(bias);
        const auto name = metal::kernel("bias_add", dtype);
        metal::submit({&t, &bias, &out}, [=] {
            if (cols == 0) {
                return;
            }
            Metal::ComputeCall(name).buffer(out_p).buffer(in_p).buffer(b_p).value(cols).run(n);
        });
    }

    void bias_add_g_gpu(const Tensor& dy, const Tensor& dbias) {
        metal::require_gpu({&dy, &dbias});
        const auto dtype = MetalAccess::dtype(dy);
        if (!metal::uniform_float({&dy, &dbias})) {
            BT_METAL_ON_HOST(bias_add_g_cpu, dy, dbias);
            return;
        }
        const auto cols = metal::grid32(MetalAccess::dim(dy, MetalAccess::ndim(dy) - 1), "bias_add_g");
        const auto rows = metal::grid32(cols == 0 ? 0 : MetalAccess::numel(dy) / cols, "bias_add_g");
        void* const db_p = MetalAccess::at(dbias);
        const void* const dy_p = MetalAccess::at(dy);
        const auto name = metal::kernel("colsum", dtype);
        metal::submit({&dy, &dbias}, [=] {
            Metal::ComputeCall(name).buffer(db_p).buffer(dy_p).value(rows).value(cols).run(cols);
        });
    }

    void grad_acc_gpu(const Tensor& g, const Tensor& d) {
        metal::require_gpu({&g, &d});
        const auto dtype = MetalAccess::dtype(g);
        if (!metal::uniform_float({&g, &d})) {
            BT_METAL_ON_HOST(grad_acc_cpu, g, d);
            return;
        }
        const auto n = metal::grid32(MetalAccess::numel(g), "grad_acc");
        void* const g_p = MetalAccess::at(g);
        const void* const d_p = MetalAccess::at(d);
        const auto name = metal::kernel("grad_acc", dtype);
        metal::submit({&g, &d}, [=] {
            Metal::ComputeCall(name).buffer(g_p).buffer(d_p).run(n);
        });
    }

    void sgd_update_gpu(const Tensor& w, const Tensor& grad, const float64_t lr) {
        metal::require_gpu({&w, &grad});
        const auto dtype = MetalAccess::dtype(w);
        if (!metal::uniform_float({&w, &grad})) {
            BT_METAL_ON_HOST(sgd_update_cpu, w, grad, lr);
            return;
        }
        const auto n = metal::grid32(MetalAccess::numel(w), "sgd_update");
        void* const w_p = MetalAccess::at(w);
        const void* const g_p = MetalAccess::at(grad);
        const auto neg_lr = static_cast<float32_t>(-lr);
        const auto name = metal::kernel("sgd", dtype);
        metal::submit({&w, &grad}, [=] {
            Metal::ComputeCall(name).buffer(w_p).buffer(g_p).value(neg_lr).run(n);
        });
    }

    void adam_update_gpu(const Tensor& w, const Tensor& grad, const Tensor& m, const Tensor& v,
                         const float64_t lr, const float64_t beta1, const float64_t beta2,
                         const float64_t beta1_corr, const float64_t beta2_corr, const float64_t epsilon) {
        metal::require_gpu({&w, &grad, &m, &v});
        const auto dtype = MetalAccess::dtype(w);
        if (!metal::uniform_float({&w, &grad, &m, &v})) {
            BT_METAL_ON_HOST(adam_update_cpu, w, grad, m, v, lr, beta1, beta2, beta1_corr, beta2_corr, epsilon);
            return;
        }
        const auto n = metal::grid32(MetalAccess::numel(w), "adam_update");
        struct Params {
            float32_t neg_lr, beta1, beta2, one_minus_beta1, one_minus_beta2, beta1_corr, beta2_corr, epsilon;
        };
        // Same float32 constants as the CUDA kernel (1 - beta computed in float32).
        const auto b1 = static_cast<float32_t>(beta1);
        const auto b2 = static_cast<float32_t>(beta2);
        const Params p{static_cast<float32_t>(-lr), b1, b2, 1.0f - b1, 1.0f - b2,
                       static_cast<float32_t>(beta1_corr), static_cast<float32_t>(beta2_corr), static_cast<float32_t>(epsilon)};
        void* const w_p = MetalAccess::at(w);
        void* const m_p = MetalAccess::at(m);
        void* const v_p = MetalAccess::at(v);
        const void* const g_p = MetalAccess::at(grad);
        const auto name = metal::kernel("adam", dtype);
        metal::submit({&w, &grad, &m, &v}, [=] {
            Metal::ComputeCall(name).buffer(w_p).buffer(m_p).buffer(v_p).buffer(g_p).value(p).run(n);
        });
    }

    void transpose_last2_gpu(const Tensor& t, const Tensor& out) {
        metal::require_gpu({&t, &out});
        const auto nd = MetalAccess::ndim(t);
        const auto rows = metal::grid32(MetalAccess::dim(t, nd - 2), "transpose_last2");
        const auto cols = metal::grid32(MetalAccess::dim(t, nd - 1), "transpose_last2");
        const auto n = metal::grid32(MetalAccess::numel(t), "transpose_last2");
        const auto width = DataTypes::dtype_bytes(MetalAccess::dtype(t));
        void* const out_p = MetalAccess::at(out);
        const void* const in_p = MetalAccess::at(t);
        const auto name = "bt_transpose_last2_w" + std::to_string(width);
        metal::submit({&t, &out}, [=] {
            if (rows == 0 || cols == 0) {
                return;
            }
            Metal::ComputeCall(name).buffer(out_p).buffer(in_p).value(rows).value(cols).run(n);
        });
    }
}
#endif
