/**
 * @file ConvMetal.cpp
 * @author GreenBean
 * @brief Metal conv2d: im2col, col2im, fused forward, and the backward node.
 * @internal
 * Same im2col + GEMM formulation as the CUDA backend (Math/Convolution, the CUDA sources):
 * forward = im2col, GEMM with the {CRS, K} weight view, {M, K} -> NCHW, bias;
 * backward recomputes im2col and shuffles dy to {M, K}, then dW = colT x dyT,
 * db = rowsum(dyT), dx = col2im(dyT x weightT). Float kinds run Metal
 * kernels; any other dtype takes the CPU implementation over the shared
 * buffers (metal::on_host), bit identical to the CPU backend.
 * @endinternal
 * @version 0.1.0
 * @date 2026-12-07
 */
#if defined(USE_METAL)
#include <cstdint>
#include <string>
#include <vector>

#include "Intrinsics/Native/DTypeConversions.h"
#include "Math/Autograd/AutogradShared.h"
#include "Math/Autograd/GradDType.h"
#include "Math/Autograd/TransposeLast2/TransposeLast2.h"
#include "Math/Convolution/Conv2dG.h"
#include "Math/Convolution/Convolution.h"
#include "Math/Convolution/ConvolutionShared.h"
#include "Math/LinearAlgebra/MatMul/Matmul.h"
#include "Metal/MetalOps.h"

namespace BeanTensor::Tensors::detail {
    namespace {
        /**
         * @brief Mirror of BtConv in Metal/Kernels/Conv.metal.
         */
        struct BtConv {
            uint32_t N, C, H, W, R, S, K, Hout, Wout, M, CRS, stride, padding;
        };

        BtConv bt_conv(const Conv2dShape& s, const uint32_t stride, const uint32_t padding, const char* op) {
            // Every flat index a kernel computes must fit the 32-bit grid.
            metal::grid32(s.M * s.CRS, op);
            metal::grid32(s.M * s.K, op);
            metal::grid32(s.N * s.C * s.H * s.W, op);
            return {static_cast<uint32_t>(s.N), static_cast<uint32_t>(s.C), static_cast<uint32_t>(s.H), static_cast<uint32_t>(s.W),
                    static_cast<uint32_t>(s.R), static_cast<uint32_t>(s.S), static_cast<uint32_t>(s.K),
                    static_cast<uint32_t>(s.Hout), static_cast<uint32_t>(s.Wout), static_cast<uint32_t>(s.M),
                    static_cast<uint32_t>(s.CRS), stride, padding};
        }

        std::string width_kernel(const char* op, const DataTypes::DType dtype) {
            return std::string("bt_") + op + "_w" + std::to_string(DataTypes::dtype_bytes(dtype));
        }

        std::vector<size_t> shape_of(const Tensor& t) {
            std::vector<size_t> out(MetalAccess::ndim(t));
            for (size_t d = 0; d < out.size(); ++d) {
                out[d] = MetalAccess::dim(t, d);
            }
            return out;
        }

        void encode_im2col(const void* x, void* col, const BtConv& c, const DataTypes::DType dtype) {
            const auto total = size_t{c.M} * c.CRS;
            if (total > 0) {
                Metal::ComputeCall(width_kernel("im2col", dtype)).buffer(x).buffer(col).value(c).run(total);
            }
        }

        void encode_nchw_to_mk(const void* dy, void* dyT, const BtConv& c, const DataTypes::DType dtype) {
            const auto total = size_t{c.M} * c.K;
            if (total > 0) {
                Metal::ComputeCall(width_kernel("nchw_to_mk", dtype)).buffer(dy).buffer(dyT).value(c).run(total);
            }
        }
    }

    void im2col_gpu(const Tensor& x, const Tensor& col, const uint32_t stride, const uint32_t padding, const size_t R, const size_t S) {
        metal::require_gpu({&x, &col});
        const auto s = make_conv2d_shape(shape_of(x), std::vector<size_t>{MetalAccess::dim(x, 1), R, S, size_t{1}}, stride, padding);
        const auto c = bt_conv(s, stride, padding, "im2col");
        const auto dtype = MetalAccess::dtype(x);
        const void* const x_p = MetalAccess::at(x);
        void* const col_p = MetalAccess::at(col);
        metal::submit({&x, &col}, [=] {
            encode_im2col(x_p, col_p, c, dtype);
        });
    }

    void col2im_gpu(const Tensor& col, const Tensor& dx, const uint32_t stride, const uint32_t padding, const size_t R, const size_t S) {
        metal::require_gpu({&col, &dx});
        if (!metal::uniform_float({&col, &dx})) {
            BT_METAL_ON_HOST(col2im_cpu, col, dx, stride, padding, R, S);
            return;
        }
        const auto s = make_conv2d_shape(shape_of(dx), std::vector<size_t>{MetalAccess::dim(dx, 1), R, S, size_t{1}}, stride, padding);
        const auto c = bt_conv(s, stride, padding, "col2im");
        const auto dtype = MetalAccess::dtype(dx);
        const void* const col_p = MetalAccess::at(col);
        void* const dx_p = MetalAccess::at(dx);
        const auto total = MetalAccess::numel(dx);
        metal::submit({&col, &dx}, [=] {
            if (total > 0) {
                Metal::ComputeCall(metal::kernel("col2im", dtype)).buffer(col_p).buffer(dx_p).value(c).run(total);
            }
        });
    }

    void conv2d_gpu(const Tensor& x, const Tensor& weight, const Tensor* bias, const Tensor& out, const uint32_t stride, const uint32_t padding) {
        metal::require_gpu({&x, &weight, &out});
        if (bias != nullptr) {
            metal::require_gpu({bias});
        }
        if (!metal::uniform_float({&x, &weight, &out}) || (bias != nullptr && MetalAccess::dtype(*bias) != MetalAccess::dtype(x))) {
            BT_METAL_ON_HOST(conv2d_cpu, x, weight, bias, out, stride, padding);
            return;
        }
        const auto s = make_conv2d_shape(shape_of(x), shape_of(weight), stride, padding);
        const auto c = bt_conv(s, stride, padding, "conv2d");
        const auto dtype = MetalAccess::dtype(x);
        const auto eb = DataTypes::dtype_bytes(dtype);
        const void* const x_p = MetalAccess::at(x);
        const void* const w_p = MetalAccess::at(weight);
        const void* const b_p = bias != nullptr ? MetalAccess::at(*bias) : nullptr;
        void* const out_p = MetalAccess::at(out);
        const auto work = [=] {
            const auto total_out = size_t{c.M} * c.K;
            if (total_out == 0) {
                return;
            }
            // Released when the worker returns; the queued command buffer keeps them alive.
            metal::Scratch col(size_t{c.M} * c.CRS * eb);
            metal::Scratch gemm(total_out * eb);
            encode_im2col(x_p, col.get(), c, dtype);
            metal::encode_gemm(gemm.get(), col.get(), w_p, c.M, c.CRS, c.K, 1, dtype);
            Metal::ComputeCall(width_kernel("mk_to_nchw", dtype)).buffer(gemm.get()).buffer(out_p).value(c).run(total_out);
            if (b_p != nullptr) {
                Metal::ComputeCall(metal::kernel("bias_add_nchw", dtype)).buffer(out_p).buffer(b_p).value(c).run(total_out);
            }
        };
        if (bias != nullptr) {
            metal::submit({&x, &weight, &out, bias}, work);
        } else {
            metal::submit({&x, &weight, &out}, work);
        }
    }

    void conv2d_g_node_gpu(Node* node, Tensor* output_grad, Tensor** inputs, const size_t n_inputs, const DataTypes::DType grad_dtype) {
        if (n_inputs != 2 && n_inputs != 3) [[unlikely]] {
            throw ErrorHandling::UnReachableCode();
        }
        auto& x = *inputs[0];
        auto& weight = *inputs[1];
        Tensor* const bias = n_inputs == 3 ? inputs[2] : nullptr;

        const auto packed = Intrinsics::detail::bit_cast_memcpy<uint64_t>(node->_scalar);
        const auto stride = static_cast<uint32_t>(packed >> 32);
        const auto padding = static_cast<uint32_t>(packed & 0xFFFFFFFFu);

        const auto x_shape = shape_of(x);
        const auto s = make_conv2d_shape(x_shape, shape_of(weight), stride, padding);
        const auto c = bt_conv(s, stride, padding, "conv2d backward");

        // The caller's worker has drained x, weight, and dy; kernels encoded
        // here are ordered before anything queued after them.
        auto col = Tensor(std::vector<size_t>{s.M, s.CRS}, x.dtype, Device::GPU, false);
        auto dyT = Tensor(std::vector<size_t>{s.M, s.K}, output_grad->dtype, Device::GPU, false);
        encode_im2col(MetalAccess::at(x), MetalAccess::at(col), c, x.dtype);
        encode_nchw_to_mk(MetalAccess::at(*output_grad), MetalAccess::at(dyT), c, output_grad->dtype);

        if (weight.requires_grad) {
            auto colT = Tensor(std::vector<size_t>{s.CRS, s.M}, col.dtype, Device::GPU, false);
            transpose_last2_gpu(col, colT);
            grad_convert_inplace(colT, grad_dtype);
            grad_convert_inplace(dyT, grad_dtype);
            // dW owns its buffer; the GEMM writes it through a non-owning
            // {CRS, K} alias. A reshape view of a local {CRS, K} tensor would
            // be re-homed onto a fresh buffer when that local dies, racing the
            // pool work accumulate_grad queues on the old pointer.
            auto dW = Tensor(std::vector<size_t>{s.C, s.R, s.S, s.K}, grad_dtype, Device::GPU, false);
            {
                Tensor dW2d(std::vector<size_t>{s.CRS, s.K}, grad_dtype, Device::GPU, false);
                dW2d.kill_gpu_data();
                dW2d.data = dW.data;
                dW2d.owns_data = false;
                matmul_gpu(colT, dyT, dW2d);
                dW.give_futures(dW2d.snapshot_pending_tasks());
            }
            if (weight.node != nullptr) {
                grad_probe_hit(dW.dtype);
            }
            weight.accumulate_grad(std::move(dW));
        }

        if (bias != nullptr && bias->requires_grad) {
            grad_convert_inplace(dyT, grad_dtype);
            auto db = Tensor(std::vector<size_t>{s.K}, grad_dtype, Device::GPU, false);
            if (metal::is_float_storage(grad_dtype) && s.K > 0) {
                const void* const src = MetalAccess::at(dyT);
                void* const dst = MetalAccess::at(db);
                metal::submit({&dyT, &db}, [=] {
                    Metal::ComputeCall(metal::kernel("rowsum_mk", grad_dtype)).buffer(src).buffer(dst).value(c.M).value(c.K)
                        .run_groups({c.K, 1, 1}, {256, 1, 1});
                });
            } else {
                BT_METAL_ON_HOST(rowsum_mk_dispatch, dyT, db);
            }
            if (bias->node != nullptr) {
                grad_probe_hit(db.dtype);
            }
            bias->accumulate_grad(std::move(db));
        }

        if (x.requires_grad) {
            auto weight2d = [&] {
                Tensor t(std::vector<size_t>{s.CRS, s.K}, weight.dtype, Device::GPU, false);
                t.kill_gpu_data();
                t.data = weight.data;
                t.offset = weight.offset;
                t.owns_data = false;
                return t;
            }();
            auto weight2dT = Tensor(std::vector<size_t>{s.K, s.CRS}, weight2d.dtype, Device::GPU, false);
            transpose_last2_gpu(weight2d, weight2dT);
            grad_convert_inplace(weight2dT, grad_dtype);
            grad_convert_inplace(dyT, grad_dtype);
            auto dcol = Tensor(std::vector<size_t>{s.M, s.CRS}, grad_dtype, Device::GPU, false);
            matmul_gpu(dyT, weight2dT, dcol);
            Threading::GetCPUThreadPool().HelpWait(dcol.snapshot_pending_tasks());
            auto dx = Tensor(x_shape, grad_dtype, Device::GPU, false);
            col2im_gpu(dcol, dx, stride, padding, s.R, s.S);
            if (x.node != nullptr) {
                grad_probe_hit(dx.dtype);
            }
            x.accumulate_grad(std::move(dx));
        }
    }
}
#endif
