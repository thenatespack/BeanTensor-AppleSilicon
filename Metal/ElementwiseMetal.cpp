/**
 * @file ElementwiseMetal.cpp
 * @author GreenBean
 * @brief Metal elementwise entry points: tensor-tensor (broadcast), tensor-scalar, unary.
 * @version 0.1.0
 * @date 2026-12-07
 */
#if defined(USE_METAL)
#include <string>

#include "Math/Elementwise/Elementwise.h"
#include "Math/Elementwise/ElementwiseShared.h"
#include "Metal/MetalOps.h"
#include "Intrinsics/Native/DTypeConversions.h"

namespace BeanTensor::Tensors::detail {
    namespace {
        static_assert(sizeof(ElementwiseBcast) == 152, "BtBcast in Metal/Kernels/00_Common.metal mirrors this layout");

        const char* op_name(const ElementwiseOp op) {
            switch (op) {
                case ElementwiseOp::Add: return "add";
                case ElementwiseOp::Sub: return "sub";
                case ElementwiseOp::Mul: return "mul";
                case ElementwiseOp::Div: return "div";
                case ElementwiseOp::Pow: return "pow";
            }
            throw ErrorHandling::UnReachableCode();
        }

        const char* unary_name(const ElementwiseUnaryOp op) {
            switch (op) {
                case ElementwiseUnaryOp::Exp: return "exp";
                case ElementwiseUnaryOp::Log: return "log";
                case ElementwiseUnaryOp::Sigmoid: return "sigmoid";
                case ElementwiseUnaryOp::Tanh: return "tanh";
            }
            throw ErrorHandling::UnReachableCode();
        }

        std::string ew_kernel(const char* family, const char* op, const DataTypes::DType dtype) {
            return std::string("bt_ew_") + family + "_" + op + "_" + metal::dtype_tag(dtype);
        }
    }

    void elementwise_gpu(const Tensor& a, const Tensor& b, const Tensor& out, const ElementwiseOp op, const ElementwiseBcast& plan) {
        metal::require_gpu({&a, &b, &out});
        const auto dtype = MetalAccess::dtype(a);
        if (!metal::uniform_float({&a, &b, &out})) {
            BT_METAL_ON_HOST(elementwise_cpu, a, b, out, op, plan);
            return;
        }
        const auto n = metal::grid32(plan.out_numel, "elementwise");
        void* const out_p = MetalAccess::at(out);
        const void* const a_p = MetalAccess::at(a);
        const void* const b_p = MetalAccess::at(b);
        const auto name = ew_kernel("binary", op_name(op), dtype);
        metal::submit({&a, &b, &out}, [=] {
            Metal::ComputeCall(name).buffer(out_p).buffer(a_p).buffer(b_p).value(plan).run(n);
        });
    }

    void elementwise_scalar_gpu(const Tensor& a, const float64_t& scalar, const Tensor& out, const ElementwiseOp op) {
        metal::require_gpu({&a, &out});
        const auto dtype = MetalAccess::dtype(a);
        if (!metal::uniform_float({&a, &out})) {
            BT_METAL_ON_HOST(elementwise_scalar_cpu, a, scalar, out, op);
            return;
        }
        const auto n = metal::grid32(MetalAccess::numel(a), "elementwise_scalar");
        void* const out_p = MetalAccess::at(out);
        const void* const a_p = MetalAccess::at(a);
        const auto name = ew_kernel("scalar", op_name(op), dtype);
        // The scalar is narrowed into a's dtype once, on the host, with the
        // same PERMISSIVE contract as the CPU and CUDA paths.
        uint32_t bits = 0;
        uint32_t width = 4;
        switch (dtype) {
            case DataTypes::DType::Float32:
                bits = Intrinsics::detail::bit_cast_memcpy<uint32_t>(elementwise_shared::narrow_scalar<float32_t>(scalar));
                break;
            case DataTypes::DType::Float16:
                bits = Intrinsics::detail::bit_cast_memcpy<uint16_t>(elementwise_shared::narrow_scalar<float16_t>(scalar));
                width = 2;
                break;
            default:
                bits = Intrinsics::detail::bit_cast_memcpy<uint16_t>(elementwise_shared::narrow_scalar<bfloat16_t>(scalar));
                width = 2;
                break;
        }
        metal::submit({&a, &out}, [=] {
            Metal::ComputeCall call(name);
            call.buffer(out_p).buffer(a_p);
            if (width == 4) {
                call.value(bits);
            } else {
                call.value(static_cast<uint16_t>(bits));
            }
            call.run(n);
        });
    }

    void elementwise_unary_gpu(const Tensor& a, const Tensor& out, const ElementwiseUnaryOp op) {
        metal::require_gpu({&a, &out});
        const auto dtype = MetalAccess::dtype(a);
        if (!metal::uniform_float({&a, &out})) {
            BT_METAL_ON_HOST(elementwise_unary_cpu, a, out, op);
            return;
        }
        const auto n = metal::grid32(MetalAccess::numel(a), "elementwise_unary");
        void* const out_p = MetalAccess::at(out);
        const void* const a_p = MetalAccess::at(a);
        const auto name = ew_kernel("unary", unary_name(op), dtype);
        metal::submit({&a, &out}, [=] {
            Metal::ComputeCall(name).buffer(out_p).buffer(a_p).run(n);
        });
    }
}
#endif
