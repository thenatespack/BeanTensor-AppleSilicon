/**
 * @file LossReduceMetal.cpp
 * @author GreenBean
 * @brief Metal entry points for softmax cross-entropy, matmul, reductions, equality, and index_select.
 * @internal
 * Scalar results (loss means, sums) are finished on the GPU from per-row /
 * per-threadgroup float32 partials with a compensated (Neumaier) sum: Apple
 * GPUs have no double, and a host readback would stall the command stream.
 * @endinternal
 * @version 0.1.0
 * @date 2026-12-07
 */
#if defined(USE_METAL)
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

#include "Intrinsics/Native/DTypeConversions.h"
#include "Math/Activations/SoftmaxCE/SoftmaxCE.h"
#include "Math/Autograd/SoftmaxCEG/SoftmaxCEG.h"
#include "Math/Compare/Equal/Equal.h"
#include "Math/LinearAlgebra/MatMul/Matmul.h"
#include "Math/Reductions/Argmax/Argmax.h"
#include "Math/Reductions/Mean/Mean.h"
#include "Math/Reductions/Sum/Sum.h"
#include "Math/Shape/Indexing/Indexing.h"
#include "Metal/MetalOps.h"

namespace BeanTensor::Tensors::detail {
    namespace {
        constexpr size_t kRowThreads = 256;
        constexpr size_t kReduceThreads = 256;
        constexpr size_t kReduceMaxGroups = 1024;

        /**
         * Two kernels, no host round trip: per-threadgroup float partials,
         * then a compensated single-thread total divided by `divisor`.
         * @brief out[0] = sum(in) / divisor, entirely on the GPU.
         */
        void gpu_sum_into(void* const out, const void* const in, const DataTypes::DType dtype,
                          const uint32_t numel, const float32_t divisor) {
            const auto groups = std::max<size_t>(1, std::min<size_t>((numel + kReduceThreads - 1) / kReduceThreads, kReduceMaxGroups));
            metal::Scratch partials(groups * sizeof(float32_t));
            Metal::ComputeCall(metal::kernel("partial_sum", dtype))
                .buffer(partials.get()).buffer(in).value(numel)
                .run_groups({groups, 1, 1}, {kReduceThreads, 1, 1});
            const auto count = static_cast<uint32_t>(groups);
            Metal::ComputeCall(metal::kernel("finalize_sum", dtype))
                .buffer(out).buffer(partials.get()).value(count).value(divisor).run(1);
        }
    }

    void softmax_ce_gpu(const Tensor& t, const Tensor& targets, const Tensor& out) {
        metal::require_gpu({&t, &targets, &out});
        const auto dtype = MetalAccess::dtype(t);
        // Packed Int4x2 targets have no staging path: the CPU code reads them.
        if (!metal::uniform_float({&t, &out}) || MetalAccess::dtype(targets) == DataTypes::DType::Int4x2) {
            BT_METAL_ON_HOST(softmax_ce_cpu, t, targets, out);
            return;
        }
        const auto rows = metal::grid32(MetalAccess::dim(t, 0), "softmax_ce");
        const auto cols = metal::grid32(MetalAccess::dim(t, 1), "softmax_ce");
        const void* const logits_p = MetalAccess::at(t);
        const void* const targets_p = MetalAccess::at(targets);
        const auto t_dtype = MetalAccess::dtype(targets);
        void* const out_p = MetalAccess::at(out);
        const auto name = metal::kernel("softmax_ce_rows", dtype);
        metal::submit({&t, &targets, &out}, [=] {
            const auto idx = metal::stage_indices(targets_p, t_dtype, rows, cols);
            metal::Scratch row_losses(size_t{rows} * sizeof(float32_t));
            Metal::ComputeCall(name).buffer(row_losses.get()).buffer(logits_p).buffer(idx->get()).value(cols)
                .run_groups({rows, 1, 1}, {kRowThreads, 1, 1});
            Metal::ComputeCall(metal::kernel("finalize_sum", dtype))
                .buffer(out_p).buffer(row_losses.get()).value(rows).value(static_cast<float32_t>(rows)).run(1);
        });
    }

    void softmax_ce_g_gpu(const Tensor& dloss_grad, const Tensor& logits, const Tensor& targets, const Tensor& dlogits) {
        metal::require_gpu({&dloss_grad, &logits, &targets, &dlogits});
        const auto dtype = MetalAccess::dtype(logits);
        if (!metal::uniform_float({&dloss_grad, &logits, &dlogits}) || MetalAccess::dtype(targets) == DataTypes::DType::Int4x2) {
            BT_METAL_ON_HOST(softmax_ce_g_cpu, dloss_grad, logits, targets, dlogits);
            return;
        }
        const auto rows = metal::grid32(MetalAccess::dim(logits, 0), "softmax_ce_g");
        const auto cols = metal::grid32(MetalAccess::dim(logits, 1), "softmax_ce_g");
        const void* const logits_p = MetalAccess::at(logits);
        const void* const targets_p = MetalAccess::at(targets);
        const void* const dloss_p = MetalAccess::at(dloss_grad);
        const auto t_dtype = MetalAccess::dtype(targets);
        void* const out_p = MetalAccess::at(dlogits);
        const auto name = metal::kernel("softmax_ce_g", dtype);
        metal::submit({&dloss_grad, &logits, &targets, &dlogits}, [=] {
            const auto idx = metal::stage_indices(targets_p, t_dtype, rows, cols);
            Metal::ComputeCall(name).buffer(out_p).buffer(logits_p).buffer(idx->get()).buffer(dloss_p).value(cols).value(rows)
                .run_groups({rows, 1, 1}, {kRowThreads, 1, 1});
        });
    }

    void matmul_gpu(const Tensor& a, const Tensor& b, const Tensor& out) {
        metal::require_gpu({&a, &b, &out});
        const auto dtype = MetalAccess::dtype(a);
        if (!metal::uniform_float({&a, &b, &out})) {
            BT_METAL_ON_HOST(matmul_cpu, a, b, out);
            return;
        }
        const auto three = MetalAccess::ndim(a) == 3;
        const auto batch = three ? MetalAccess::dim(a, 0) : size_t{1};
        const auto m = metal::grid32(MetalAccess::dim(a, three ? 1 : 0), "matmul");
        const auto k = metal::grid32(MetalAccess::dim(a, three ? 2 : 1), "matmul");
        const auto n = metal::grid32(MetalAccess::dim(b, three ? 2 : 1), "matmul");
        void* const c_p = MetalAccess::at(out);
        const void* const a_p = MetalAccess::at(a);
        const void* const b_p = MetalAccess::at(b);
        metal::submit({&a, &b, &out}, [=] {
            metal::encode_gemm(c_p, a_p, b_p, m, k, n, batch, dtype);
        });
    }

    void sum_gpu(const Tensor& t, const Tensor& out) {
        metal::require_gpu({&t, &out});
        const auto dtype = MetalAccess::dtype(t);
        if (!metal::uniform_float({&t, &out})) {
            BT_METAL_ON_HOST(sum_cpu, t, out);
            return;
        }
        const auto n = metal::grid32(MetalAccess::numel(t), "sum");
        const void* const in_p = MetalAccess::at(t);
        void* const out_p = MetalAccess::at(out);
        metal::submit({&t, &out}, [=] {
            gpu_sum_into(out_p, in_p, dtype, n, 1.0f);
        });
    }

    void mean_gpu(const Tensor& t, const Tensor& out) {
        metal::require_gpu({&t, &out});
        const auto dtype = MetalAccess::dtype(t);
        if (!metal::uniform_float({&t, &out})) {
            BT_METAL_ON_HOST(mean_cpu, t, out);
            return;
        }
        const auto n = metal::grid32(MetalAccess::numel(t), "mean");
        const void* const in_p = MetalAccess::at(t);
        void* const out_p = MetalAccess::at(out);
        metal::submit({&t, &out}, [=] {
            gpu_sum_into(out_p, in_p, dtype, n, static_cast<float32_t>(n));
        });
    }

    void argmax_axis_gpu(const Tensor& t, const Tensor& out, const size_t axis) {
        metal::require_gpu({&t, &out});
        const auto dtype = MetalAccess::dtype(t);
        if (!metal::uniform_float({&t})) {
            BT_METAL_ON_HOST(argmax_axis_cpu, t, out, axis);
            return;
        }
        auto inner = size_t{1};
        for (auto d = axis + 1; d < MetalAccess::ndim(t); ++d) {
            inner *= MetalAccess::dim(t, d);
        }
        const auto axis_len = metal::grid32(MetalAccess::dim(t, axis), "argmax_axis");
        const auto inner32 = metal::grid32(inner, "argmax_axis");
        const auto n = metal::grid32(MetalAccess::numel(out), "argmax_axis");
        void* const out_p = MetalAccess::at(out);
        const void* const in_p = MetalAccess::at(t);
        const auto name = metal::kernel("argmax_axis", dtype);
        metal::submit({&t, &out}, [=] {
            if (axis_len == 0) {
                return;
            }
            Metal::ComputeCall(name).buffer(out_p).buffer(in_p).value(axis_len).value(inner32).run(n);
        });
    }

    void equal_gpu(const Tensor& a, const Tensor& b, const Tensor& out) {
        metal::require_gpu({&a, &b, &out});
        const auto dtype = MetalAccess::dtype(a);
        using DType = DataTypes::DType;
        std::string name;
        if (metal::is_float_storage(dtype)) {
            name = metal::kernel("equal", dtype);
        } else if (dtype == DType::Int8 || dtype == DType::UInt8 || dtype == DType::Int16 || dtype == DType::UInt16 ||
                   dtype == DType::Int32 || dtype == DType::UInt32 || dtype == DType::Int64 || dtype == DType::UInt64) {
            name = "bt_equal_w" + std::to_string(DataTypes::dtype_bytes(dtype));
        } else {
            BT_METAL_ON_HOST(equal_cpu, a, b, out);
            return;
        }
        const auto n = metal::grid32(MetalAccess::numel(a), "equal");
        void* const out_p = MetalAccess::at(out);
        const void* const a_p = MetalAccess::at(a);
        const void* const b_p = MetalAccess::at(b);
        metal::submit({&a, &b, &out}, [=] {
            Metal::ComputeCall(name).buffer(out_p).buffer(a_p).buffer(b_p).run(n);
        });
    }

    void index_select_gpu(const Tensor& t, const Tensor& idx, const Tensor& out, const size_t axis) {
        metal::require_gpu({&t, &idx, &out});
        auto inner = size_t{1};
        for (auto d = axis + 1; d < MetalAccess::ndim(t); ++d) {
            inner *= MetalAccess::dim(t, d);
        }
        const auto extent = MetalAccess::dim(t, axis);
        const auto picks = metal::grid32(MetalAccess::numel(idx), "index_select");
        const auto extent32 = metal::grid32(extent, "index_select");
        const auto inner32 = metal::grid32(inner, "index_select");
        const auto n = metal::grid32(MetalAccess::numel(out), "index_select");
        const auto width = DataTypes::dtype_bytes(MetalAccess::dtype(t));
        void* const out_p = MetalAccess::at(out);
        const void* const src_p = MetalAccess::at(t);
        const void* const idx_p = MetalAccess::at(idx);
        const auto idx_dtype = MetalAccess::dtype(idx);
        const auto name = "bt_index_select_w" + std::to_string(width);
        const auto outer = inner == 0 || extent == 0 ? size_t{0} : MetalAccess::numel(t) / (extent * inner);
        metal::submit({&t, &idx, &out}, [=] {
            if (!Metal::busy(src_p) && !Metal::busy(idx_p) && !Metal::busy(out_p)) {
                // Nothing queued touches these buffers (the usual DataLoader
                // case: a resident dataset and host-built indices). Copy on
                // the host over the shared memory: no kernel, and the output
                // carries no pending GPU work, so consumers that read it on
                // the host (index staging) do not wait.
                const auto row = inner * width;
                const auto copy_rows = [&]<typename I>(const I* ip) {
                    for (size_t j = 0; j < picks; ++j) {
                        const auto sel = indexing_shared::checked_axis_index(ip, j, extent);
                        for (size_t o = 0; o < outer; ++o) {
                            std::memcpy(static_cast<uint8_t*>(out_p) + (o * picks + j) * row,
                                        static_cast<const uint8_t*>(src_p) + (o * extent + sel) * row, row);
                        }
                    }
                };
                using DType = DataTypes::DType;
                switch (idx_dtype) {
                    case DType::Int8: copy_rows(static_cast<const int8_t*>(idx_p)); break;
                    case DType::UInt8: copy_rows(static_cast<const uint8_t*>(idx_p)); break;
                    case DType::Int16: copy_rows(static_cast<const int16_t*>(idx_p)); break;
                    case DType::UInt16: copy_rows(static_cast<const uint16_t*>(idx_p)); break;
                    case DType::Int32: copy_rows(static_cast<const int32_t*>(idx_p)); break;
                    case DType::UInt32: copy_rows(static_cast<const uint32_t*>(idx_p)); break;
                    case DType::Int64: copy_rows(static_cast<const int64_t*>(idx_p)); break;
                    case DType::UInt64: copy_rows(static_cast<const uint64_t*>(idx_p)); break;
                    [[unlikely]] default: throw ErrorHandling::UnReachableCode();
                }
                return;
            }
            const auto staged = metal::stage_indices(idx_p, idx_dtype, picks, extent);
            if (n == 0) {
                return;
            }
            Metal::ComputeCall(name).buffer(out_p).buffer(src_p).buffer(staged->get())
                .value(picks).value(extent32).value(inner32).run(n);
        });
    }
}
#endif
