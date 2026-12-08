// Shared helpers for every BeanTensor Metal kernel. The Metal/Kernels/*.metal
// files are concatenated in name order into one library, so this file (00_)
// comes first and everything below is visible to the rest; 01_Elementwise
// follows, so its CPU-exact arithmetic (bt_ew_apply) is visible to the other
// kernel files too.
//
// Storage types: float (Float32), bt_f16 (Float16), bt_bf16 (BFloat16). Half
// types are stored as raw bits and widened to float for arithmetic; narrowing
// mirrors the CPU unaccel pathway (Intrinsics/Native/DTypeConversions.h) bit
// for bit, exactly like the CUDA dev_narrow_* twins, so GPU results match the
// CPU dispatcher's.
#include <metal_stdlib>
using namespace metal;

struct bt_f16 { ushort bits; };
struct bt_bf16 { ushort bits; };

// FP16 finite extremes (DataTypes::detail::FP16_MAX / FP16_MIN).
constant float BT_FP16_MAX = 65504.0f;
constant float BT_FP16_MIN = -65504.0f;

inline float bt_widen(float v) { return v; }
inline float bt_widen(bt_f16 v) {
    // The hardware half -> float conversion canonicalizes NaNs; build a NaN's
    // float bits directly so its sign and payload survive, quieted, as the
    // CPU widen does.
    if ((v.bits & 0x7C00u) == 0x7C00u && (v.bits & 0x03FFu) != 0u) {
        return as_type<float>((uint(v.bits & 0x8000u) << 16) | 0x7FC00000u | (uint(v.bits & 0x03FFu) << 13));
    }
    return float(as_type<half>(v.bits));
}
inline float bt_widen(bt_bf16 v) { return as_type<float>(uint(v.bits) << 16); }

// Apple GPUs flush float32 subnormals in float compares (in every math mode),
// so ordering and sign tests that must match the CPU on subnormals go through
// the bits.
inline bool bt_is_nan_bits(float v) {
    return (as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u;
}
// v < 0 (IEEE): a negative sign on a nonzero, non-NaN value.
inline bool bt_is_negative_bits(float v) {
    const uint u = as_type<uint>(v);
    return (u & 0x80000000u) != 0 && (u << 1) != 0 && !bt_is_nan_bits(v);
}
// v > 0 (IEEE).
inline bool bt_is_positive_bits(float v) {
    const uint u = as_type<uint>(v);
    return (u & 0x80000000u) == 0 && u != 0 && !bt_is_nan_bits(v);
}
// Monotonic key: a > b (IEEE, -0 == +0) iff key(a) > key(b), for non-NaN a, b.
inline uint bt_order_key(float v) {
    uint u = as_type<uint>(v);
    if ((u << 1) == 0) {
        u = 0; // -0 == +0
    }
    return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

inline bt_bf16 bt_narrow_bf16(float f) {
    const uint to_bits = as_type<uint>(f);
    const uint exponent_mask = 0x7F800000u;
    if ((to_bits & exponent_mask) == exponent_mask) {
        ushort truncated = ushort(to_bits >> 16);
        if ((to_bits & 0x007FFFFFu) != 0u) {
            truncated = ushort(truncated | 0x0040u);
        }
        return bt_bf16{truncated};
    }
    if ((to_bits & exponent_mask) == 0u) {
        return bt_bf16{ushort((to_bits & 0x80000000u) >> 16)};
    }
    uint rounded = to_bits;
    rounded += 0x7FFFu + ((rounded >> 16) & 1u);
    rounded >>= 16;
    return bt_bf16{ushort(rounded)};
}

inline bt_f16 bt_narrow_f16(float val) {
    const uint to_bits = as_type<uint>(val);
    ushort converted = ushort((to_bits & 0x80000000u) >> 16);
    const uint mantissa_mask = to_bits & 0x007FFFFFu;
    const uint exponent_mask = to_bits & 0x7F800000u;
    if (mantissa_mask != 0u && exponent_mask == 0x7F800000u) {
        return bt_f16{ushort(converted | 0x7C00u | 0x0200u | (mantissa_mask >> 13))};
    }
    if (mantissa_mask == 0u && exponent_mask == 0x7F800000u) {
        return bt_f16{ushort(converted | 0x7C00u)};
    }
    if (val > BT_FP16_MAX) {
        return bt_f16{ushort(converted | 0x7BFFu)};
    }
    if (val < BT_FP16_MIN) {
        return bt_f16{ushort(converted | 0xFBFFu)};
    }
    const uint exp_field = (to_bits >> 23) & 0xFFu;
    if (exp_field < 113u) {
        const uint mant24 = (to_bits & 0x007FFFFFu) | 0x00800000u;
        const uint shift = 126u - exp_field;
        if (shift <= 25u) {
            const uint halfway = 1u << (shift - 1u);
            converted = ushort(converted | ((mant24 + halfway - 1u + ((mant24 >> shift) & 1u)) >> shift));
        }
        return bt_f16{converted};
    }
    uint rounded = to_bits;
    rounded += 0xFFFu + ((rounded >> 13) & 1u);
    const uint exponent = ((rounded >> 23) & 0xFFu) - 112u;
    return bt_f16{ushort(converted | (exponent << 10) | ((rounded & 0x007FFFFFu) >> 13))};
}

// bt_narrow<S>(float): float -> storage type S.
template<typename S> inline S bt_narrow(float f);
template<> inline float bt_narrow<float>(float f) { return f; }
template<> inline bt_f16 bt_narrow<bt_f16>(float f) { return bt_narrow_f16(f); }
template<> inline bt_bf16 bt_narrow<bt_bf16>(float f) { return bt_narrow_bf16(f); }

// Mirror of the C++ ElementwiseBcast (Math/Elementwise/Elementwise.h): element
// strides of each operand in output coordinates (0 on broadcast dims).
struct BtBcast {
    ulong out_shape[4];
    ulong out_strides[4];
    ulong a_strides[4];
    ulong b_strides[4];
    ulong out_numel;
    ulong out_ndim;
    bool exact;
};

inline void bt_bcast_offsets(constant BtBcast& plan, ulong i, thread ulong& ao, thread ulong& bo) {
    if (plan.exact) {
        ao = i;
        bo = i;
        return;
    }
    ao = 0;
    bo = 0;
    ulong rem = i;
    for (ulong d = 0; d < plan.out_ndim; ++d) {
        const ulong coord = rem / plan.out_strides[d];
        rem -= coord * plan.out_strides[d];
        ao += coord * plan.a_strides[d];
        bo += coord * plan.b_strides[d];
    }
}

// Instantiate a template kernel KERNEL for all three float storage types as
// "bt_<NAME>_f32", "bt_<NAME>_f16", "bt_<NAME>_bf16".
#define BT_INSTANTIATE_FLOAT(KERNEL, NAME) \
    template [[host_name("bt_" #NAME "_f32")]] kernel decltype(KERNEL<float>) KERNEL<float>; \
    template [[host_name("bt_" #NAME "_f16")]] kernel decltype(KERNEL<bt_f16>) KERNEL<bt_f16>; \
    template [[host_name("bt_" #NAME "_bf16")]] kernel decltype(KERNEL<bt_bf16>) KERNEL<bt_bf16>;
