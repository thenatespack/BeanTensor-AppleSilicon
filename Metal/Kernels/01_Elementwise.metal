// Elementwise kernels: tensor (op) tensor with broadcasting, tensor (op)
// scalar, and unary float functions. Arithmetic runs in float and narrows to
// the storage type once, like the CUDA dev_apply_half pathway.

// Op codes match the C++ enums ElementwiseOp / ElementwiseUnaryOp.
constant uint BT_EW_ADD = 0;
constant uint BT_EW_SUB = 1;
constant uint BT_EW_MUL = 2;
constant uint BT_EW_DIV = 3;
// 4 = Pow

// The CPU NaN contract for add/sub/mul/div (ElementwiseKernels.h fp_binop):
// a NaN operand propagates with its quiet bit set, the first operand's
// payload winning when both are NaN, independent of what the hardware does.
inline float bt_quiet_nan(float v) {
    return as_type<float>(as_type<uint>(v) | (1u << 22));
}

// ---------------------------------------------------------------------------
// Exact float32 add/sub/mul/div for subnormal operands and results.
// Apple GPUs flush float32 subnormals to zero in arithmetic (in every math
// mode); the CPU and CUDA backends keep them. Elements that touch the
// subnormal range take this integer path, which rounds to nearest-even
// exactly like IEEE hardware with gradual underflow. All tests are on bits:
// comparisons may flush subnormal operands too.
// ---------------------------------------------------------------------------
constant uint BT_F32_DEFAULT_NAN = 0x7FC00000u; // the ARM64 host's default NaN

inline bool bt_f32_subnormal(uint u) {
    return (u & 0x7F800000u) == 0 && (u & 0x007FFFFFu) != 0;
}

inline bool bt_f32_zero(uint u) {
    return (u << 1) == 0;
}

inline bool bt_f32_inf(uint u) {
    return (u << 1) == 0xFF000000u;
}

// |x| below the smallest normal (subnormal or zero).
inline bool bt_f32_tiny(uint u) {
    return (u & 0x7F800000u) == 0;
}

// Finite nonzero x = (-1)^s * m * 2^e with m normalized to bit 23.
struct BtSoftF32 {
    uint s;
    ulong m;
    int e;
};

inline BtSoftF32 bt_soft_unpack(uint u) {
    BtSoftF32 r;
    r.s = u >> 31;
    const uint ef = (u >> 23) & 0xFFu;
    const uint mf = u & 0x007FFFFFu;
    if (ef == 0) {
        const int sh = int(clz(mf)) - 8;
        r.m = ulong(mf) << sh;
        r.e = -149 - sh;
    } else {
        r.m = ulong(mf | 0x00800000u);
        r.e = int(ef) - 150;
    }
    return r;
}

// Round (-1)^s * (m + sticky fraction) * 2^e, m > 0, to float32 bits (RNE,
// gradual underflow, overflow to infinity).
inline uint bt_soft_round(uint s, ulong m, int e, bool sticky) {
    const int msb = 63 - int(clz(m));
    const int lsb = max(msb + e - 23, -149); // exponent of the result's last mantissa bit
    const int shift = lsb - e;
    ulong q;
    bool round_bit = false;
    if (shift <= 0) {
        q = m << uint(-shift);
    } else if (shift > 63) {
        q = 0;
        sticky = true;
    } else {
        q = m >> uint(shift);
        round_bit = ((m >> uint(shift - 1)) & 1ul) != 0;
        sticky = sticky || (shift > 1 && (m & ((1ul << uint(shift - 1)) - 1ul)) != 0);
    }
    if (round_bit && (sticky || (q & 1ul) != 0)) {
        q += 1;
    }
    // Normal and subnormal share one formula: biased exponent field
    // (lsb + 149) plus q (which carries the hidden bit into the field).
    const long bits = (long(lsb + 149) << 23) + long(q);
    if (bits >= 0x7F800000l) {
        return (s << 31) | 0x7F800000u;
    }
    return (s << 31) | uint(bits);
}

inline uint bt_soft_mul(uint ua, uint ub) {
    const uint s = (ua ^ ub) & 0x80000000u;
    if (bt_f32_inf(ua) || bt_f32_inf(ub)) {
        return (bt_f32_zero(ua) || bt_f32_zero(ub)) ? BT_F32_DEFAULT_NAN : (s | 0x7F800000u);
    }
    if (bt_f32_zero(ua) || bt_f32_zero(ub)) {
        return s;
    }
    const BtSoftF32 a = bt_soft_unpack(ua);
    const BtSoftF32 b = bt_soft_unpack(ub);
    return bt_soft_round(s >> 31, a.m * b.m, a.e + b.e, false);
}

inline uint bt_soft_div(uint ua, uint ub) {
    const uint s = (ua ^ ub) & 0x80000000u;
    if (bt_f32_inf(ua)) {
        return bt_f32_inf(ub) ? BT_F32_DEFAULT_NAN : (s | 0x7F800000u);
    }
    if (bt_f32_inf(ub)) {
        return s;
    }
    if (bt_f32_zero(ub)) {
        return bt_f32_zero(ua) ? BT_F32_DEFAULT_NAN : (s | 0x7F800000u);
    }
    if (bt_f32_zero(ua)) {
        return s;
    }
    const BtSoftF32 a = bt_soft_unpack(ua);
    const BtSoftF32 b = bt_soft_unpack(ub);
    // Both mantissas sit at bit 23; a << 39 leaves a quotient of 38+ bits.
    const ulong n = a.m << 39;
    const ulong q = n / b.m;
    const bool sticky = (n - q * b.m) != 0;
    return bt_soft_round(s >> 31, q, a.e - 39 - b.e, sticky);
}

inline uint bt_soft_add(uint ua, uint ub) {
    if (bt_f32_inf(ua) || bt_f32_inf(ub)) {
        if (bt_f32_inf(ua) && bt_f32_inf(ub) && ((ua ^ ub) & 0x80000000u) != 0) {
            return BT_F32_DEFAULT_NAN;
        }
        return bt_f32_inf(ua) ? ua : ub;
    }
    if (bt_f32_zero(ua) && bt_f32_zero(ub)) {
        return ua & ub; // -0 only when both are -0
    }
    if (bt_f32_zero(ua)) {
        return ub;
    }
    if (bt_f32_zero(ub)) {
        return ua;
    }
    BtSoftF32 a = bt_soft_unpack(ua);
    BtSoftF32 b = bt_soft_unpack(ub);
    if (b.e > a.e || (b.e == a.e && b.m > a.m)) {
        const BtSoftF32 t = a;
        a = b;
        b = t;
    }
    // Widen to bit 61, then align b, jamming the bits shifted out into its LSB.
    const ulong ma = a.m << 38;
    const int d = a.e - b.e;
    ulong mb = b.m << 38;
    if (d > 61) {
        mb = 1;
    } else if (d > 0) {
        const bool lost = (mb & ((1ul << uint(d)) - 1ul)) != 0;
        mb = (mb >> uint(d)) | (lost ? 1ul : 0ul);
    }
    const ulong m = a.s == b.s ? ma + mb : ma - mb;
    if (m == 0) {
        return 0u; // exact cancellation rounds to +0
    }
    return bt_soft_round(a.s, m, a.e - 38, false);
}

// pow for non-NaN operands. The GPU flushes a subnormal operand to zero and
// a result below FLT_MIN to zero; the CPU's std::pow keeps both. Those
// elements are rebuilt from normal-range pieces, the subnormal result
// rounded once by bt_soft_mul, so they agree with the CPU to a couple of ulp.
inline float bt_pow(float a, float b) {
    const uint ua = as_type<uint>(a);
    const uint ub = as_type<uint>(b);
    if (bt_f32_subnormal(ub)) {
        // A subnormal exponent classifies like FLT_MIN of its sign (nonzero,
        // not an integer) and gives 1 for any positive finite base; a
        // subnormal base moved to the normal range keeps that answer.
        const float bn = as_type<float>((ub & 0x80000000u) | 0x00800000u);
        const float an = bt_f32_subnormal(ua) ? as_type<float>(ua | 0x00800000u) : a;
        return precise::pow(an, bn);
    }
    const bool a_sub = bt_f32_subnormal(ua);
    if (!a_sub) {
        const float r = precise::pow(a, b);
        const bool ordinary = !bt_f32_zero(ua) && !bt_f32_inf(ua) && isfinite(b) && !bt_f32_zero(ub) && (ua & 0x7FFFFFFFu) != 0x3F800000u;
        if (!ordinary || !bt_f32_tiny(as_type<uint>(r))) {
            return r;
        }
    } else if (!isfinite(b) || bt_f32_zero(ub)) {
        return precise::pow(a, b); // same answer as for a zero base
    }
    // b is a finite normal, a finite nonzero. Sign first: a negative base
    // needs an integer exponent (else the NaN precise::pow gives), and an
    // odd one makes the result negative.
    const bool neg = (ua & 0x80000000u) != 0;
    bool odd = false;
    if (neg) {
        if (trunc(b) != b) {
            return precise::pow(as_type<float>(ua | 0x00800000u), b);
        }
        odd = fabs(b) < 16777216.0f && (long(b) & 1l) != 0;
    }
    const uint ux = ua & 0x7FFFFFFFu;
    uint mag;
    if (a_sub) {
        // |a| = xn * 2^-64 with xn normal (exact), so
        // |a|^b = xn^b * 2^(-64 b); both factors stay in range whenever the
        // result is finite and nonzero.
        const float xn = as_type<float>(bt_soft_mul(ux, 0x5F800000u));
        mag = bt_soft_mul(as_type<uint>(precise::pow(xn, b)), as_type<uint>(precise::exp2(-64.0f * b)));
    } else {
        // Result below FLT_MIN: its square root is normal; square it once.
        const uint h = as_type<uint>(precise::pow(as_type<float>(ux), 0.5f * b));
        mag = bt_soft_mul(h, h);
    }
    return as_type<float>(odd ? (mag | 0x80000000u) : mag);
}

template<uint Op>
inline float bt_ew_apply(float a, float b) {
    if (Op != 4 && (isnan(a) || isnan(b))) {
        return bt_quiet_nan(isnan(a) ? a : b);
    }
    float r;
    if (Op == BT_EW_ADD) {
        r = a + b;
    } else if (Op == BT_EW_SUB) {
        r = a - b;
    } else if (Op == BT_EW_MUL) {
        r = a * b;
    } else if (Op == BT_EW_DIV) {
        r = a / b;
    } else {
        // GPU pow returns the default NaN; follow the CPU: a NaN operand's
        // payload, quieted (the exponent's when both are NaN), except
        // pow(1, NaN) = 1 and pow(NaN, +-0) = 1. Zero test on bits: a
        // subnormal exponent is not 0.
        if (isnan(b)) {
            return a == 1.0f ? 1.0f : bt_quiet_nan(b);
        }
        if (isnan(a)) {
            return bt_f32_zero(as_type<uint>(b)) ? 1.0f : bt_quiet_nan(a);
        }
        return bt_pow(a, b);
    }
    const uint ua = as_type<uint>(a);
    const uint ub = as_type<uint>(b);
    const bool operands_finite_nonzero = !bt_f32_zero(ua) && !bt_f32_zero(ub) && isfinite(a) && isfinite(b);
    if (bt_f32_subnormal(ua) || bt_f32_subnormal(ub) || (bt_f32_tiny(as_type<uint>(r)) && operands_finite_nonzero)) {
        if (Op == BT_EW_ADD) {
            return as_type<float>(bt_soft_add(ua, ub));
        } else if (Op == BT_EW_SUB) {
            return as_type<float>(bt_soft_add(ua, ub ^ 0x80000000u));
        } else if (Op == BT_EW_MUL) {
            return as_type<float>(bt_soft_mul(ua, ub));
        } else {
            return as_type<float>(bt_soft_div(ua, ub));
        }
    }
    return r;
}

// 0 Exp, 1 Log, 2 Sigmoid, 3 Tanh — same formulas as the CUDA kernels.
template<uint Op>
inline float bt_ew_unary_apply(float v) {
    // GPU transcendentals return the default NaN; the CPU keeps a NaN input's
    // payload: quieted for exp and tanh, unchanged for log, and with the sign
    // flipped for sigmoid (its exp(-v) negates the NaN).
    if (bt_is_nan_bits(v)) {
        if (Op == 1) {
            return v;
        }
        return bt_quiet_nan(Op == 2 ? as_type<float>(as_type<uint>(v) ^ 0x80000000u) : v);
    }
    if (Op == 0) {
        // exp(v) < FLT_MIN would be flushed: square the normal exp(v / 2)
        // once, rounding to the subnormal like the CPU.
        if (v < -87.33654f) { // ln(FLT_MIN)
            const uint h = as_type<uint>(precise::exp(0.5f * v));
            return as_type<float>(bt_soft_mul(h, h));
        }
        return precise::exp(v);
    } else if (Op == 1) {
        // A subnormal input would be flushed to 0 (log -> -inf): rebuild it
        // as m * 2^-149 from the bits (int -> float is exact for m < 2^23).
        const uint u = as_type<uint>(v);
        if ((u & 0x7F800000u) == 0 && (u & 0x007FFFFFu) != 0) {
            if ((u & 0x80000000u) != 0) {
                return precise::log(-1.0f); // the NaN log gives any negative input
            }
            return precise::log(float(u & 0x007FFFFFu)) - 149.0f * M_LN2_F;
        }
        return precise::log(v);
    } else if (Op == 2) {
        const float d = 1.0f + precise::exp(-v);
        if (v < -87.33654f) {
            // 1 / d below FLT_MIN would be flushed.
            return as_type<float>(bt_soft_div(as_type<uint>(1.0f), as_type<uint>(d)));
        }
        return 1.0f / d;
    } else {
        return 1.0f - 2.0f / (precise::exp(2.0f * v) + 1.0f);
    }
}

template<typename S, uint Op>
kernel void bt_ew_binary(device S* out [[buffer(0)]],
                         const device S* a [[buffer(1)]],
                         const device S* b [[buffer(2)]],
                         constant BtBcast& plan [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    ulong ao;
    ulong bo;
    bt_bcast_offsets(plan, i, ao, bo);
    out[i] = bt_narrow<S>(bt_ew_apply<Op>(bt_widen(a[ao]), bt_widen(b[bo])));
}

template<typename S, uint Op>
kernel void bt_ew_scalar(device S* out [[buffer(0)]],
                         const device S* a [[buffer(1)]],
                         constant S& scalar [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    out[i] = bt_narrow<S>(bt_ew_apply<Op>(bt_widen(a[i]), bt_widen(scalar)));
}

template<typename S, uint Op>
kernel void bt_ew_unary(device S* out [[buffer(0)]],
                        const device S* in [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    out[i] = bt_narrow<S>(bt_ew_unary_apply<Op>(bt_widen(in[i])));
}

#define BT_EW_INST(KERNEL, OPNAME, OP) \
    template [[host_name(#KERNEL "_" #OPNAME "_f32")]] kernel decltype(KERNEL<float, OP>) KERNEL<float, OP>; \
    template [[host_name(#KERNEL "_" #OPNAME "_f16")]] kernel decltype(KERNEL<bt_f16, OP>) KERNEL<bt_f16, OP>; \
    template [[host_name(#KERNEL "_" #OPNAME "_bf16")]] kernel decltype(KERNEL<bt_bf16, OP>) KERNEL<bt_bf16, OP>;

#define BT_EW_INST_BINARY(KERNEL) \
    BT_EW_INST(KERNEL, add, 0) BT_EW_INST(KERNEL, sub, 1) BT_EW_INST(KERNEL, mul, 2) \
    BT_EW_INST(KERNEL, div, 3) BT_EW_INST(KERNEL, pow, 4)

BT_EW_INST_BINARY(bt_ew_binary)
BT_EW_INST_BINARY(bt_ew_scalar)
BT_EW_INST(bt_ew_unary, exp, 0)
BT_EW_INST(bt_ew_unary, log, 1)
BT_EW_INST(bt_ew_unary, sigmoid, 2)
BT_EW_INST(bt_ew_unary, tanh, 3)
