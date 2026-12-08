// Reductions, comparisons, and index gathers.

// dbias[c] = sum over rows of dy[r, c]  (bias_add backward).
template<typename S>
kernel void bt_colsum(device S* out [[buffer(0)]],
                      const device S* dy [[buffer(1)]],
                      constant uint& rows [[buffer(2)]],
                      constant uint& cols [[buffer(3)]],
                      uint c [[thread_position_in_grid]]) {
    float acc = 0.0f;
    for (uint r = 0; r < rows; ++r) {
        acc += bt_widen(dy[ulong(r) * cols + c]);
    }
    out[c] = bt_narrow<S>(acc);
}
BT_INSTANTIATE_FLOAT(bt_colsum, colsum)

// Per-threadgroup partial sums of a flat range; bt_finalize_sum adds the
// partials with compensation (Apple GPUs have no double).
constant uint BT_REDUCE_THREADS = 256;

template<typename S>
kernel void bt_partial_sum(device float* partials [[buffer(0)]],
                           const device S* in [[buffer(1)]],
                           constant uint& numel [[buffer(2)]],
                           uint g [[threadgroup_position_in_grid]],
                           uint groups [[threadgroups_per_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[BT_REDUCE_THREADS / 32];
    float acc = 0.0f;
    for (uint i = g * BT_REDUCE_THREADS + tid; i < numel; i += groups * BT_REDUCE_THREADS) {
        acc += bt_widen(in[i]);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        scratch[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < BT_REDUCE_THREADS / 32; ++s) {
            total += scratch[s];
        }
        partials[g] = total;
    }
}
BT_INSTANTIATE_FLOAT(bt_partial_sum, partial_sum)

// PyTorch-compatible argmax rule, as on the CPU: NaN beats every number, the
// first NaN wins, and among numbers the strictly larger wins (first max on ties).
// Numbers compare by order key, so subnormals rank correctly.
inline bool bt_argmax_better(float cand, float best) {
    if (bt_is_nan_bits(cand)) {
        return !bt_is_nan_bits(best);
    }
    return !bt_is_nan_bits(best) && bt_order_key(cand) > bt_order_key(best);
}

// out[o] = argmax over axis; element (o, i) lives at
// o / inner * (axis_len * inner) + o % inner + i * inner.
template<typename S>
kernel void bt_argmax_axis(device long* out [[buffer(0)]],
                           const device S* data [[buffer(1)]],
                           constant uint& axis_len [[buffer(2)]],
                           constant uint& inner [[buffer(3)]],
                           uint o [[thread_position_in_grid]]) {
    const ulong base = ulong(o / inner) * (ulong(axis_len) * inner) + o % inner;
    float best = bt_widen(data[base]);
    uint best_i = 0;
    for (uint i = 1; i < axis_len; ++i) {
        const float v = bt_widen(data[base + ulong(i) * inner]);
        if (bt_argmax_better(v, best)) {
            best = v;
            best_i = i;
        }
    }
    out[o] = long(best_i);
}
BT_INSTANTIATE_FLOAT(bt_argmax_axis, argmax_axis)

// out[i] = a[i] == b[i] (IEEE: NaN != NaN, -0 == +0), as a UInt8 mask.
template<typename S>
kernel void bt_equal(device uchar* out [[buffer(0)]],
                     const device S* a [[buffer(1)]],
                     const device S* b [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    // Order keys equal iff the values are equal (-0 == +0), subnormals included.
    const float x = bt_widen(a[i]);
    const float y = bt_widen(b[i]);
    out[i] = !bt_is_nan_bits(x) && !bt_is_nan_bits(y) && bt_order_key(x) == bt_order_key(y) ? 1 : 0;
}
BT_INSTANTIATE_FLOAT(bt_equal, equal)

// Integer equality is bitwise; one kernel per width covers signed and unsigned.
template<typename E>
kernel void bt_equal_bits(device uchar* out [[buffer(0)]],
                          const device E* a [[buffer(1)]],
                          const device E* b [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    out[i] = a[i] == b[i] ? 1 : 0;
}
template [[host_name("bt_equal_w1")]] kernel decltype(bt_equal_bits<uchar>) bt_equal_bits<uchar>;
template [[host_name("bt_equal_w2")]] kernel decltype(bt_equal_bits<ushort>) bt_equal_bits<ushort>;
template [[host_name("bt_equal_w4")]] kernel decltype(bt_equal_bits<uint>) bt_equal_bits<uint>;
template [[host_name("bt_equal_w8")]] kernel decltype(bt_equal_bits<ulong>) bt_equal_bits<ulong>;

// index_select: out[(o * n + j) * inner + i] = src[(o * axis_len + idx[j]) * inner + i].
// Indices are uint, range-checked on the host. Copies by element width, so
// every dtype is covered bit for bit.
template<typename E>
kernel void bt_index_select(device E* out [[buffer(0)]],
                            const device E* src [[buffer(1)]],
                            const device uint* idx [[buffer(2)]],
                            constant uint& n [[buffer(3)]],
                            constant uint& axis_len [[buffer(4)]],
                            constant uint& inner [[buffer(5)]],
                            uint e [[thread_position_in_grid]]) {
    const uint i = e % inner;
    const uint rest = e / inner;
    const uint j = rest % n;
    const uint o = rest / n;
    out[e] = src[(ulong(o) * axis_len + idx[j]) * inner + i];
}
template [[host_name("bt_index_select_w1")]] kernel decltype(bt_index_select<uchar>) bt_index_select<uchar>;
template [[host_name("bt_index_select_w2")]] kernel decltype(bt_index_select<ushort>) bt_index_select<ushort>;
template [[host_name("bt_index_select_w4")]] kernel decltype(bt_index_select<uint>) bt_index_select<uint>;
template [[host_name("bt_index_select_w8")]] kernel decltype(bt_index_select<ulong>) bt_index_select<ulong>;

// out[0] = (sum of partials[0..count)) / divisor, narrowed to S. One thread,
// Neumaier-compensated so the float32 total is as accurate as a double sum
// for the partial counts used here (rows of a batch, <= 1024 threadgroups).
template<typename S>
kernel void bt_finalize_sum(device S* out [[buffer(0)]],
                            const device float* partials [[buffer(1)]],
                            constant uint& count [[buffer(2)]],
                            constant float& divisor [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid != 0) {
        return;
    }
    float sum = 0.0f;
    float comp = 0.0f;
    for (uint i = 0; i < count; ++i) {
        const float v = partials[i];
        const float t = sum + v;
        if (abs(sum) >= abs(v)) {
            comp += (sum - t) + v;
        } else {
            comp += (v - t) + sum;
        }
        sum = t;
    }
    out[0] = bt_narrow<S>((sum + comp) / divisor);
}
BT_INSTANTIATE_FLOAT(bt_finalize_sum, finalize_sum)
