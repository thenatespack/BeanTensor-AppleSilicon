// Softmax cross-entropy, one threadgroup (BT_ROW_THREADS) per row.
// Targets arrive as uint class indices already range-checked on the host.

constant uint BT_ROW_THREADS = 256;

// Reduce v across the threadgroup (max or sum); every thread gets the result.
inline float bt_tg_max(float v, threadgroup float* scratch, uint tid, uint lane, uint sg) {
    v = simd_max(v);
    if (lane == 0) {
        scratch[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = scratch[0];
    for (uint s = 1; s < BT_ROW_THREADS / 32; ++s) {
        r = max(r, scratch[s]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

inline float bt_tg_sum(float v, threadgroup float* scratch, uint tid, uint lane, uint sg) {
    v = simd_sum(v);
    if (lane == 0) {
        scratch[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    for (uint s = 0; s < BT_ROW_THREADS / 32; ++s) {
        r += scratch[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// row_losses[r] = max + log(sum(exp(x - max))) - x[target]
template<typename S>
kernel void bt_softmax_ce_rows(device float* row_losses [[buffer(0)]],
                               const device S* logits [[buffer(1)]],
                               const device uint* targets [[buffer(2)]],
                               constant uint& cols [[buffer(3)]],
                               uint r [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[BT_ROW_THREADS / 32];
    const device S* row = logits + ulong(r) * cols;
    float m = -INFINITY;
    for (uint j = tid; j < cols; j += BT_ROW_THREADS) {
        m = max(m, bt_widen(row[j]));
    }
    m = bt_tg_max(m, scratch, tid, lane, sg);
    float s = 0.0f;
    for (uint j = tid; j < cols; j += BT_ROW_THREADS) {
        s += precise::exp(bt_widen(row[j]) - m);
    }
    s = bt_tg_sum(s, scratch, tid, lane, sg);
    if (tid == 0) {
        row_losses[r] = m + precise::log(s) - bt_widen(row[targets[r]]);
    }
}
BT_INSTANTIATE_FLOAT(bt_softmax_ce_rows, softmax_ce_rows)

// dlogits[r, j] = softmax(x)[j] * dloss / rows for j != target; the target
// entry is minus the sum of the others, so every row sums to exactly zero
// (same construction as the CUDA kernel).
template<typename S>
kernel void bt_softmax_ce_g(device S* dlogits [[buffer(0)]],
                            const device S* logits [[buffer(1)]],
                            const device uint* targets [[buffer(2)]],
                            const device S* dloss [[buffer(3)]],
                            constant uint& cols [[buffer(4)]],
                            constant uint& rows [[buffer(5)]],
                            uint r [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[BT_ROW_THREADS / 32];
    const device S* row = logits + ulong(r) * cols;
    device S* out_row = dlogits + ulong(r) * cols;
    float m = -INFINITY;
    for (uint j = tid; j < cols; j += BT_ROW_THREADS) {
        m = max(m, bt_widen(row[j]));
    }
    m = bt_tg_max(m, scratch, tid, lane, sg);
    float total = 0.0f;
    for (uint j = tid; j < cols; j += BT_ROW_THREADS) {
        total += precise::exp(bt_widen(row[j]) - m);
    }
    total = bt_tg_sum(total, scratch, tid, lane, sg);
    const uint target = targets[r];
    const float scaled = bt_widen(dloss[0]) / float(rows);
    float partial = 0.0f;
    for (uint j = tid; j < cols; j += BT_ROW_THREADS) {
        if (j != target) {
            partial += (precise::exp(bt_widen(row[j]) - m) / total) * scaled;
        }
    }
    const float non_target = bt_tg_sum(partial, scratch, tid, lane, sg);
    for (uint j = tid; j < cols; j += BT_ROW_THREADS) {
        const float g = j == target ? -non_target : (precise::exp(bt_widen(row[j]) - m) / total) * scaled;
        out_row[j] = bt_narrow<S>(g);
    }
}
BT_INSTANTIATE_FLOAT(bt_softmax_ce_g, softmax_ce_g)
