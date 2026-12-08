// Batch normalization forward and backward, mirroring
// Math/Normalization/BatchNorm/BatchNormCUDA.cu and
// Math/Autograd/BatchNormG/BatchNormGCUDA.cu: per-channel statistics from one
// 256-thread threadgroup per channel (tree-merged partials; the merge order is
// the backend-defined float reduction order), then elementwise passes. Every
// non-reduction expression follows the pinned order in BatchNormShared.h /
// BatchNormGShared.h. Working precision is float (Float32/Float16/BFloat16).

struct BtBnParams {
    uint inner;     // H*W (1 for rank 2)
    uint channels;
    uint count;     // numel
    float m;        // per-channel element count
    float eps;
    float momentum;
};

constant uint BT_BN_THREADS = 256;

inline uint bt_bn_flat(uint k, uint c, constant BtBnParams& p) {
    return (k / p.inner) * (p.channels * p.inner) + c * p.inner + (k % p.inner);
}

// Tree merge of two per-thread accumulators over the threadgroup.
inline float2 bt_bn_tree(threadgroup float2* s, float2 v, uint tid) {
    s[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = BT_BN_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s[tid] += s[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return s[0];
}

// stats[c] = (mean, invstd) of channel c. With update != 0 the running
// buffers get the pinned three-step blend (train-mode forward).
template<typename S>
kernel void bt_bn_stats(const device S* x [[buffer(0)]],
                        device float2* stats [[buffer(1)]],
                        device S* rm [[buffer(2)]],
                        device S* rv [[buffer(3)]],
                        constant BtBnParams& p [[buffer(4)]],
                        constant uint& update [[buffer(5)]],
                        uint c [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 scratch[BT_BN_THREADS];
    const uint per_channel = p.count / p.channels;
    float2 acc = float2(0.0f);
    for (uint k = tid; k < per_channel; k += BT_BN_THREADS) {
        const float w = bt_widen(x[bt_bn_flat(k, c, p)]);
        acc.x += w;
        acc.y += w * w;
    }
    const float2 total = bt_bn_tree(scratch, acc, tid);
    if (tid == 0) {
        const float mean = total.x / p.m;
        const float var = total.y / p.m - mean * mean;
        stats[c] = float2(mean, 1.0f / precise::sqrt(var + p.eps));
        if (update != 0) {
            const float a_m = bt_widen(rm[c]) * (1.0f - p.momentum);
            const float b_m = mean * p.momentum;
            rm[c] = bt_narrow<S>(a_m + b_m);
            const float a_v = bt_widen(rv[c]) * (1.0f - p.momentum);
            const float b_v = var * p.momentum;
            rv[c] = bt_narrow<S>(a_v + b_v);
        }
    }
}
BT_INSTANTIATE_FLOAT(bt_bn_stats, bn_stats)

// stats[c] from the running buffers (eval mode).
template<typename S>
kernel void bt_bn_eval_stats(const device S* rm [[buffer(0)]],
                             const device S* rv [[buffer(1)]],
                             device float2* stats [[buffer(2)]],
                             constant BtBnParams& p [[buffer(3)]],
                             uint c [[thread_position_in_grid]]) {
    stats[c] = float2(bt_widen(rm[c]), 1.0f / precise::sqrt(bt_widen(rv[c]) + p.eps));
}
BT_INSTANTIATE_FLOAT(bt_bn_eval_stats, bn_eval_stats)

template<typename S>
kernel void bt_bn_normalize(const device S* x [[buffer(0)]],
                            const device S* g [[buffer(1)]],
                            const device S* b [[buffer(2)]],
                            device S* o [[buffer(3)]],
                            const device float2* stats [[buffer(4)]],
                            constant BtBnParams& p [[buffer(5)]],
                            uint i [[thread_position_in_grid]]) {
    const uint c = (i / p.inner) % p.channels;
    const float2 st = stats[c];
    const float x_hat = (bt_widen(x[i]) - st.x) * st.y;
    o[i] = bt_narrow<S>(x_hat * bt_widen(g[c]) + bt_widen(b[c]));
}
BT_INSTANTIATE_FLOAT(bt_bn_normalize, bn_normalize)

// sums[c] = (sum dy, sum dy * x_hat); dgamma / dbeta written when flagged.
template<typename S>
kernel void bt_bn_dysums(const device S* x [[buffer(0)]],
                         const device S* dy [[buffer(1)]],
                         const device float2* stats [[buffer(2)]],
                         device float2* sums [[buffer(3)]],
                         device S* dg [[buffer(4)]],
                         device S* db [[buffer(5)]],
                         constant BtBnParams& p [[buffer(6)]],
                         constant uint& flags [[buffer(7)]], // bit 0: dgamma, bit 1: dbeta
                         uint c [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 scratch[BT_BN_THREADS];
    const uint per_channel = p.count / p.channels;
    const float2 st = stats[c];
    float2 acc = float2(0.0f);
    for (uint k = tid; k < per_channel; k += BT_BN_THREADS) {
        const uint flat = bt_bn_flat(k, c, p);
        const float dyw = bt_widen(dy[flat]);
        const float x_hat = (bt_widen(x[flat]) - st.x) * st.y;
        acc.x += dyw;
        acc.y += dyw * x_hat;
    }
    const float2 total = bt_bn_tree(scratch, acc, tid);
    if (tid == 0) {
        sums[c] = total;
        if ((flags & 1u) != 0) {
            dg[c] = bt_narrow<S>(total.y);
        }
        if ((flags & 2u) != 0) {
            db[c] = bt_narrow<S>(total.x);
        }
    }
}
BT_INSTANTIATE_FLOAT(bt_bn_dysums, bn_dysums)

// dx = (gamma * invstd / m) * (m * dy - sum_dy - x_hat * sum_dyx).
template<typename S>
kernel void bt_bn_train_dx(const device S* x [[buffer(0)]],
                           const device S* dy [[buffer(1)]],
                           const device S* g [[buffer(2)]],
                           const device float2* stats [[buffer(3)]],
                           const device float2* sums [[buffer(4)]],
                           device S* dx [[buffer(5)]],
                           constant BtBnParams& p [[buffer(6)]],
                           uint i [[thread_position_in_grid]]) {
    const uint c = (i / p.inner) % p.channels;
    const float2 st = stats[c];
    const float2 sm = sums[c];
    const float dyw = bt_widen(dy[i]);
    const float x_hat = (bt_widen(x[i]) - st.x) * st.y;
    dx[i] = bt_narrow<S>((bt_widen(g[c]) * st.y / p.m) * (p.m * dyw - sm.x - x_hat * sm.y));
}
BT_INSTANTIATE_FLOAT(bt_bn_train_dx, bn_train_dx)

// dx = (gamma * invstd) * dy (eval mode).
template<typename S>
kernel void bt_bn_eval_dx(const device S* dy [[buffer(0)]],
                          const device S* g [[buffer(1)]],
                          const device float2* stats [[buffer(2)]],
                          device S* dx [[buffer(3)]],
                          constant BtBnParams& p [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
    const uint c = (i / p.inner) % p.channels;
    dx[i] = bt_narrow<S>((bt_widen(g[c]) * stats[c].y) * bt_widen(dy[i]));
}
BT_INSTANTIATE_FLOAT(bt_bn_eval_dx, bn_eval_dx)
