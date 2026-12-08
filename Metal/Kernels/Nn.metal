// Activations, bias, gradient accumulation, optimizers, and layout kernels.
// Formulas follow the CUDA kernels; half types compute in float.

template<typename S>
kernel void bt_relu(device S* out [[buffer(0)]],
                    const device S* in [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    const float x = bt_widen(in[i]);
    // NaN propagates: NaN < 0 is false. Bit test: x < 0 flushes subnormals.
    // Widen -> narrow like the CPU (identity for f32/f16; BFloat16 narrowing
    // follows the CPU's, subnormals included).
    out[i] = bt_narrow<S>(bt_is_negative_bits(x) ? 0.0f : x);
}
BT_INSTANTIATE_FLOAT(bt_relu, relu)

template<typename S>
kernel void bt_relu_g(device S* dx [[buffer(0)]],
                      const device S* x [[buffer(1)]],
                      const device S* dy [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    dx[i] = bt_is_positive_bits(bt_widen(x[i])) ? dy[i] : bt_narrow<S>(0.0f);
}
BT_INSTANTIATE_FLOAT(bt_relu_g, relu_g)

// out[r, c] = in[r, c] + bias[c]
template<typename S>
kernel void bt_bias_add(device S* out [[buffer(0)]],
                        const device S* in [[buffer(1)]],
                        const device S* bias [[buffer(2)]],
                        constant uint& cols [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    // The CPU-exact add (subnormals, NaN payloads) from 01_Elementwise.metal.
    out[i] = bt_narrow<S>(bt_ew_apply<BT_EW_ADD>(bt_widen(in[i]), bt_widen(bias[i % cols])));
}
BT_INSTANTIATE_FLOAT(bt_bias_add, bias_add)

// w += d
template<typename S>
kernel void bt_grad_acc(device S* w [[buffer(0)]],
                        const device S* d [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    w[i] = bt_narrow<S>(bt_widen(w[i]) + bt_widen(d[i]));
}
BT_INSTANTIATE_FLOAT(bt_grad_acc, grad_acc)

// w = fma(-lr, g, w)
template<typename S>
kernel void bt_sgd(device S* w [[buffer(0)]],
                   const device S* g [[buffer(1)]],
                   constant float& neg_lr [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    w[i] = bt_narrow<S>(fma(neg_lr, bt_widen(g[i]), bt_widen(w[i])));
}
BT_INSTANTIATE_FLOAT(bt_sgd, sgd)

struct BtAdamParams {
    float neg_lr;
    float beta1;
    float beta2;
    float one_minus_beta1;
    float one_minus_beta2;
    float beta1_corr;
    float beta2_corr;
    float epsilon;
};

template<typename S>
kernel void bt_adam(device S* w [[buffer(0)]],
                    device S* m [[buffer(1)]],
                    device S* v [[buffer(2)]],
                    const device S* g [[buffer(3)]],
                    constant BtAdamParams& p [[buffer(4)]],
                    uint i [[thread_position_in_grid]]) {
    const float gi = bt_widen(g[i]);
    const float mm = fma(p.beta1, bt_widen(m[i]), p.one_minus_beta1 * gi);
    const float vv = fma(p.beta2, bt_widen(v[i]), p.one_minus_beta2 * gi * gi);
    m[i] = bt_narrow<S>(mm);
    v[i] = bt_narrow<S>(vv);
    const float step = (mm / p.beta1_corr) / (precise::sqrt(vv / p.beta2_corr) + p.epsilon);
    w[i] = bt_narrow<S>(fma(p.neg_lr, step, bt_widen(w[i])));
}
BT_INSTANTIATE_FLOAT(bt_adam, adam)

// Swap the last two axes: in [batch, rows, cols] -> out [batch, cols, rows].
// Element type by width only, so every dtype (float64 included) is covered.
template<typename E>
kernel void bt_transpose_last2(device E* out [[buffer(0)]],
                               const device E* in [[buffer(1)]],
                               constant uint& rows [[buffer(2)]],
                               constant uint& cols [[buffer(3)]],
                               uint idx [[thread_position_in_grid]]) {
    const uint slab = rows * cols;
    const uint batch = idx / slab;
    const uint rem = idx - batch * slab;
    const uint i = rem / cols;
    const uint j = rem - i * cols;
    out[batch * slab + j * rows + i] = in[idx];
}
template [[host_name("bt_transpose_last2_w1")]] kernel decltype(bt_transpose_last2<uchar>) bt_transpose_last2<uchar>;
template [[host_name("bt_transpose_last2_w2")]] kernel decltype(bt_transpose_last2<ushort>) bt_transpose_last2<ushort>;
template [[host_name("bt_transpose_last2_w4")]] kernel decltype(bt_transpose_last2<uint>) bt_transpose_last2<uint>;
template [[host_name("bt_transpose_last2_w8")]] kernel decltype(bt_transpose_last2<ulong>) bt_transpose_last2<ulong>;
