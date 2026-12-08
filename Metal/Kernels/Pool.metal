// MaxPool2d forward and backward (non-overlapping windows), mirroring the CPU
// window loops in Math/Spatial/MaxPool2d/MaxPool2dCPU.cpp: first max wins,
// NaN beats every number and the first NaN wins, and the search starts from
// -inf at the window origin, so an all -inf window routes there. Values
// are compared through IEEE-ordered integer keys of the widened float, so
// subnormals order correctly (Apple GPUs may flush them in float compares).

struct BtPool {
    uint N, C, H, W, Hout, Wout, kernel_size, stride;
};

// Flat input index of the window's max (CPU rule), for output element idx.
template<typename S>
inline uint bt_pool_argmax(const device S* in, constant BtPool& p, uint idx) {
    const uint ow = idx % p.Wout;
    const uint oh = (idx / p.Wout) % p.Hout;
    const uint nc = idx / (p.Wout * p.Hout);
    const uint h0 = oh * p.stride;
    const uint w0 = ow * p.stride;
    const ulong base = ulong(nc) * p.H * p.W;
    bool best_nan = false;
    uint best_key = bt_order_key(-INFINITY);
    uint best_h = h0;
    uint best_w = w0;
    for (uint kh = 0; kh < p.kernel_size; ++kh) {
        for (uint kw = 0; kw < p.kernel_size; ++kw) {
            const uint h = h0 + kh;
            const uint w = w0 + kw;
            const float v = bt_widen(in[base + ulong(h) * p.W + w]);
            if (bt_is_nan_bits(v)) {
                if (!best_nan) {
                    best_nan = true;
                    best_h = h;
                    best_w = w;
                }
            } else if (!best_nan && bt_order_key(v) > best_key) {
                best_key = bt_order_key(v);
                best_h = h;
                best_w = w;
            }
        }
    }
    return uint(base) + best_h * p.W + best_w;
}

template<typename S>
kernel void bt_max_pool2d(const device S* in [[buffer(0)]],
                          device S* out [[buffer(1)]],
                          constant BtPool& p [[buffer(2)]],
                          uint idx [[thread_position_in_grid]]) {
    out[idx] = in[bt_pool_argmax(in, p, idx)];
}
BT_INSTANTIATE_FLOAT(bt_max_pool2d, max_pool2d)

// dx starts zeroed; each window adds dy at its argmax (non-overlapping
// windows only; the host falls back to the CPU otherwise).
template<typename S>
kernel void bt_max_pool2d_g(const device S* dy [[buffer(0)]],
                            const device S* x [[buffer(1)]],
                            device S* dx [[buffer(2)]],
                            constant BtPool& p [[buffer(3)]],
                            uint idx [[thread_position_in_grid]]) {
    // Each window's max lies inside the window, and windows do not overlap,
    // so every dx element has at most one writer. dx starts at zero and the
    // CPU accumulates 0 + dy, which maps -0 to +0.
    const uint target = bt_pool_argmax(x, p, idx);
    const float g = bt_widen(dy[idx]);
    dx[target] = (as_type<uint>(g) << 1) == 0 ? bt_narrow<S>(0.0f) : dy[idx];
}
BT_INSTANTIATE_FLOAT(bt_max_pool2d_g, max_pool2d_g)
