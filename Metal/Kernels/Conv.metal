// Conv2d data movement and reductions (im2col GEMM formulation), mirroring
// Math/Convolution/ConvolutionCudaShared.h. Layouts: x / dx NCHW, col {M, CRS}
// with M = N*Hout*Wout and CRS = C*R*S, GEMM output / dyT {M, K}.

struct BtConv {
    uint N, C, H, W, R, S, K, Hout, Wout, M, CRS, stride, padding;
};

// col[m, (c, r, s)] = x[n, c, ho*stride + r - pad, wo*stride + s - pad], or 0
// in the padding. Copies by element width, so every dtype is covered.
template<typename E>
kernel void bt_im2col(const device E* x [[buffer(0)]],
                      device E* col [[buffer(1)]],
                      constant BtConv& s [[buffer(2)]],
                      uint idx [[thread_position_in_grid]]) {
    const uint m = idx / s.CRS;
    const uint ci = idx % s.CRS;
    const uint n = m / (s.Hout * s.Wout);
    const uint rem = m % (s.Hout * s.Wout);
    const uint ho = rem / s.Wout;
    const uint wo = rem % s.Wout;
    const uint c = ci / (s.R * s.S);
    const uint r = (ci / s.S) % s.R;
    const uint ss = ci % s.S;
    const int ih = int(ho * s.stride + r) - int(s.padding);
    const int iw = int(wo * s.stride + ss) - int(s.padding);
    E v = E(0);
    if (ih >= 0 && ih < int(s.H) && iw >= 0 && iw < int(s.W)) {
        v = x[((ulong(n) * s.C + c) * s.H + uint(ih)) * s.W + uint(iw)];
    }
    col[idx] = v;
}
template [[host_name("bt_im2col_w1")]] kernel decltype(bt_im2col<uchar>) bt_im2col<uchar>;
template [[host_name("bt_im2col_w2")]] kernel decltype(bt_im2col<ushort>) bt_im2col<ushort>;
template [[host_name("bt_im2col_w4")]] kernel decltype(bt_im2col<uint>) bt_im2col<uint>;
template [[host_name("bt_im2col_w8")]] kernel decltype(bt_im2col<ulong>) bt_im2col<ulong>;

// NCHW output index idx = ((n*K + k)*Hout + ho)*Wout + wo  <->  {M, K} index m*K + k.
inline ulong bt_conv_mk_index(constant BtConv& s, uint idx) {
    const uint wo = idx % s.Wout;
    const uint t = idx / s.Wout;
    const uint ho = t % s.Hout;
    const uint t2 = t / s.Hout;
    const uint k = t2 % s.K;
    const uint n = t2 / s.K;
    const ulong m = (ulong(n) * s.Hout + ho) * s.Wout + wo;
    return m * s.K + k;
}

template<typename E>
kernel void bt_mk_to_nchw(const device E* src [[buffer(0)]],
                          device E* out [[buffer(1)]],
                          constant BtConv& s [[buffer(2)]],
                          uint idx [[thread_position_in_grid]]) {
    out[idx] = src[bt_conv_mk_index(s, idx)];
}
template [[host_name("bt_mk_to_nchw_w1")]] kernel decltype(bt_mk_to_nchw<uchar>) bt_mk_to_nchw<uchar>;
template [[host_name("bt_mk_to_nchw_w2")]] kernel decltype(bt_mk_to_nchw<ushort>) bt_mk_to_nchw<ushort>;
template [[host_name("bt_mk_to_nchw_w4")]] kernel decltype(bt_mk_to_nchw<uint>) bt_mk_to_nchw<uint>;
template [[host_name("bt_mk_to_nchw_w8")]] kernel decltype(bt_mk_to_nchw<ulong>) bt_mk_to_nchw<ulong>;

template<typename E>
kernel void bt_nchw_to_mk(const device E* dy [[buffer(0)]],
                          device E* dyT [[buffer(1)]],
                          constant BtConv& s [[buffer(2)]],
                          uint idx [[thread_position_in_grid]]) {
    dyT[bt_conv_mk_index(s, idx)] = dy[idx];
}
template [[host_name("bt_nchw_to_mk_w1")]] kernel decltype(bt_nchw_to_mk<uchar>) bt_nchw_to_mk<uchar>;
template [[host_name("bt_nchw_to_mk_w2")]] kernel decltype(bt_nchw_to_mk<ushort>) bt_nchw_to_mk<ushort>;
template [[host_name("bt_nchw_to_mk_w4")]] kernel decltype(bt_nchw_to_mk<uint>) bt_nchw_to_mk<uint>;
template [[host_name("bt_nchw_to_mk_w8")]] kernel decltype(bt_nchw_to_mk<ulong>) bt_nchw_to_mk<ulong>;

// out[n, k, ho, wo] += bias[k].
template<typename S>
kernel void bt_bias_add_nchw(device S* out [[buffer(0)]],
                             const device S* bias [[buffer(1)]],
                             constant BtConv& s [[buffer(2)]],
                             uint idx [[thread_position_in_grid]]) {
    const uint k = (idx / (s.Hout * s.Wout)) % s.K;
    out[idx] = bt_narrow<S>(bt_ew_apply<BT_EW_ADD>(bt_widen(out[idx]), bt_widen(bias[k])));
}
BT_INSTANTIATE_FLOAT(bt_bias_add_nchw, bias_add_nchw)

// dx[n, c, h, w] = sum of the col entries im2col copied from (n, c, h, w);
// accumulated in float (the CPU widens half kinds to float too).
template<typename S>
kernel void bt_col2im(const device S* col [[buffer(0)]],
                      device S* dx [[buffer(1)]],
                      constant BtConv& s [[buffer(2)]],
                      uint idx [[thread_position_in_grid]]) {
    const uint w = idx % s.W;
    const uint t = idx / s.W;
    const uint h = t % s.H;
    const uint t2 = t / s.H;
    const uint c = t2 % s.C;
    const uint n = t2 / s.C;
    float acc = 0.0f;
    for (uint r = 0; r < s.R; ++r) {
        const int ho_num = int(h) + int(s.padding) - int(r);
        if (ho_num < 0 || ho_num % int(s.stride) != 0) {
            continue;
        }
        const uint ho = uint(ho_num) / s.stride;
        if (ho >= s.Hout) {
            continue;
        }
        for (uint ss = 0; ss < s.S; ++ss) {
            const int wo_num = int(w) + int(s.padding) - int(ss);
            if (wo_num < 0 || wo_num % int(s.stride) != 0) {
                continue;
            }
            const uint wo = uint(wo_num) / s.stride;
            if (wo >= s.Wout) {
                continue;
            }
            const ulong m = (ulong(n) * s.Hout + ho) * s.Wout + wo;
            acc += bt_widen(col[m * s.CRS + (c * s.R + r) * s.S + ss]);
        }
    }
    dx[idx] = bt_narrow<S>(acc);
}
BT_INSTANTIATE_FLOAT(bt_col2im, col2im)

// out[k] = sum over m of src[m, k] (conv bias gradient): one 256-thread
// threadgroup per column, float partials merged by a tree (M is N*Hout*Wout,
// far too long for one thread). The merge order is the backend-defined float
// reduction order, as for every GPU sum.
constant uint BT_ROWSUM_THREADS = 256;

template<typename S>
kernel void bt_rowsum_mk(const device S* src [[buffer(0)]],
                         device S* out [[buffer(1)]],
                         constant uint& M [[buffer(2)]],
                         constant uint& K [[buffer(3)]],
                         uint k [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[BT_ROWSUM_THREADS];
    float acc = 0.0f;
    for (uint m = tid; m < M; m += BT_ROWSUM_THREADS) {
        acc += bt_widen(src[ulong(m) * K + k]);
    }
    scratch[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = BT_ROWSUM_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            scratch[tid] += scratch[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out[k] = bt_narrow<S>(scratch[0]);
    }
}
BT_INSTANTIATE_FLOAT(bt_rowsum_mk, rowsum_mk)
