// Row-major batched GEMM: C[b] = A[b] (m x k) * B[b] (k x n), float accumulate.
// Threadgroup = 16 x 16 threads computing a 64 x 64 tile of C; each thread owns
// a 4 x 4 register block. K advances in slabs of BT_GEMM_BK through
// threadgroup memory. Grid: (ceil(n/64), ceil(m/64), batch) threadgroups.

constant uint BT_GEMM_TILE = 64;
constant uint BT_GEMM_BK = 16;

struct BtGemmDims {
    uint m;
    uint k;
    uint n;
};

// One 64 x 64 tile of A (m x k) * B (k x n) over k in [k_begin, k_end):
// acc[i][j] is row row0 + ty*4 + i, column col0 + tx*4 + j.
template<typename S>
inline void bt_gemm_tile(const device S* ab, const device S* bb, constant BtGemmDims& d,
                         uint row0, uint col0, uint k_begin, uint k_end, uint tx, uint ty,
                         threadgroup float (&as)[BT_GEMM_TILE][BT_GEMM_BK + 1],
                         threadgroup float (&bs)[BT_GEMM_BK][BT_GEMM_TILE + 4],
                         thread float (&acc)[4][4]) {
    const uint tid = ty * 16 + tx;
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }
    for (uint k0 = k_begin; k0 < k_end; k0 += BT_GEMM_BK) {
        // A slab: 64 rows x 16 k = 1024 values, 4 per thread.
        for (uint e = tid; e < BT_GEMM_TILE * BT_GEMM_BK; e += 256) {
            const uint r = e / BT_GEMM_BK;
            const uint kk = e - r * BT_GEMM_BK;
            const uint gr = row0 + r;
            const uint gk = k0 + kk;
            as[r][kk] = (gr < d.m && gk < k_end) ? bt_widen(ab[ulong(gr) * d.k + gk]) : 0.0f;
        }
        // B slab: 16 k x 64 cols = 1024 values, 4 per thread.
        for (uint e = tid; e < BT_GEMM_BK * BT_GEMM_TILE; e += 256) {
            const uint kk = e / BT_GEMM_TILE;
            const uint cc = e - kk * BT_GEMM_TILE;
            const uint gk = k0 + kk;
            const uint gc = col0 + cc;
            bs[kk][cc] = (gk < k_end && gc < d.n) ? bt_widen(bb[ulong(gk) * d.n + gc]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BT_GEMM_BK; ++kk) {
            float av[4];
            float bv[4];
            for (uint i = 0; i < 4; ++i) {
                av[i] = as[ty * 4 + i][kk];
                bv[i] = bs[kk][tx * 4 + i];
            }
            for (uint i = 0; i < 4; ++i) {
                for (uint j = 0; j < 4; ++j) {
                    acc[i][j] = fma(av[i], bv[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template<typename S>
kernel void bt_gemm(device S* c [[buffer(0)]],
                    const device S* a [[buffer(1)]],
                    const device S* b [[buffer(2)]],
                    constant BtGemmDims& d [[buffer(3)]],
                    uint3 group [[threadgroup_position_in_grid]],
                    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float as[BT_GEMM_TILE][BT_GEMM_BK + 1];
    threadgroup float bs[BT_GEMM_BK][BT_GEMM_TILE + 4];
    const ulong batch = group.z;
    const uint row0 = group.y * BT_GEMM_TILE;
    const uint col0 = group.x * BT_GEMM_TILE;
    float acc[4][4];
    bt_gemm_tile<S>(a + batch * ulong(d.m) * d.k, b + batch * ulong(d.k) * d.n, d, row0, col0, 0, d.k, lid.x, lid.y, as, bs, acc);
    device S* cb = c + batch * ulong(d.m) * d.n;
    for (uint i = 0; i < 4; ++i) {
        const uint gr = row0 + lid.y * 4 + i;
        if (gr >= d.m) {
            break;
        }
        for (uint j = 0; j < 4; ++j) {
            const uint gc = col0 + lid.x * 4 + j;
            if (gc < d.n) {
                cb[ulong(gr) * d.n + gc] = bt_narrow<S>(acc[i][j]);
            }
        }
    }
}
BT_INSTANTIATE_FLOAT(bt_gemm, gemm)

// Split-K for few output tiles over a long k (e.g. the conv weight gradient,
// {CRS, N*Hout*Wout} x {N*Hout*Wout, K}): grid z = k chunk; each threadgroup
// writes float partials[z][m][n], and bt_gemm_reduce adds the chunks in order.
template<typename S>
kernel void bt_gemm_splitk(device float* partials [[buffer(0)]],
                           const device S* a [[buffer(1)]],
                           const device S* b [[buffer(2)]],
                           constant BtGemmDims& d [[buffer(3)]],
                           constant uint& chunk [[buffer(4)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float as[BT_GEMM_TILE][BT_GEMM_BK + 1];
    threadgroup float bs[BT_GEMM_BK][BT_GEMM_TILE + 4];
    const uint row0 = group.y * BT_GEMM_TILE;
    const uint col0 = group.x * BT_GEMM_TILE;
    const uint k_begin = group.z * chunk;
    const uint k_end = min(d.k, k_begin + chunk);
    float acc[4][4];
    bt_gemm_tile<S>(a, b, d, row0, col0, k_begin, k_end, lid.x, lid.y, as, bs, acc);
    device float* pz = partials + ulong(group.z) * d.m * d.n;
    for (uint i = 0; i < 4; ++i) {
        const uint gr = row0 + lid.y * 4 + i;
        if (gr >= d.m) {
            break;
        }
        for (uint j = 0; j < 4; ++j) {
            const uint gc = col0 + lid.x * 4 + j;
            if (gc < d.n) {
                pz[ulong(gr) * d.n + gc] = acc[i][j];
            }
        }
    }
}
BT_INSTANTIATE_FLOAT(bt_gemm_splitk, gemm_splitk)

template<typename S>
kernel void bt_gemm_reduce(device S* c [[buffer(0)]],
                           const device float* partials [[buffer(1)]],
                           constant uint& mn [[buffer(2)]],
                           constant uint& splits [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    float sum = 0.0f;
    for (uint z = 0; z < splits; ++z) {
        sum += partials[ulong(z) * mn + i];
    }
    c[i] = bt_narrow<S>(sum);
}
BT_INSTANTIATE_FLOAT(bt_gemm_reduce, gemm_reduce)
