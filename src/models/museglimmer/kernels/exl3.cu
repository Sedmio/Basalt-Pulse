// Dense EXL3. In memory, one output pair spans all its input tiles. The original FP16 scales follow the trellis.
#include "basalt/models/museglimmer/exl3.hpp"
#include "basalt/throw.hpp"
#include "../../../kernels/cuda/exl3_codes.cuh"
#include "../../../kernels/cuda/stq_pair_common.cuh"
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <mutex>
#include <vector>

namespace basalt::models::museglimmer {
namespace {
namespace bk = basalt::kernels;
namespace sq = basalt::kernels::stq_detail;

template<class Input>
__global__ void input_rows(const Input* x, const half* suh, half* scratch, int k) {
    __shared__ float sm[128];
    const int i = threadIdx.x, col = blockIdx.x * 128 + i, at = blockIdx.y * k + col;
    // Each MMA input operand spans eight features of eight tokens. Make the 32 lane loads contiguous.
    const int packed = (col / 16 * gridDim.y + blockIdx.y) * 16 + sq::frag_pos(i & 15);
    scratch[packed] = __float2half_rn(bk::fwht128(float(x[at]) * __half2float(suh[col]), sm, i));
}

__device__ __forceinline__ uint32_t values(uint32_t s0, uint32_t s1) {
    // The byte sums are the mantissas of 1024 + sum in half precision.
    const auto a = __dp4a(s0 * bk::cpu::kExl3Mul1, 0x01010101u, 0x6400u);
    const auto b = __dp4a(s1 * bk::cpu::kExl3Mul1, 0x01010101u, 0x6400u);
    const uint32_t v = __byte_perm(a, b, 0x5410);
    uint32_t h;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(h) : "r"(v), "r"(0x1eee1eeeu), "r"(0xc931c931u));
    return h;
}

__device__ __forceinline__ uint32_t extract16(uint32_t v, int shift) {
    if (shift < 8) return (v >> shift) & 0xffffu;
    return __byte_perm(v >> (shift - 8), 0, 0x4421);
}

// Each warp sees the original sequence of input tiles j = warp, warp + 4, ...
// The separate weight layout makes that sequence contiguous. Issue the next
// copy into alternate shared storage while the current one is being decoded.
template<int K2>
__device__ __forceinline__ void decode_states(const uint32_t* tile, int lane, uint32_t (&state)[8]) {
    constexpr int words = 4 * K2;
    if constexpr (K2 <= 4) {
        constexpr int length = bk::step_end(K2, 7);
        const int hi = ((lane + 1) * length - 1) >> 5;
        const int lo = hi ? hi - 1 : words - 1;
        const auto v = __funnelshift_r(tile[hi], tile[lo], (hi + 1) * 32 - (lane + 1) * length);
#pragma unroll
        for (int i = 0; i < 8; ++i) state[i] = extract16(v, length - bk::step_end(K2, i));
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int pos = bk::step_end(K2, 8 * lane + 4 * g + 3);
            const int hi = (pos - 1) >> 5;
            const auto v = __funnelshift_r(tile[hi], tile[hi ? hi - 1 : words - 1], (hi + 1) * 32 - pos);
#pragma unroll
            for (int i = g * 4; i < g * 4 + 4; ++i)
                state[i] = extract16(v, bk::step_end(K2, 4 * g + 3) - bk::step_end(K2, i));
        }
    }
}

template<int K2>
__device__ __forceinline__ void unpack(const uint32_t* tile, int lane, uint32_t (&a)[4]) {
    uint32_t state[8];
    decode_states<K2>(tile, lane, state);
    a[0] = values(state[0], state[1]);
    a[1] = values(state[4], state[5]);
    a[2] = values(state[2], state[3]);
    a[3] = values(state[6], state[7]);
}

// A block decodes a single rate. All specializations reuse the same
// double buffer, then overlay the four warp partials for reduction.
template<int Words>
union __align__(16) DenseCache {
    uint32_t slab[4][2][Words];
    float part[4][2][4][32];
};
static_assert(sizeof(DenseCache<128>) == 4096);

template<int K2, int Groups, int Tiles, int Words>
__device__ __forceinline__ void dense_block(DenseCache<Words>& cache, int block, const uint32_t* w, const uint2* x,
                                            float* y, float* tail, int ld, int tokens, int k, int rows, int padded,
                                            int origin = 0, int start_tile = 0, int end_tile = -1, int tok_base = -1) {
    constexpr int warps = 4, tile_words = 4 * K2, tiles = Tiles;
    static_assert(tiles * tile_words * 2 <= Words && Words <= 256);
    auto& slab = cache.slab;
    auto& part = cache.part;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tbase = tok_base >= 0 ? tok_base : Groups * 8 * int(blockIdx.y);
    const int tok = tbase + (lane >> 2);
    const int count = k / (16 * warps);
    const int stop = end_tile >= 0 ? end_tile : count;
    const auto* base = reinterpret_cast<const uint4*>(w) + (size_t(block - origin) * warps + warp) * count * 2 * K2;
    const auto fetch = [&](int slot, int j) {
        auto* dst = reinterpret_cast<uint4*>(slab[warp][slot]);
        constexpr int vecs = tiles * 2 * K2;
#pragma unroll
        for (int l = lane; l < vecs; l += 32)
            sq::cp_async_cg_16(dst + l, base + j * 2 * K2 + l);
    };

    fetch(0, start_tile);
    sq::cp_async_commit();
    float v[Groups][2][4] = {};
    int slot = 0;
#pragma unroll 1
    for (int start = start_tile; start < stop; start += tiles) {
        if (start + tiles < stop) fetch(slot ^ 1, start + tiles);
        // An empty final group lets the same wait retire the preceding loads.
        sq::cp_async_commit();
        sq::cp_async_wait<1>();
        __syncwarp();
#pragma unroll
        for (int i = 0; i < tiles; ++i) {
            const int j = (start + i) * warps + warp;
            uint2 xin[Groups];
#pragma unroll
            for (int h = 0; h < Groups; ++h) {
                const int idx = min(tok + 8 * h, tokens - 1);
                xin[h] = __ldg(x + (j * tokens + idx) * 4 + (lane & 3));
            }
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                uint32_t a[4];
                unpack<K2>(slab[warp][slot] + (i * 2 + z) * tile_words, lane, a);
#pragma unroll
                for (int h = 0; h < Groups; ++h) sq::mma16816(v[h][z], a, xin[h].x, xin[h].y);
            }
        }
        __syncwarp();
        slot ^= 1;
    }
    sq::cp_async_wait<0>();
    // All copies have retired. Reuse their space for one reduction at a
    // time, keeping the same pairwise FP32 summation order for every width.
#pragma unroll
    for (int h = 0; h < Groups; ++h) {
        __syncthreads();
#pragma unroll
        for (int z = 0; z < 2; ++z)
#pragma unroll
            for (int j = 0; j < 4; ++j) part[warp][z][j][lane] = v[h][z][j];
        __syncthreads();
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            const int row = tbase + 8 * h + 2 * (lane & 3) + (warp & 1);
            if (row >= tokens) continue;
            const int n = 32 * block + 16 * z + (lane >> 2) + (warp / 2) * 8;
            const float total = (part[0][z][warp][lane] + part[1][z][warp][lane]) +
                                (part[2][z][warp][lane] + part[3][z][warp][lane]);
            if (n < rows) y[row * ld + n] = total;
            else tail[row * (padded - rows) + n - rows] = total;
        }
    }
}

template<int K2, int Groups, int Tiles = 2>
__global__ void __launch_bounds__(128, 4) dense(const uint32_t* w, const uint2* x, float* y, float* tail, int ld, int tokens, int k, int rows, int padded, Exl3Tail resident) {
    const int first = resident.first_row / 32;
    const bool cached = resident.data && int(blockIdx.x) >= first;
    const auto* part = cached ? static_cast<const uint32_t*>(resident.data) : w;
    __shared__ DenseCache<8 * K2 * Tiles> cache;
    dense_block<K2, Groups, Tiles>(cache, blockIdx.x, part, x, y, tail, ld, tokens, k, rows, padded, cached ? first : 0);
}

// Deterministic Split-K decode kernel: blockIdx.y selects K-slice [0..SplitK-1], writing to y_part[sk * tokens * rows].
template<int K2, int Groups, int Tiles, int SplitK>
__global__ void __launch_bounds__(128, 4) dense_splitk(const uint32_t* w, const uint2* x, float* y_part,
                                                       int tokens, int k, int rows) {
    const int count = k / 64;
    const int span = count / SplitK;
    const int sk = blockIdx.y;
    __shared__ DenseCache<8 * K2 * Tiles> cache;
    dense_block<K2, Groups, Tiles>(cache, blockIdx.x, w, x, y_part + size_t(sk) * tokens * rows, nullptr,
                                   rows, tokens, k, rows, rows, 0, sk * span, (sk + 1) * span, 0);
}

template<int SplitK>
__global__ void output_rows_splitk(const float* __restrict__ y_part, float* __restrict__ out, const half* __restrict__ svh,
                                   int ld, int tokens, int rows) {
    __shared__ float sm[128];
    const int i = threadIdx.x, n = blockIdx.x * 128 + i, r = blockIdx.y;
    const size_t stride = size_t(tokens) * rows;
    const size_t off = size_t(r) * rows + n;
    float z = y_part[off];
#pragma unroll
    for (int sk = 1; sk < SplitK; ++sk) z += y_part[size_t(sk) * stride + off];
    out[size_t(r) * ld + n] = bk::fwht128(z, sm, i) * __half2float(svh[n]);
}

// INT8 block-pair layout and trellis conversion adapted from Ember Engine,
// Copyright (c) 2026 Kryzern, MIT. See THIRD_PARTY_LICENSES.
template<class T> struct alignas(8) Four { T a[4]; };

__device__ __forceinline__ void draft_fwht(float (&v)[4], int lane) {
#pragma unroll
    for (int delta = 1; delta < 4; delta *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j & delta) continue;
            const float a = v[j], b = v[j + delta];
            v[j] = a + b;
            v[j + delta] = a - b;
        }
    }
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = v[j], b = __shfl_xor_sync(0xffffffffu, a, delta);
            v[j] = (lane & delta) ? b - a : a + b;
        }
    }
}

__device__ __forceinline__ float draft_warp_max(float a) {
#pragma unroll
    for (int d = 16; d; d >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, d));
    return a;
}

// The pairs in the loader's layout are four input tiles apart. When LinearOut is false, keep both
// words of one lane's MMA operand together with token rows contiguous (for i8_tile_product).
// When LinearOut is true, write row-major [tokens, K] in the exact permuted K order produced by dequant_exl3_i8.
template<int K, int Warps, class Scalar, bool LinearOut = false>
__global__ void rotate_i8(const Four<Scalar>* x, const half* sa, const half* sb,
                             int8_t* codes, float* scales, int tokens) {
    constexpr int groups = K / 128, iters = (groups + Warps - 1) / Warps;
    const int row = blockIdx.x, w = threadIdx.x / 32, lane = threadIdx.x & 31;
    const auto* s = reinterpret_cast<const Four<half>*>(blockIdx.y ? sb : sa);
    float v[iters][4], amax = 0.f;
#pragma unroll
    for (int it = 0; it < iters; ++it) {
        const int group = it * Warps + w;
        if (group >= groups) continue;
        const int i = group * 32 + lane;
        const auto scale = s[i];
        const auto value = x[row * (K / 4) + i];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[it][j] = float(value.a[j]) * __half2float(scale.a[j]);
        draft_fwht(v[it], lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[it][j]));
    }
    __shared__ float maxima[Warps];
    amax = draft_warp_max(amax);
    if (!lane) maxima[w] = amax;
    __syncthreads();
    amax = draft_warp_max(lane < Warps ? maxima[lane] : 0.f);
    // Keep only an activation scale per row. The first 1/sqrt(128)
    // from the transform and the weight codebook scale are applied
    // once to the integral result, before the output transform.
    const float d = amax > 0.f ? amax / 127.f : 1.f;
    if (!threadIdx.x)
        scales[blockIdx.y * tokens + row] = d * (0.08838834764831845f * 4.f * 0x1.bb8p-8f);
    const float inv = 1.f / d;
    auto* out = reinterpret_cast<uint16_t*>(codes + size_t(blockIdx.y) * tokens * K);
#pragma unroll
    for (int it = 0; it < iters; ++it) {
        const int group = it * Warps + w;
        if (group >= groups) continue;
        const int tile = lane / 4, side = tile / 4;
        const int pk = group * 4 + (tile & 3);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int x0 = __float2int_rn(v[it][2 * j] * inv);
            const int x1 = __float2int_rn(v[it][2 * j + 1] * inv);
            const int pos = (lane & 3) * 4 + 2 * j;
            const uint16_t packed = uint16_t((x0 & 255) | ((x1 & 255) << 8));
            if constexpr (LinearOut) {
                out[size_t(row) * (K / 2) + pk * 16 + side * 8 + (pos & 6) + (pos >> 3)] = packed;
            } else {
                out[(pk * tokens + row) * 16 + (pos & 7) * 2 + side * 2 + (pos >> 3)] = packed;
            }
        }
    }
}

__device__ __forceinline__ uint32_t draft_codes4(const uint32_t* states) {
    // 0x8100 + 64 * byte_sum gives (byte_sum / 4 - 127) in byte
    // one, as signed INT8. Across all 65536 states this is in [-127, 124].
    uint32_t v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = __dp4a(states[i] * bk::cpu::kExl3Mul1, 0x40404040u, 0x8100u);
    return __byte_perm(__byte_perm(v[0], v[1], 0x0051), __byte_perm(v[2], v[3], 0x0051), 0x5410);
}

__device__ __forceinline__ void dot32(int (&d)[4], const uint32_t (&a)[4], const uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

// One CTA writes two adjacent output tiles of the current row group.
// All four partial sums are integral until their final reduction.
// For K2 <= 4 (1.5-2.0 bpw, 80% of MLP weights), use a 4-stage cp.async ring inside the same 4 KiB smem budget.
template<int K2, int Groups>
__device__ __forceinline__ void i8_tile_product(int block, const uint4* weights, const uint2* x, const float* scales,
                                          float* y, int k, int ld, int tokens, int first_token = 0, int origin = 0,
                                          float* tail = nullptr, int rows = 0, int padded = 0) {
    constexpr int words = 4 * K2, warps = 4;
    constexpr int Stages = (K2 <= 4) ? 4 : 2;
    union __align__(16) Storage {
        uint32_t tile[warps][Stages][4 * words];
        int sums[warps][2][4][32];
    };
    __shared__ Storage s;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, n = k / 128;
    const uint4* src = weights + (size_t(block - origin) * warps + warp) * n * 4 * K2;
    const auto load = [&](int slot, int j) {
        if (lane < 4 * K2) sq::cp_async_cg_16(reinterpret_cast<uint4*>(s.tile[warp][slot]) + lane, src + j * 4 * K2 + lane);
    };
    int acc[Groups][2][4] = {};
#pragma unroll
    for (int st = 0; st < Stages - 1; ++st) {
        if (st < n) load(st, st);
        sq::cp_async_commit();
    }
#pragma unroll 1
    for (int j = 0; j < n; ++j) {
        const int slot = j & (Stages - 1);
        if (j + Stages - 1 < n) load((j + Stages - 1) & (Stages - 1), j + Stages - 1);
        sq::cp_async_commit();
        sq::cp_async_wait<Stages - 1>();
        __syncwarp();
        uint2 input[Groups];
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int row = min(tokens - 1, first_token + g * 8 + (lane >> 2));
            input[g] = __ldg(x + ((j * warps + warp) * tokens + row) * 4 + (lane & 3));
        }
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            uint32_t a[4];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t q[8];
                decode_states<K2>(s.tile[warp][slot] + (2 * t + z) * words, lane, q);
                a[2 * t] = draft_codes4(q);
                a[2 * t + 1] = draft_codes4(q + 4);
            }
#pragma unroll
            for (int g = 0; g < Groups; ++g) dot32(acc[g][z], a, input[g]);
        }
        __syncwarp();
    }
    sq::cp_async_wait<0>();
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        __syncthreads();
#pragma unroll
        for (int z = 0; z < 2; ++z)
#pragma unroll
            for (int d = 0; d < 4; ++d) s.sums[warp][z][d][lane] = acc[g][z][d];
        __syncthreads();
        const int row = first_token + 8 * g + 2 * (lane & 3) + (warp & 1);
        if (row >= tokens) continue;
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            int v = 0;
#pragma unroll
            for (int j = 0; j < warps; ++j) v += s.sums[j][z][warp][lane];
            const int out = 32 * block + 16 * z + (lane >> 2) + (warp / 2) * 8;
            const float val = float(v) * scales[row];
            if (!tail || out < rows) y[size_t(row) * ld + out] = val;
            else tail[size_t(row) * (padded - rows) + out - rows] = val;
        }
    }
}

template<int K2, int Groups>
__global__ void __launch_bounds__(128, 4) draft_dense(const void* a, const void* b, const uint2* x, const float* scales,
                                                     float* ya, float* yb, int k, int rows, int tokens) {
    const int z = blockIdx.y;
    i8_tile_product<K2, Groups>(blockIdx.x, static_cast<const uint4*>(z ? b : a), x + z * tokens * k / 8,
                         scales + z * tokens, z ? yb : ya, k, rows, tokens);
}

template<int K2, int Groups>
__global__ void __launch_bounds__(128, 4) draft_dense_head(const void* w, const uint2* x, const float* scales,
                                                          float* y, float* tail, int ld, int k, int rows, int padded, int tokens) {
    i8_tile_product<K2, Groups>(blockIdx.x, static_cast<const uint4*>(w), x, scales,
                                y, k, ld, tokens, 0, 0, tail, rows, padded);
}

// Large prompt projections can span both transfer buffers and
// a resident suffix. Block coordinates stay relative to the full output.
// Grid axes are swapped (tokens/128 on X, rows/32 on Y) so all token tiles
// sharing one 32-row weight block execute together and hit the 32 MiB L2 cache.
template<int K2>
__global__ void __launch_bounds__(128, 2) prompt_i8_dense(const uint4* weight, const uint2* x, const float* scales,
                                                         float* y, int k, int ld, int tokens, Exl3Tail tail) {
    const int block = blockIdx.y;
    const int first = tail.first_row / 32;
    const bool cached = tail.data && block >= first;
    const auto* part = cached ? static_cast<const uint4*>(tail.data) : weight;
    i8_tile_product<K2, 16>(block, part, x, scales, y, k, ld, tokens, blockIdx.x * 128, cached ? first : 0);
}

// Dequantize one EXL3 strip [strip_block0*32 .. +n_strip) into row-major INT8 [n_strip, K]
// sized <= 22.2 MiB so W_strip + X_i8 stay resident inside Ada's 32 MiB L2 cache.
// Each CTA processes 4 consecutive K-groups (512 elements) with 2-stage cp.async weight prefetch.
template<int K2>
__global__ void __launch_bounds__(128, 4) dequant_exl3_i8(const uint4* __restrict__ weight, int8_t* __restrict__ w_i8,
                                                          int k, int strip_block0, Exl3Tail tail) {
    constexpr int words = 4 * K2;
    __shared__ uint32_t stiles[4][2][16 * K2];
    __shared__ uint32_t smem_out[32][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, l3 = lane & 3;
    const int j0 = blockIdx.x * 4, local_blk = blockIdx.y;
    const int block = strip_block0 + local_blk;
    const int n = k / 128;
    const int first = tail.first_row / 32;
    const bool cached = tail.data && block >= first;
    const uint4* part = cached ? static_cast<const uint4*>(tail.data) : weight;
    const int origin = cached ? first : 0;
    const uint4* src_base = part + (size_t(block - origin) * 4 + warp) * n * 4 * K2;
    const int row_base = threadIdx.x >> 3, vec = threadIdx.x & 7;
    const auto load_j = [&](int slot, int j) {
        if (lane < 4 * K2)
            sq::cp_async_cg_16(reinterpret_cast<uint4*>(stiles[warp][slot]) + lane, src_base + size_t(j) * 4 * K2 + lane);
    };
    load_j(0, j0);
    sq::cp_async_commit();
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int j = j0 + step;
        const int slot = step & 1;
        if (step + 1 < 4) load_j(slot ^ 1, j + 1);
        sq::cp_async_commit();
        sq::cp_async_wait<1>();
        __syncwarp();
#pragma unroll
        for (int z = 0; z < 2; ++z) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t q[8];
                decode_states<K2>(stiles[warp][slot] + (2 * t + z) * words, lane, q);
                const uint32_t a0 = draft_codes4(q);
                const uint32_t a1 = draft_codes4(q + 4);
                const int r0 = 16 * z + g;
                const int r1 = r0 + 8;
                const int qidx = warp * 2 + t;
                smem_out[r0][(qidx ^ (r0 & 7)) * 4 + l3] = a0;
                smem_out[r1][(qidx ^ (r1 & 7)) * 4 + l3] = a1;
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = row_base + h * 16;
            const uint4 v = reinterpret_cast<const uint4*>(smem_out[r])[vec ^ (r & 7)];
            const size_t out_row = size_t(local_blk) * 32 + r;
            reinterpret_cast<uint4*>(w_i8 + out_row * k + size_t(j) * 128)[vec] = v;
        }
        if (step + 1 < 4) __syncthreads();
    }
    sq::cp_async_wait<0>();
}

// Single-pass 416-thread (13 warps x 4 groups of 128 = 6656) post-sublayer kernel:
// Mode == 0: reads raw INT32 [tokens, 6656] * scales[row] (prefill cublasLt).
// Mode == 2 or 3: sums Mode Split-K FP32 partials [Mode][tokens][6656] in fixed order (decode).
// Applies register-only draft_fwht * (kInvSqrt128 * svh) -> optional directional ablation ->
// post-sublayer RMSNorm + residual update into x -> optional next RMSNorm (BF16 act or FP32 xn).
template<int Mode>
__global__ void __launch_bounds__(13 * 32) exl3_post_sublayer_6656(
    const void* __restrict__ raw_src, const float* __restrict__ row_scales, const half* __restrict__ svh,
    int tokens, Exl3Post p) {
    constexpr int E = 6656, Warps = 13, Iters = 4;
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const int row = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const auto* svh4 = reinterpret_cast<const Four<half>*>(svh);
    const float rscale = Mode == 0 ? row_scales[row] : 1.0f;
    float mv[Iters][4];
#pragma unroll
    for (int it = 0; it < Iters; ++it) {
        const int group = it * Warps + w;
        const int i = group * 32 + lane;
        const auto s4 = svh4[i];
        if constexpr (Mode == 0) {
            const auto v4 = reinterpret_cast<const Four<int32_t>*>(raw_src)[size_t(row) * (E / 4) + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) mv[it][j] = float(v4.a[j]) * rscale;
        } else {
            const size_t stride = size_t(tokens) * (E / 4);
            const size_t off = size_t(row) * (E / 4) + i;
            const auto* fp = reinterpret_cast<const Four<float>*>(raw_src);
            const auto v0 = fp[off];
            const auto v1 = fp[stride + off];
#pragma unroll
            for (int j = 0; j < 4; ++j) mv[it][j] = v0.a[j] + v1.a[j];
            if constexpr (Mode == 3) {
                const auto v2 = fp[2 * stride + off];
#pragma unroll
                for (int j = 0; j < 4; ++j) mv[it][j] += v2.a[j];
            }
        }
        draft_fwht(mv[it], lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) mv[it][j] *= kInvSqrt128 * __half2float(s4.a[j]);
    }

    __shared__ float wsum[Warps];
    __shared__ float btotal;
    const auto reduce_sum = [&](float v) -> float {
#pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) wsum[w] = v;
        __syncthreads();
        if (threadIdx.x == 0) {
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < Warps; ++k) s += wsum[k];
            btotal = s;
        }
        __syncthreads();
        return btotal;
    };

    if (p.ablate_dir && p.ablate_scale != 0.f) {
        const auto* dir4 = reinterpret_cast<const Four<float>*>(p.ablate_dir);
        float dot = 0.f;
#pragma unroll
        for (int it = 0; it < Iters; ++it) {
            const int i = (it * Warps + w) * 32 + lane;
            const auto d4 = dir4[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) dot = __fmaf_rn(mv[it][j], d4.a[j], dot);
        }
        const float coeff = -p.ablate_scale * reduce_sum(dot);
#pragma unroll
        for (int it = 0; it < Iters; ++it) {
            const int i = (it * Warps + w) * 32 + lane;
            const auto d4 = dir4[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) mv[it][j] = __fmaf_rn(coeff, d4.a[j], mv[it][j]);
        }
    }

    float ss = 0.f;
#pragma unroll
    for (int it = 0; it < Iters; ++it)
#pragma unroll
        for (int j = 0; j < 4; ++j) ss = __fmaf_rn(mv[it][j], mv[it][j], ss);
    const float ip = 1.0f / sqrtf(reduce_sum(ss) / float(E) + p.eps_post);

    auto* x4 = reinterpret_cast<Four<float>*>(p.x + size_t(row) * E);
    const auto* np4 = reinterpret_cast<const Four<float>*>(p.n_post);
    float xv[Iters][4];
    float ss2 = 0.f;
#pragma unroll
    for (int it = 0; it < Iters; ++it) {
        const int i = (it * Warps + w) * 32 + lane;
        const auto cur = x4[i];
        const auto pw = np4[i];
        Four<float> upd;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = __fmaf_rn(__fmul_rn(mv[it][j], ip), pw.a[j], cur.a[j]);
            xv[it][j] = v;
            upd.a[j] = v;
            ss2 = __fmaf_rn(v, v, ss2);
        }
        x4[i] = upd;
    }
    if (!p.next_w) return;

    const float in = 1.0f / sqrtf(reduce_sum(ss2) / float(E) + p.eps);
    const auto* nw4 = reinterpret_cast<const Four<float>*>(p.next_w);
    auto* act4 = p.act ? reinterpret_cast<uint2*>(static_cast<uint16_t*>(p.act) + size_t(row) * E) : nullptr;
    auto* xn4 = p.xn ? reinterpret_cast<Four<float>*>(p.xn + size_t(row) * E) : nullptr;
#pragma unroll
    for (int it = 0; it < Iters; ++it) {
        const int i = (it * Warps + w) * 32 + lane;
        const auto nw = nw4[i];
        float outv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) outv[j] = xv[it][j] * in * nw.a[j];
        if (act4) {
            const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(outv[0]));
            const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(outv[1]));
            const uint16_t b2 = __bfloat16_as_ushort(__float2bfloat16_rn(outv[2]));
            const uint16_t b3 = __bfloat16_as_ushort(__float2bfloat16_rn(outv[3]));
            act4[i] = make_uint2(uint32_t(b0) | (uint32_t(b1) << 16), uint32_t(b2) | (uint32_t(b3) << 16));
        }
        if (xn4) {
            Four<float> fo{{outv[0], outv[1], outv[2], outv[3]}};
            xn4[i] = fo;
        }
    }
}

// In-place INT32 GEMM output -> row scale -> fwht128 * svh -> FP32 output.
__global__ void output_rows_i32(float* __restrict__ y, const float* __restrict__ scales,
                                const half* __restrict__ svh, int ld, int rows) {
    __shared__ float sm[128];
    const int i = threadIdx.x, n = blockIdx.x * 128 + i, r = blockIdx.y;
    const size_t idx = size_t(r) * ld + n;
    const float z = float(reinterpret_cast<const int32_t*>(y)[idx]) * scales[r];
    y[idx] = bk::fwht128(z, sm, i) * __half2float(svh[n]);
}

// Single-strip L2-fused SwiGLU over dense [tokens, Strip] INT32 cublasLt gate/up outputs:
// reads gate_s & up_s straight from L2, applies fwht128*svh -> silu*u -> *suh_d -> fwht128,
// writes exact FP32 [tokens, FF] into gate_buf and updates per-row amax.
template<int Strip, int FF>
__global__ void swiglu_strip_f32(const Four<int32_t>* __restrict__ gate_s, const Four<int32_t>* __restrict__ up_s,
                                 const float* __restrict__ scales_g, const float* __restrict__ scales_u,
                                 const half* __restrict__ svh_g, const half* __restrict__ svh_u,
                                 const half* __restrict__ suh_d, Four<float>* __restrict__ v_f32,
                                 int* __restrict__ row_amax_bits, int strip_group0) {
    constexpr int Warps = Strip / 128;
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const int row = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float row_sg = scales_g[row], row_su = scales_u[row];
    const int i_local = w * 32 + lane;
    const int i_global = (strip_group0 + w) * 32 + lane;
    const auto gv_in = gate_s[size_t(row) * (Strip / 4) + i_local];
    const auto uv_in = up_s[size_t(row) * (Strip / 4) + i_local];
    const auto gs = reinterpret_cast<const Four<half>*>(svh_g)[i_global];
    const auto us = reinterpret_cast<const Four<half>*>(svh_u)[i_global];
    const auto ds = reinterpret_cast<const Four<half>*>(suh_d)[i_global];
    float g[4], u[4], v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        g[j] = float(gv_in.a[j]) * row_sg;
        u[j] = float(uv_in.a[j]) * row_su;
    }
    draft_fwht(g, lane);
    draft_fwht(u, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float gf = g[j] * (kInvSqrt128 * __half2float(gs.a[j]));
        const float uf = u[j] * (kInvSqrt128 * __half2float(us.a[j]));
        const float h = (gf / (1.0f + expf(-gf))) * uf;
        v[j] = h * __half2float(ds.a[j]);
    }
    draft_fwht(v, lane);
    float amax = 0.f;
    Four<float> out4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        amax = fmaxf(amax, fabsf(v[j]));
        out4.a[j] = v[j];
    }
    v_f32[size_t(row) * (FF / 4) + i_global] = out4;
    __shared__ float maxima[Warps];
    amax = draft_warp_max(amax);
    if (!lane) maxima[w] = amax;
    __syncthreads();
    if (w == 0) {
        const float m = draft_warp_max(lane < Warps ? maxima[lane] : 0.f);
        if (lane == 0 && m > 0.f) atomicMax(row_amax_bits + row, __float_as_int(m));
    }
}

// Quantize FP32 Hadamard-rotated MLP hidden rows into linear K-order INT8 matching dequant_exl3_i8.
template<int K, int Warps>
__global__ void quantize_f32_to_i8_cublas(const Four<float>* __restrict__ v_f32,
                                          const int* __restrict__ row_amax_bits,
                                          int8_t* __restrict__ codes, float* __restrict__ scales_out) {
    constexpr int groups = K / 128, iters = (groups + Warps - 1) / Warps;
    const int row = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float amax = __int_as_float(row_amax_bits[row]);
    const float d = amax > 0.f ? amax / 127.f : 1.f;
    if (!threadIdx.x)
        scales_out[row] = d * (0.08838834764831845f * 4.f * 0x1.bb8p-8f);
    const float inv = 1.f / d;
    auto* out = reinterpret_cast<uint16_t*>(codes);
#pragma unroll
    for (int it = 0; it < iters; ++it) {
        const int group = it * Warps + w;
        if (group >= groups) continue;
        const int i = group * 32 + lane;
        const auto v4 = v_f32[size_t(row) * (K / 4) + i];
        const int tile = lane / 4, side = tile / 4;
        const int pk = group * 4 + (tile & 3);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int x0 = max(-127, min(127, __float2int_rn(v4.a[2 * j] * inv)));
            const int x1 = max(-127, min(127, __float2int_rn(v4.a[2 * j + 1] * inv)));
            const int pos = (lane & 3) * 4 + 2 * j;
            out[size_t(row) * (K / 2) + pk * 16 + side * 8 + (pos & 6) + (pos >> 3)] =
                uint16_t((x0 & 255) | ((x1 & 255) << 8));
        }
    }
}

template<class Launch>
void dispatch_rate(int rate, const Launch& run) {
    switch (rate) {
    case 3: run.template operator()<3>(); break;
    case 4: run.template operator()<4>(); break;
    case 5: run.template operator()<5>(); break;
    case 6: run.template operator()<6>(); break;
    case 7: run.template operator()<7>(); break;
    case 8: run.template operator()<8>(); break;
    }
}

// Cached zero-workspace cublasLt INT8->INT32 GEMM plans for L2-resident strips.
struct LtI8Plan {
    int n, k, m, ld;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct LtI8Runner {
    std::mutex mu;
    cublasLtHandle_t lt = nullptr;
    std::vector<LtI8Plan> plans;

    const LtI8Plan* get(int n, int k, int m, int ld) {
        std::lock_guard<std::mutex> lk(mu);
        for (const auto& p : plans)
            if (p.n == n && p.k == k && p.m == m && p.ld == ld) return &p;
        if (!lt && cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) return nullptr;
        LtI8Plan p{n, k, m, ld};
        const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        const size_t ws_bytes = 0;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t heur{};
        int got = 0;
        bool ok = cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32I, CUDA_R_32I) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&p.a, CUDA_R_8I, (uint64_t) k, (uint64_t) n, k) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&p.b, CUDA_R_8I, (uint64_t) k, (uint64_t) m, k) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32I, (uint64_t) n, (uint64_t) m, ld) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.a, p.b, p.c, p.c, pref, 1, &heur, &got) == CUBLAS_STATUS_SUCCESS &&
                  got > 0;
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (!ok) {
            if (p.a) cublasLtMatrixLayoutDestroy(p.a);
            if (p.b) cublasLtMatrixLayoutDestroy(p.b);
            if (p.c) cublasLtMatrixLayoutDestroy(p.c);
            return nullptr;
        }
        p.algo = heur.algo;
        plans.push_back(p);
        return &plans.back();
    }

    bool run_one_strip(int rate, const void* weight, const int8_t* x_i8, int32_t* y_dst,
                       int ld, int tokens, int k, int row0, int n_strip,
                       int8_t* w_buf, Exl3Tail tail, cudaStream_t st) {
        const LtI8Plan* plan = get(n_strip, k, tokens, ld);
        if (!plan) return false;
        const int32_t alpha = 1, beta = 0;
        const dim3 dq_grid((k / 128) / 4, n_strip / 32);
        dispatch_rate(rate, [&]<int N>() {
            dequant_exl3_i8<N><<<dq_grid, 128, 0, st>>>(
                static_cast<const uint4*>(weight), w_buf, k, row0 / 32, tail);
        });
        if (cublasLtMatmul(lt, plan->op, &alpha, w_buf, plan->a, x_i8, plan->b,
                           &beta, y_dst, plan->c, y_dst, plan->c, &plan->algo, nullptr, 0, st) != CUBLAS_STATUS_SUCCESS)
            basalt::throw_runtime("museglimmer: cublasLtMatmul INT8 prompt strip failed");
        return true;
    }

    bool run_stripped(int rate, const void* weight, const int8_t* x_i8, int32_t* y_i32,
                      int ld, int tokens, int k, int rows, int strip_rows,
                      int8_t* w_buf, Exl3Tail tail, cudaStream_t st) {
        for (int row0 = 0; row0 < rows; row0 += strip_rows) {
            const int n_strip = std::min(strip_rows, rows - row0);
            if (!run_one_strip(rate, weight, x_i8, y_i32 + size_t(row0), ld, tokens, k, row0, n_strip, w_buf, tail, st))
                return false;
        }
        return true;
    }
};

LtI8Runner& lt_i8_runner() {
    static LtI8Runner r;
    return r;
}

int choose_l2_strip_rows(int rows, int k) {
    // Choose 24-SM-wave-aligned strip heights (multiples of 384/768/1536) that keep W_strip + X_i8 inside 32 MiB L2.
    if (rows == 19968 && k == 6656) return 1536;  // 13 x 1536 (10.22 MiB W, 48 CTAs = 2x24 SMs, ~117 TOPS)
    if (rows == 6656 && k == 19968) return 384;   // 17 x 384 + 128 (7.67 MiB W + 10.22 MiB X, 24 CTAs = 1x24 SMs, ~120 TOPS)
    if (rows == 4096 && k == 6656) return 3072;   // 3072 + 1024 (20.45 MiB W, 96 CTAs = 4x24 SMs, ~114 TOPS)
    if (rows == 6656 && k == 4096) return 3072;   // 2 x 3072 + 512 (12.58 MiB W, 96 CTAs = 4x24 SMs, ~108 TOPS)
    if (rows == 256 && k == 6656) return 256;     // 1 x 256 (1.70 MiB W)
    return 0;
}

template<class Scalar, bool LinearOut = false>
void prepare_i8(const void* input, const half* a, const half* b, int8_t* q, float* scales, int k, int tokens, cudaStream_t st) {
    const int matrices = b ? 2 : 1;
    const auto pre = [&]<int K, int Warps>() {
        rotate_i8<K, Warps, Scalar, LinearOut><<<dim3(tokens, matrices), Warps * 32, 0, st>>>(
            static_cast<const Four<Scalar>*>(input), a, b, q, scales, tokens);
    };
    switch (k) {
    case 256: pre.template operator()<256, 2>(); break;
    case 4096: pre.template operator()<4096, 8>(); break;
    case 6656: pre.template operator()<6656, 13>(); break;
    case 19968: pre.template operator()<19968, 13>(); break;
    default: basalt::throw_invalid("museglimmer: unsupported INT8 projection width");
    }
}

template<bool Head>
__global__ void output_rows(float* y, const float* tail, const half* svh, int ld, int rows, int padded,
                            float multiplier, float softcap) {
    __shared__ float sm[128];
    const int i = threadIdx.x, n = blockIdx.x * 128 + i, r = blockIdx.y;
    const float z = n < rows ? y[r*ld + n] : tail[r*(padded-rows) + n-rows];
    const float result = bk::fwht128(z, sm, i) * __half2float(svh[n]);
    if (n < rows) {
        if constexpr (Head) y[r*ld + n] = softcap * tanhf(result * multiplier * (1.0f / softcap));
        else y[r*ld + n] = result;
    }
}
// Two equal-width projections, optionally followed by the two narrower KV projections.
// The switch keeps all pointers in kernel parameters, with one choice per CTA.
struct Bundle {
    const uint32_t *a, *b, *c, *d;
    int k, width, kv, tokens, rate[4];

    __host__ __device__ const uint32_t* weight(int z) const {
        return z < 2 ? (z ? b : a) : (z == 2 ? c : d);
    }
    __device__ const half* suh(int z) const {
        const int rows = z < 2 ? width : kv;
        return reinterpret_cast<const half*>(weight(z) + size_t(k / 64) * (rows * rate[z]));
    }
    __device__ int base(int z) const {
        return z < 2 ? z * width : 2 * width + (z - 2) * kv;
    }
    __device__ int index(int off) const {
        return off < width ? 0 : off < 2 * width ? 1 : off < 2 * width + kv ? 2 : 3;
    }
};

__global__ void group_inputs(const __grid_constant__ Bundle b, const __nv_bfloat16* input, half* x) {
    __shared__ float sm[128];
    const int z = blockIdx.z, i = threadIdx.x, col = blockIdx.x * 128 + i;
    const int packed = (z * b.k / 16 * b.tokens + (col / 16 * b.tokens + blockIdx.y)) * 16 + sq::frag_pos(i & 15);
    const float v = float(input[blockIdx.y * b.k + col]) * __half2float(b.suh(z)[col]);
    x[packed] = __float2half_rn(bk::fwht128(v, sm, i));
}

template<int K2, int Groups, int Tiles, int Words>
__device__ __forceinline__ void group_block(DenseCache<Words>& cache, const Bundle& b, int blk, int z, const uint2* x, float* out) {
    const int cols = z < 2 ? b.width : b.kv;
    dense_block<K2, Groups, Tiles>(cache, blk - b.base(z) / 32, b.weight(z), x + z * b.k * b.tokens / 4,
                                  out + b.base(z) * b.tokens, nullptr, cols, b.tokens, b.k, cols, cols);
}

template<int K2, int Groups, int Tiles = 2>
__global__ void __launch_bounds__(128, 4) group_dense(Bundle b, const uint2* x, float* out) {
    __shared__ DenseCache<8 * K2 * Tiles> cache;
    group_block<K2, Groups, Tiles>(cache, b, blockIdx.x, b.index(32 * blockIdx.x), x, out);
}

__global__ void group_output(const __grid_constant__ Bundle b, float* y) {
    __shared__ float sm[128];
    const int i = threadIdx.x, off = blockIdx.x * 128 + i, z = b.index(off);
    const int cols = z < 2 ? b.width : b.kv, col = off - b.base(z);
    const int idx = b.base(z) * b.tokens + blockIdx.y * cols + col;
    const float scale = __half2float(b.suh(z)[b.k + col]);
    y[idx] = bk::fwht128(y[idx], sm, i) * scale;
}

__global__ void group_swiglu(Bundle b, const float* y, __nv_bfloat16* out) {
    __shared__ float sm[128];
    const int i = threadIdx.x, col = blockIdx.x * 128 + i, idx = blockIdx.y * b.width + col;
    const float g = bk::fwht128(y[idx], sm, i) * __half2float(b.suh(0)[b.k + col]);
    const float u = bk::fwht128(y[idx + b.width * b.tokens], sm, i) * __half2float(b.suh(1)[b.k + col]);
    out[idx] = __float2bfloat16_rn(g / (1.0f + expf(-g)) * u);
}

// Single-pass decode SwiGLU + BF16 rounding (bit-exact) + down suh/fwht128/frag-pack into half scratch.
__global__ void group_swiglu_pack_down(const __grid_constant__ Bundle b, const float* __restrict__ y,
                                       const half* __restrict__ suh_down, half* __restrict__ packed_down) {
    __shared__ float sm[128];
    const int i = threadIdx.x, col = blockIdx.x * 128 + i, idx = blockIdx.y * b.width + col;
    const float g = bk::fwht128(y[idx], sm, i) * __half2float(b.suh(0)[b.k + col]);
    const float u = bk::fwht128(y[idx + b.width * b.tokens], sm, i) * __half2float(b.suh(1)[b.k + col]);
    const float h = __bfloat162float(__float2bfloat16_rn(g / (1.0f + expf(-g)) * u));
    const int packed = (col / 16 * b.tokens + blockIdx.y) * 16 + sq::frag_pos(i & 15);
    packed_down[packed] = __float2half_rn(bk::fwht128(h * __half2float(suh_down[col]), sm, i));
}

// Deeper async copy pipeline for low and mid bit rates (all model K dimensions are multiples of 512).
template<class Launch>
void dispatch_decode(int rate, int k, const Launch& launch) {
    dispatch_rate(rate, [&]<int N>() {
        if constexpr (N == 3) {
            if (k % 512 == 0) return launch.template operator()<N, 8>();
            if (k % 256 == 0) return launch.template operator()<N, 4>();
        } else if constexpr (N <= 6) {
            if (k % 256 == 0) return launch.template operator()<N, 4>();
        }
        launch.template operator()<N, 2>();
    });
}

template<int Groups>
__global__ void __launch_bounds__(128, 4) group_dense_mixed(const __grid_constant__ Bundle b, const uint2* x, float* out) {
    __shared__ DenseCache<192> cache;
    // LPTF: schedule heavy high-bitrate K/V blocks first so they never form a tail wave on 24 SMs.
    const int kv_blocks = b.kv / 16;
    const int w_blocks = b.width / 16;
    const int blk = int(blockIdx.x) < kv_blocks ? (w_blocks + int(blockIdx.x)) : (int(blockIdx.x) - kv_blocks);
    const int z = b.index(32 * blk);
    const auto run = [&]<int N>() {
        if constexpr (N == 3) {
            if (b.k % 512 == 0) return group_block<N, Groups, 8>(cache, b, blk, z, x, out);
            if (b.k % 256 == 0) return group_block<N, Groups, 4>(cache, b, blk, z, x, out);
        } else if constexpr (N <= 6) {
            if (b.k % 256 == 0) return group_block<N, Groups, 4>(cache, b, blk, z, x, out);
        }
        group_block<N, Groups, 2>(cache, b, blk, z, x, out);
    };
    switch (b.rate[z]) {
    case 3: run.template operator()<3>(); break;
    case 4: run.template operator()<4>(); break;
    case 5: run.template operator()<5>(); break;
    case 6: run.template operator()<6>(); break;
    case 7: run.template operator()<7>(); break;
    case 8: run.template operator()<8>(); break;
    }
}

// Fused dual-rate MLP gate+up decode kernel: launches the heavier-bitrate matrix first (LPTF) to halve tail waves.
template<int N0, int N1, int Groups, int T0, int T1>
__global__ void __launch_bounds__(128, 4) group_dense_pair(const __grid_constant__ Bundle b, const uint2* x, float* out,
                                                           int first_z) {
    constexpr int Words = (8 * N0 * T0 > 8 * N1 * T1) ? (8 * N0 * T0) : (8 * N1 * T1);
    __shared__ DenseCache<Words> cache;
    const int half_blocks = b.width / 32;
    const bool second = int(blockIdx.x) >= half_blocks;
    const int z = second ? (first_z ^ 1) : first_z;
    const int blk = z * half_blocks + (second ? int(blockIdx.x) - half_blocks : int(blockIdx.x));
    if (!second) group_block<N0, Groups, T0>(cache, b, blk, z, x, out);
    else group_block<N1, Groups, T1>(cache, b, blk, z, x, out);
}

void grouped(Bundle b, const void* input, float* y, void* scratch, cudaStream_t st) {
    if (b.k <= 0 || b.k % 128 || b.width <= 0 || b.width % 128 || b.kv < 0 || b.kv % 128 ||
        b.tokens < 1 || b.tokens > 16)
        basalt::throw_invalid("museglimmer: invalid grouped EXL3 product");
    const int groups = b.kv ? 4 : 2;
    bool uniform = true;
    for (int z = 0; z < groups; ++z) {
        if (b.rate[z] < 3 || b.rate[z] > 8) basalt::throw_invalid("museglimmer: invalid grouped EXL3 rate");
        uniform &= b.rate[z] == b.rate[0];
    }
    group_inputs<<<dim3(b.k / 128, b.tokens, groups), 128, 0, st>>>(
        b, static_cast<const __nv_bfloat16*>(input), static_cast<half*>(scratch));
    const auto* x = static_cast<const uint2*>(scratch);
    const int blocks = (b.width + b.kv) / 16;
    const auto launch = [&]<int Groups>() {
        if (uniform) {
            dispatch_decode(b.rate[0], b.k, [&]<int N, int Tiles>() {
                group_dense<N, Groups, Tiles><<<blocks, 128, 0, st>>>(b, x, y);
            });
        } else if (b.kv) {
            group_dense_mixed<Groups><<<blocks, 128, 0, st>>>(b, x, y);
        } else {
            // Specialized LPTF single-launch dual-rate MLP (heavier bitrate scheduled first).
            const int first_z = b.rate[1] > b.rate[0] ? 1 : 0;
            const int hi = b.rate[first_z], lo = b.rate[first_z ^ 1];
            if (b.k % 512 == 0 && hi == 4 && lo == 3) {
                group_dense_pair<4, 3, Groups, 4, 8><<<blocks, 128, 0, st>>>(b, x, y, first_z);
            } else if (b.k % 512 == 0 && hi == 5 && lo == 3) {
                group_dense_pair<5, 3, Groups, 4, 8><<<blocks, 128, 0, st>>>(b, x, y, first_z);
            } else if (b.k % 256 == 0 && hi == 5 && lo == 4) {
                group_dense_pair<5, 4, Groups, 4, 4><<<blocks, 128, 0, st>>>(b, x, y, first_z);
            } else {
                for (int z = 0; z < 2; ++z) {
                    const auto* in = x + z * b.k * b.tokens / 4;
                    auto* out = y + z * b.width * b.tokens;
                    dispatch_decode(b.rate[z], b.k, [&]<int N, int Tiles>() {
                        dense<N, Groups, Tiles><<<b.width / 32, 128, 0, st>>>(
                            b.weight(z), in, out, nullptr, b.width, b.tokens, b.k, b.width, b.width, {});
                    });
                }
            }
        }
    };
    if (b.tokens > 8) launch.template operator()<2>();
    else launch.template operator()<1>();
}

// [input tile, output pair, band, words] to [output pair, warp, input step, band, words].
__global__ void pair_tiles(const uint4* src, uint4* dst, int it, int pairs, int rate) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = v / (2 * rate), piece = v % (2 * rate);
    if (q < it * pairs) {
        const int j = q / pairs;
        const int to = ((q % pairs) * 4 + (j & 3)) * (it / 4) + j / 4;
        dst[to * (2 * rate) + piece] = src[v];
    }
}
// Permuting tiles never mixes the words within a pair. A complete
// stripe can therefore be scattered over the source before the next
// stripe is read. No full-size duplicate of a wide matrix is needed.
__global__ void stripe_read(const uint2* src, uint2* dst, int it, int pairs, int stride, int step, int off) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = v / step, lane = v % step;
    if (q < it * pairs) {
        const int j = q / pairs;
        const int to = ((q % pairs) * 4 + (j & 3)) * (it / 4) + j / 4;
        dst[to * step + lane] = src[size_t(q) * stride + off + lane];
    }
}

__global__ void stripe_write(const uint2* src, uint2* dst, int n, int stride, int step, int off) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) dst[size_t(v / step) * stride + off + v % step] = src[v];
}
}  // namespace

void exl3_qgkv(Exl3Projection q, Exl3Projection gate, Exl3Projection key, Exl3Projection value,
               const void* input, float* output, int tokens, int k, int qd, int kd, void* scratch, void* stream) {
    const Bundle b{static_cast<const uint32_t*>(q.weight), static_cast<const uint32_t*>(gate.weight),
                   static_cast<const uint32_t*>(key.weight), static_cast<const uint32_t*>(value.weight),
                   k, qd, kd, tokens, {q.type - 160, gate.type - 160, key.type - 160, value.type - 160}};
    auto st = static_cast<cudaStream_t>(stream);
    grouped(b, input, output, scratch, st);
    group_output<<<dim3((qd + kd) / 64, tokens), 128, 0, st>>>(b, output);
}

void exl3_swiglu(Exl3Projection gate, Exl3Projection up, const void* input, void* output, int tokens,
                 int k, int width, void* scratch, void* stream) {
    const Bundle b{static_cast<const uint32_t*>(gate.weight), static_cast<const uint32_t*>(up.weight),
                   nullptr, nullptr, k, width, 0, tokens, {gate.type - 160, up.type - 160}};
    auto st = static_cast<cudaStream_t>(stream);
    auto* y = static_cast<float*>(scratch);
    grouped(b, input, y, y + 2 * width * tokens, st);
    group_swiglu<<<dim3(width / 128, tokens), 128, 0, st>>>(b, y, static_cast<__nv_bfloat16*>(output));
}

void exl3_swiglu_pack_down(Exl3Projection gate, Exl3Projection up, const uint16_t* down_suh,
                           const void* input, void* packed_down, int tokens, int k, int width,
                           void* scratch, void* stream) {
    const Bundle b{static_cast<const uint32_t*>(gate.weight), static_cast<const uint32_t*>(up.weight),
                   nullptr, nullptr, k, width, 0, tokens, {gate.type - 160, up.type - 160}};
    auto st = static_cast<cudaStream_t>(stream);
    auto* y = static_cast<float*>(scratch);
    grouped(b, input, y, y + 2 * width * tokens, st);
    group_swiglu_pack_down<<<dim3(width / 128, tokens), 128, 0, st>>>(
        b, y, reinterpret_cast<const half*>(down_suh), static_cast<half*>(packed_down));
}

namespace {
bool run_exl3_prepped_body(int type, const void* weight, const uint2* x, float* output, int ld,
                           int tokens, int k, int rows, void* part_buf, cudaStream_t st,
                           float multiplier, float softcap, Exl3Tail resident, const Exl3Post* post = nullptr) {
    const int padded = exl3_padded(rows);
    const auto* w = static_cast<const uint32_t*>(weight);
    const auto* last = resident.data ? static_cast<const uint32_t*>(resident.data) : w;
    const auto* suh = reinterpret_cast<const half*>(last + size_t(k) * (padded - resident.first_row) * (type - 160) / 64);

    // Deterministic Split-K for 6656-row decode projections (208 CTAs leaves a 16-CTA tail on 24 SMs).
    if (!resident.data && softcap == 0.f && tokens <= 16 && rows == 6656 && padded == 6656 &&
        (k == 19968 || k == 4096)) {
        auto* y_part = static_cast<float*>(part_buf);
        const int sk = (k == 19968) ? 3 : 2;
        const int sub_k = k / sk;
        const dim3 grid(rows / 32, sk);
        const auto run_sk = [&]<int SK>() {
            dispatch_decode(type - 160, sub_k, [&]<int N, int Tiles>() {
                if (tokens > 8)
                    dense_splitk<N, 2, Tiles, SK><<<grid, 128, 0, st>>>(w, x, y_part, tokens, k, rows);
                else
                    dense_splitk<N, 1, Tiles, SK><<<grid, 128, 0, st>>>(w, x, y_part, tokens, k, rows);
            });
            if (post) {
                exl3_post_sublayer_6656<SK><<<dim3(tokens), 13 * 32, 0, st>>>(y_part, nullptr, suh + k, tokens, *post);
            } else {
                output_rows_splitk<SK><<<dim3(rows / 128, tokens), 128, 0, st>>>(y_part, output, suh + k, ld, tokens, rows);
            }
        };
        if (sk == 3) run_sk.template operator()<3>();
        else run_sk.template operator()<2>();
        return post != nullptr;
    }

    float* tail = static_cast<float*>(part_buf);
    const bool wide = tokens > 32 && (tokens % 64 == 0 || tokens % 64 > 32);
    const int width = wide ? 64 : tokens > 16 ? 32 : tokens > 8 ? 16 : 8;
    const dim3 grid(padded / 32, (tokens + width - 1) / width);
    const auto run = [&]<int N, int Tiles>() {
        if (wide)
            dense<N, 8><<<grid, 128, 0, st>>>(w, x, output, tail, ld, tokens, k, rows, padded, resident);
        else if (tokens > 16)
            dense<N, 4><<<grid, 128, 0, st>>>(w, x, output, tail, ld, tokens, k, rows, padded, resident);
        else if (tokens > 8)
            dense<N, 2, Tiles><<<grid, 128, 0, st>>>(w, x, output, tail, ld, tokens, k, rows, padded, resident);
        else
            dense<N, 1, Tiles><<<grid, 128, 0, st>>>(w, x, output, tail, ld, tokens, k, rows, padded, resident);
    };
    dispatch_decode(type - 160, k, run);
    const dim3 post_grid(padded / 128, tokens);
    if (softcap > 0.f)
        output_rows<true><<<post_grid, 128, 0, st>>>(output, tail, suh + k, ld, rows, padded, multiplier, softcap);
    else
        output_rows<false><<<post_grid, 128, 0, st>>>(output, tail, suh + k, ld, rows, padded, multiplier, softcap);
    return false;
}
}  // namespace

bool exl3_dense_prepped(int type, const void* weight, const void* packed_input, float* output, int ld,
                        int tokens, int k, int rows, void* scratch, void* stream, Exl3Tail resident,
                        const Exl3Post* post) {
    if (!exl3_type(type) || k <= 0 || k % 128 || rows <= 0 || tokens <= 0 || ld < rows)
        basalt::throw_invalid("museglimmer: invalid prepped EXL3 product");
    return run_exl3_prepped_body(type, weight, static_cast<const uint2*>(packed_input), output, ld,
                                 tokens, k, rows, scratch, static_cast<cudaStream_t>(stream), 1.f, 0.f, resident, post);
}

void exl3_pair_tiles(int type, const void* src, void* dst, int k, int rows, void* stream) {
    if (!exl3_type(type) || k <= 0 || k % 128 || rows <= 0)
        basalt::throw_invalid("museglimmer: invalid EXL3 tile shape");
    const int it = k / 16, pairs = exl3_padded(rows) / 32, rate = type - 160;
    const int vectors = it * pairs * 2 * rate;
    pair_tiles<<<(vectors + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint4*>(src), static_cast<uint4*>(dst), it, pairs, rate);
}

void exl3_reorder_bounded(int type, void* data, int k, int rows, void* scratch, uint64_t scratch_bytes, void* stream) {
    if (!exl3_type(type) || k <= 0 || k % 128 || rows <= 0)
        basalt::throw_invalid("museglimmer: invalid EXL3 tile shape");
    const int it = k / 16, pairs = exl3_padded(rows) / 32, stride = (type - 160) * 4;
    const int width = int(std::min<uint64_t>(stride, scratch_bytes / (sizeof(uint2) * it * pairs)));
    if (!width) basalt::throw_invalid("museglimmer: EXL3 tile scratch too small");
    auto st = static_cast<cudaStream_t>(stream);
    auto* a = static_cast<uint2*>(data);
    auto* b = static_cast<uint2*>(scratch);
    for (int off = 0; off < stride; off += width) {
        const int step = std::min(width, stride - off), n = it * pairs * step;
        stripe_read<<<(n + 255) / 256, 256, 0, st>>>(a, b, it, pairs, stride, step, off);
        stripe_write<<<(n + 255) / 256, 256, 0, st>>>(b, a, n, stride, step, off);
    }
}

void exl3_dense(int type, const void* weight, const void* input, bool bf16, float* output, int ld, int tokens,
                int k, int rows, void* scratch, void* stream, float multiplier, float softcap, Exl3Tail resident, bool prompt_int8) {
    if (!exl3_type(type) || k <= 0 || k % 128 || rows <= 0 || tokens <= 0 || ld < rows)
        basalt::throw_invalid("museglimmer: invalid EXL3 product");
    const int padded = exl3_padded(rows);
    const auto* w = static_cast<const uint32_t*>(weight);
    if (resident.first_row < 0 || resident.first_row > padded || resident.first_row % 32 ||
        bool(resident.data) != (resident.first_row > 0))
        basalt::throw_invalid("museglimmer: invalid EXL3 suffix boundary");
    const auto* last = resident.data ? static_cast<const uint32_t*>(resident.data) : w;
    const auto* suh = reinterpret_cast<const half*>(last + size_t(k) * (padded - resident.first_row) * (type - 160) / 64);
    auto st = static_cast<cudaStream_t>(stream);
    if (prompt_int8 && !bf16 && tokens >= 128 && (tokens % 128 == 0) && softcap == 0.f && rows == padded &&
        (k == 4096 || k == 6656 || k == 19968)) {
        auto* codes = static_cast<int8_t*>(scratch);
        auto* scales = reinterpret_cast<float*>(codes + tokens * k);
        prepare_i8<float>(input, suh, nullptr, codes, scales, k, tokens, st);
        const dim3 grid(tokens / 128, rows / 32);
        dispatch_rate(type - 160, [&]<int N>() {
            prompt_i8_dense<N><<<grid, 128, 0, st>>>(static_cast<const uint4*>(weight), reinterpret_cast<uint2*>(codes),
                                                     scales, output, k, ld, tokens, resident);
        });
        output_rows<false><<<dim3(rows / 128, tokens), 128, 0, st>>>(output, nullptr, suh + k, ld, rows, rows, 1.f, 0.f);
        return;
    }
    const dim3 pre(k / 128, tokens);
    if (bf16)
        input_rows<<<pre, 128, 0, st>>>(static_cast<const __nv_bfloat16*>(input), suh, static_cast<half*>(scratch), k);
    else
        input_rows<<<pre, 128, 0, st>>>(static_cast<const float*>(input), suh, static_cast<half*>(scratch), k);
    const auto* x = static_cast<const uint2*>(scratch);
    void* tail = static_cast<half*>(scratch) + size_t(tokens) * k;
    run_exl3_prepped_body(type, weight, x, output, ld, tokens, k, rows, tail, st, multiplier, softcap, resident);
}

void exl3_draft_product(int type, const void* weight, const void* input, float* output, int tokens,
                        int k, int rows, void* scratch, void* stream, const void* up, void* activated) {
    if (!exl3_type(type) || !weight || !input || !output || !scratch || tokens < 1 || tokens > 16 ||
        k <= 0 || rows <= 0 || rows % 128 ||
        (up != nullptr) != (activated != nullptr))
        basalt::throw_invalid("museglimmer: invalid INT8 draft projection");
    const int matrices = up ? 2 : 1;
    auto* q = static_cast<int8_t*>(scratch);
    auto* scales = reinterpret_cast<float*>(q + matrices * k * tokens);
    auto st = static_cast<cudaStream_t>(stream);
    const auto suh = [&](const void* w) {
        return reinterpret_cast<const half*>(static_cast<const uint8_t*>(w) + size_t(k) * rows * (type - 160) / 16);
    };
    prepare_i8<__nv_bfloat16>(input, suh(weight), up ? suh(up) : nullptr, q, scales, k, tokens, st);
    const auto mm = [&]<int N>() {
        const dim3 grid(rows / 32, matrices);
        const auto* x = reinterpret_cast<const uint2*>(q);
        if (tokens > 8)
            draft_dense<N, 2><<<grid, 128, 0, st>>>(weight, up, x, scales, output, output + size_t(rows) * tokens, k, rows, tokens);
        else
            draft_dense<N, 1><<<grid, 128, 0, st>>>(weight, up, x, scales, output, output + size_t(rows) * tokens, k, rows, tokens);
    };
    dispatch_rate(type - 160, mm);
    if (up) {
        Bundle b{static_cast<const uint32_t*>(weight), static_cast<const uint32_t*>(up), nullptr, nullptr,
                 k, rows, 0, tokens, {type - 160, type - 160}};
        group_swiglu<<<dim3(rows / 128, tokens), 128, 0, st>>>(b, output, static_cast<__nv_bfloat16*>(activated));
    } else {
        output_rows<false><<<dim3(rows / 128, tokens), 128, 0, st>>>(output, nullptr, suh(weight) + k, rows, rows, rows, 1.f, 0.f);
    }
}

void exl3_draft_pair(int type, const void* wa, const void* wb, const void* input,
                     float* ya, float* yb, int tokens, int k, int rows, void* scratch, void* stream) {
    if (!exl3_type(type) || !wa || !wb || !input || !ya || !yb || !scratch || tokens < 1 || tokens > 16 ||
        k <= 0 || rows <= 0 || rows % 128)
        basalt::throw_invalid("museglimmer: invalid INT8 draft pair");
    auto* q = static_cast<int8_t*>(scratch);
    auto* scales = reinterpret_cast<float*>(q + size_t(2) * k * tokens);
    auto st = static_cast<cudaStream_t>(stream);
    const auto suh = [&](const void* w) {
        return reinterpret_cast<const half*>(static_cast<const uint8_t*>(w) + size_t(k) * rows * (type - 160) / 16);
    };
    prepare_i8<__nv_bfloat16>(input, suh(wa), suh(wb), q, scales, k, tokens, st);
    const dim3 grid(rows / 32, 2);
    const auto* x = reinterpret_cast<const uint2*>(q);
    dispatch_rate(type - 160, [&]<int N>() {
        if (tokens > 8) draft_dense<N, 2><<<grid, 128, 0, st>>>(wa, wb, x, scales, ya, yb, k, rows, tokens);
        else draft_dense<N, 1><<<grid, 128, 0, st>>>(wa, wb, x, scales, ya, yb, k, rows, tokens);
    });
    output_rows<false><<<dim3(rows / 128, tokens), 128, 0, st>>>(ya, nullptr, suh(wa) + k, rows, rows, rows, 1.f, 0.f);
    output_rows<false><<<dim3(rows / 128, tokens), 128, 0, st>>>(yb, nullptr, suh(wb) + k, rows, rows, rows, 1.f, 0.f);
}

void exl3_draft_head(int type, const void* weight, const void* input, float* output, int ld,
                     int tokens, int k, int rows, void* scratch, void* stream) {
    if (!exl3_type(type) || !weight || !input || !output || !scratch || tokens < 1 || tokens > 16 ||
        k != 6656 || rows <= 0 || ld < rows)
        basalt::throw_invalid("museglimmer: invalid INT8 draft head");
    const int padded = exl3_padded(rows);
    auto* q = static_cast<int8_t*>(scratch);
    auto* scales = reinterpret_cast<float*>(q + size_t(k) * tokens);
    float* tail = scales + ((tokens + 3) & ~3);
    auto st = static_cast<cudaStream_t>(stream);
    const auto* suh = reinterpret_cast<const half*>(
        static_cast<const uint32_t*>(weight) + size_t(k) * padded * (type - 160) / 64);
    prepare_i8<__nv_bfloat16>(input, suh, nullptr, q, scales, k, tokens, st);
    const auto* x = reinterpret_cast<const uint2*>(q);
    dispatch_rate(type - 160, [&]<int N>() {
        if (tokens > 8)
            draft_dense_head<N, 2><<<padded / 32, 128, 0, st>>>(weight, x, scales, output, tail, ld, k, rows, padded, tokens);
        else
            draft_dense_head<N, 1><<<padded / 32, 128, 0, st>>>(weight, x, scales, output, tail, ld, k, rows, padded, tokens);
    });
    output_rows<false><<<dim3(padded / 128, tokens), 128, 0, st>>>(output, tail, suh + k, ld, rows, padded, 1.f, 0.f);
}

bool exl3_prompt_dense_i8(Exl3Projection proj, const float* input, float* output, int ld,
                          int tokens, int k, int rows, void* scratch, void* w_buf, void* stream,
                          Exl3Tail resident, const Exl3Post* post) {
    const int strip_rows = w_buf ? choose_l2_strip_rows(rows, k) : 0;
    if (!strip_rows || !exl3_type(proj.type) || tokens < 128 || (tokens % 128) || (rows % 128)) {
        exl3_dense(proj.type, proj.weight, input, false, output, ld, tokens, k, rows, scratch, stream,
                   1.f, 0.f, resident, true);
        return false;
    }
    auto st = static_cast<cudaStream_t>(stream);
    const auto* base = resident.data ? static_cast<const uint32_t*>(resident.data)
                                     : static_cast<const uint32_t*>(proj.weight);
    const auto* suh = reinterpret_cast<const half*>(
        base + size_t(k) * (rows - resident.first_row) * (proj.type - 160) / 64);
    auto* codes = static_cast<int8_t*>(scratch);
    auto* scales = reinterpret_cast<float*>(codes + size_t(tokens) * k);
    prepare_i8<float, true>(input, suh, nullptr, codes, scales, k, tokens, st);
    if (!lt_i8_runner().run_stripped(proj.type - 160, proj.weight, codes, reinterpret_cast<int32_t*>(output),
                                     ld, tokens, k, rows, strip_rows, static_cast<int8_t*>(w_buf), resident, st)) {
        exl3_dense(proj.type, proj.weight, input, false, output, ld, tokens, k, rows, scratch, stream,
                   1.f, 0.f, resident, true);
        return false;
    }
    if (post && rows == 6656 && ld == 6656) {
        exl3_post_sublayer_6656<0><<<dim3(tokens), 13 * 32, 0, st>>>(output, scales, suh + k, tokens, *post);
        return true;
    }
    output_rows_i32<<<dim3(rows / 128, tokens), 128, 0, st>>>(output, scales, suh + k, ld, rows);
    return false;
}

void exl3_prompt_mlp_i8(Exl3Projection gate, Exl3Projection up, Exl3Projection down,
                        const float* input, float* gate_buf, float* up_buf, float* output,
                        int tokens, int k, int ff, void* scratch, void* w_buf, void* stream,
                        Exl3Tail down_resident, const Exl3Post* post) {
    if (!exl3_type(gate.type) || !exl3_type(up.type) || !exl3_type(down.type) ||
        tokens < 128 || (tokens % 128) || k != 6656 || ff != 19968 || !w_buf)
        basalt::throw_invalid("museglimmer: invalid fused prompt MLP shape");
    auto st = static_cast<cudaStream_t>(stream);
    const auto suh_of = [](int type, const void* w, int in_k, int out_rows, Exl3Tail res) -> const half* {
        const auto* base = res.data ? static_cast<const uint32_t*>(res.data) : static_cast<const uint32_t*>(w);
        return reinterpret_cast<const half*>(base + size_t(in_k) * (out_rows - res.first_row) * (type - 160) / 64);
    };
    const half* suh_g = suh_of(gate.type, gate.weight, k, ff, {});
    const half* suh_u = suh_of(up.type, up.weight, k, ff, {});
    const half* suh_d = suh_of(down.type, down.weight, ff, k, down_resident);
    auto* wb = static_cast<int8_t*>(w_buf);

    // 1. Paired rotate_i8 for gate & up in linear K-order matching dequant_exl3_i8.
    auto* codes_gu = static_cast<int8_t*>(scratch);
    auto* scales_gu = reinterpret_cast<float*>(codes_gu + size_t(tokens) * ff + size_t(tokens) * 16);
    prepare_i8<float, true>(input, suh_g, suh_u, codes_gu, scales_gu, k, tokens, st);

    // 2. Interleaved L2-resident 1536-row strips: gate_s + up_s (6.29 MiB in up_buf) stay in L2
    //    and feed swiglu_strip_f32 directly into exact FP32 v_f32 (in gate_buf).
    constexpr int kGuStrip = 1536;
    auto* gate_s = reinterpret_cast<int32_t*>(up_buf);
    auto* up_s = gate_s + size_t(tokens) * kGuStrip;
    auto* row_amax_bits = up_s + size_t(tokens) * kGuStrip;
    auto* v_f32 = reinterpret_cast<Four<float>*>(gate_buf);
    cudaMemsetAsync(row_amax_bits, 0, size_t(tokens) * sizeof(int), st);
    for (int row0 = 0; row0 < ff; row0 += kGuStrip) {
        if (!lt_i8_runner().run_one_strip(gate.type - 160, gate.weight, codes_gu, gate_s,
                                          kGuStrip, tokens, k, row0, kGuStrip, wb, {}, st) ||
            !lt_i8_runner().run_one_strip(up.type - 160, up.weight, codes_gu + size_t(tokens) * k, up_s,
                                          kGuStrip, tokens, k, row0, kGuStrip, wb, {}, st))
            basalt::throw_runtime("museglimmer: cublasLtMatmul plan unavailable for prompt MLP gate/up");
        swiglu_strip_f32<kGuStrip, 19968><<<dim3(tokens), (kGuStrip / 128) * 32, 0, st>>>(
            reinterpret_cast<const Four<int32_t>*>(gate_s), reinterpret_cast<const Four<int32_t>*>(up_s),
            scales_gu, scales_gu + tokens, suh_g + k, suh_u + k, suh_d, v_f32, row_amax_bits, row0 / 128);
    }

    // 3. Quantize exact FP32 hidden states to linear INT8 codes_d + scales_d.
    auto* codes_d = static_cast<int8_t*>(scratch);
    auto* scales_d = reinterpret_cast<float*>(codes_d + size_t(tokens) * ff);
    quantize_f32_to_i8_cublas<19968, 13><<<dim3(tokens), 13 * 32, 0, st>>>(v_f32, row_amax_bits, codes_d, scales_d);

    // 4. Down projection via 24-SM-aligned 384-row L2 strips (~120 TOPS) + fused post-sublayer.
    const int d_strip = choose_l2_strip_rows(k, ff);
    if (!d_strip || !lt_i8_runner().run_stripped(down.type - 160, down.weight, codes_d,
                                                 reinterpret_cast<int32_t*>(output), k, tokens, ff, k, d_strip, wb, down_resident, st))
        basalt::throw_runtime("museglimmer: cublasLtMatmul plan unavailable for prompt MLP down");
    if (post) {
        exl3_post_sublayer_6656<0><<<dim3(tokens), 13 * 32, 0, st>>>(output, scales_d, suh_d + ff, tokens, *post);
    } else {
        output_rows_i32<<<dim3(k / 128, tokens), 128, 0, st>>>(output, scales_d, suh_d + ff, k, k);
    }
}

void exl3_prompt_qgkv_i8(Exl3Projection q, Exl3Projection gate, Exl3Projection key, Exl3Projection value,
                         const float* input, float* output, int ld, int tokens, int k, int qd, int kd,
                         void* scratch, void* w_buf, void* stream) {
    if (!exl3_type(q.type) || !exl3_type(gate.type) || !exl3_type(key.type) || !exl3_type(value.type) ||
        tokens < 128 || (tokens % 128) || k != 6656 || (qd % 128) || (kd % 128) || !w_buf)
        basalt::throw_invalid("museglimmer: invalid prompt QGKV shape");
    auto st = static_cast<cudaStream_t>(stream);
    const auto suh_of = [&](int type, const void* w, int out_rows) -> const half* {
        return reinterpret_cast<const half*>(static_cast<const uint32_t*>(w) + size_t(k) * out_rows * (type - 160) / 64);
    };
    const half* suh_q = suh_of(q.type, q.weight, qd);
    const half* suh_g = suh_of(gate.type, gate.weight, qd);
    const half* suh_k = suh_of(key.type, key.weight, kd);
    const half* suh_v = suh_of(value.type, value.weight, kd);
    auto* wb = static_cast<int8_t*>(w_buf);

    auto* codes = static_cast<int8_t*>(scratch);
    auto* scales = reinterpret_cast<float*>(codes + size_t(2) * tokens * k);

    const auto run_one = [&](Exl3Projection p, const int8_t* c, const float* sc, float* dst, int out_rows, const half* suh) {
        const int strip_rows = choose_l2_strip_rows(out_rows, k);
        if (!strip_rows || !lt_i8_runner().run_stripped(p.type - 160, p.weight, c, reinterpret_cast<int32_t*>(dst),
                                                        ld, tokens, k, out_rows, strip_rows, wb, {}, st))
            basalt::throw_runtime("museglimmer: cublasLtMatmul plan unavailable for prompt QGKV");
        output_rows_i32<<<dim3(out_rows / 128, tokens), 128, 0, st>>>(dst, sc, suh + k, ld, out_rows);
    };

    prepare_i8<float, true>(input, suh_q, suh_g, codes, scales, k, tokens, st);
    run_one(q, codes, scales, output, qd, suh_q);
    run_one(gate, codes + size_t(tokens) * k, scales + tokens, output + qd, qd, suh_g);

    prepare_i8<float, true>(input, suh_k, suh_v, codes, scales, k, tokens, st);
    run_one(key, codes, scales, output + 2 * qd, kd, suh_k);
    run_one(value, codes + size_t(tokens) * k, scales + tokens, output + 2 * qd + kd, kd, suh_v);
}

}  // namespace basalt::models::museglimmer
