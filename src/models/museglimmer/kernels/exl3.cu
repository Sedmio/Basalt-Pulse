// Dense EXL3. In memory, one output pair spans all its input tiles. The original FP16 scales follow the trellis.
#include "basalt/models/museglimmer/exl3.hpp"
#include "basalt/throw.hpp"
#include "../../../kernels/cuda/exl3_codes.cuh"
#include "../../../kernels/cuda/stq_pair_common.cuh"
#include <cuda_bf16.h>
#include <algorithm>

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
__device__ __forceinline__ void unpack(const uint32_t* tile, int lane, uint32_t (&a)[4]) {
    constexpr int words = 4 * K2;
    uint32_t state[8];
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
    a[0] = values(state[0], state[1]);
    a[1] = values(state[4], state[5]);
    a[2] = values(state[2], state[3]);
    a[3] = values(state[6], state[7]);
}

template<int K2, int Groups, int Tiles>
__device__ __forceinline__ void dense_block(int block, const uint32_t* w, const uint2* x, float* y, float* tail, int ld, int tokens, int k, int rows, int padded, int origin = 0) {
    constexpr int warps = 4, tile_words = 4 * K2, tiles = Tiles;
    static_assert(tiles * 2 * K2 <= 32);
    union __align__(16) Shared {
        uint32_t slab[warps][2][tiles * tile_words * 2];
        float part[warps][2][4][32];
    };
    __shared__ Shared cache;
    auto& slab = cache.slab;
    auto& part = cache.part;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tok = Groups * 8 * blockIdx.y + (lane >> 2);
    const int count = k / (16 * warps);
    const auto* base = reinterpret_cast<const uint4*>(w) + (size_t(block - origin) * warps + warp) * count * 2 * K2;
    const auto fetch = [&](int slot, int j) {
        auto* dst = reinterpret_cast<uint4*>(slab[warp][slot]);
        if (lane < tiles * 2 * K2) sq::cp_async_cg_16(dst + lane, base + j * 2 * K2 + lane);
    };

    fetch(0, 0);
    sq::cp_async_commit();
    float v[Groups][2][4] = {};
    int slot = 0;
#pragma unroll 1
    for (int start = 0; start < count; start += tiles) {
        if (start + tiles < count) fetch(slot ^ 1, start + tiles);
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
            const int row = Groups * 8 * blockIdx.y + 8 * h + 2 * (lane & 3) + (warp & 1);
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
    dense_block<K2, Groups, Tiles>(blockIdx.x, part, x, y, tail, ld, tokens, k, rows, padded, cached ? first : 0);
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
    int k, width, kv, tokens, rate;

    __device__ const uint32_t* weight(int z) const {
        return z < 2 ? (z ? b : a) : (z == 2 ? c : d);
    }
    __device__ const half* suh(int z) const {
        const int rows = z < 2 ? width : kv;
        return reinterpret_cast<const half*>(weight(z) + size_t(k) * rows * rate / 64);
    }
    __device__ int base(int z) const {
        return z < 2 ? z * width : 2 * width + (z - 2) * kv;
    }
    __device__ int index(int off) const {
        return off < width ? 0 : off < 2 * width ? 1 : off < 2 * width + kv ? 2 : 3;
    }
};

__global__ void group_inputs(Bundle b, const __nv_bfloat16* input, half* x) {
    __shared__ float sm[128];
    const int z = blockIdx.z, i = threadIdx.x, col = blockIdx.x * 128 + i;
    const int packed = (z * b.k / 16 * b.tokens + (col / 16 * b.tokens + blockIdx.y)) * 16 + sq::frag_pos(i & 15);
    const float v = float(input[blockIdx.y * b.k + col]) * __half2float(b.suh(z)[col]);
    x[packed] = __float2half_rn(bk::fwht128(v, sm, i));
}

template<int K2, int Groups, int Tiles = 2>
__global__ void __launch_bounds__(128, 4) group_dense(Bundle b, const uint2* x, float* out) {
    const int z = b.index(32 * blockIdx.x);
    const int cols = z < 2 ? b.width : b.kv;
    dense_block<K2, Groups, Tiles>(blockIdx.x - b.base(z) / 32, b.weight(z), x + z * b.k * b.tokens / 4,
                       out + b.base(z) * b.tokens, nullptr, cols, b.tokens, b.k, cols, cols);
}

__global__ void group_output(Bundle b, float* y) {
    __shared__ float sm[128];
    const int i = threadIdx.x, off = blockIdx.x * 128 + i, z = b.index(off);
    const int cols = z < 2 ? b.width : b.kv, col = off - b.base(z);
    const int idx = b.base(z) * b.tokens + blockIdx.y * cols + col;
    y[idx] = bk::fwht128(y[idx], sm, i) * __half2float(b.suh(z)[b.k + col]);
}

__global__ void group_swiglu(Bundle b, const float* y, __nv_bfloat16* out) {
    __shared__ float sm[128];
    const int i = threadIdx.x, col = blockIdx.x * 128 + i, idx = blockIdx.y * b.width + col;
    const float g = bk::fwht128(y[idx], sm, i) * __half2float(b.suh(0)[b.k + col]);
    const float u = bk::fwht128(y[idx + b.width * b.tokens], sm, i) * __half2float(b.suh(1)[b.k + col]);
    out[idx] = __float2bfloat16_rn(g / (1.0f + expf(-g)) * u);
}

// Four consecutive tile pairs keep the copy pipeline busy at low bit
// rates. Use two for wider encodings or a final partial group.
template<int N, class Launch>
void launch_decode(int k, const Launch& launch) {
    if constexpr (N <= 4) {
        if (k % (64 * 4) == 0) {
            launch.template operator()<N, 4>();
            return;
        }
    }
    launch.template operator()<N, 2>();
}

void grouped(Bundle b, const void* input, float* y, void* scratch, cudaStream_t st) {
    if (b.k <= 0 || b.k % 128 || b.width <= 0 || b.width % 128 || b.kv < 0 || b.kv % 128 ||
        b.tokens < 1 || b.tokens > 16 || b.rate < 3 || b.rate > 8)
        basalt::throw_invalid("museglimmer: invalid grouped EXL3 product");
    const int groups = b.kv ? 4 : 2;
    group_inputs<<<dim3(b.k / 128, b.tokens, groups), 128, 0, st>>>(
        b, static_cast<const __nv_bfloat16*>(input), static_cast<half*>(scratch));
    const auto run = [&]<int N, int Tiles>() {
        const int blocks = (b.width + b.kv) / 16;
        if (b.tokens > 8)
            group_dense<N, 2, Tiles><<<blocks, 128, 0, st>>>(b, static_cast<const uint2*>(scratch), y);
        else
            group_dense<N, 1, Tiles><<<blocks, 128, 0, st>>>(b, static_cast<const uint2*>(scratch), y);
    };
    switch (b.rate) {
    case 3: launch_decode<3>(b.k, run); break;
    case 4: launch_decode<4>(b.k, run); break;
    case 5: launch_decode<5>(b.k, run); break;
    case 6: launch_decode<6>(b.k, run); break;
    case 7: launch_decode<7>(b.k, run); break;
    case 8: launch_decode<8>(b.k, run); break;
    }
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

void exl3_qgkv(int type, const void* q, const void* gate, const void* key, const void* value, const void* input,
               float* output, int tokens, int k, int qd, int kd, void* scratch, void* stream) {
    const Bundle b{static_cast<const uint32_t*>(q), static_cast<const uint32_t*>(gate),
                   static_cast<const uint32_t*>(key), static_cast<const uint32_t*>(value), k, qd, kd, tokens, type - 160};
    auto st = static_cast<cudaStream_t>(stream);
    grouped(b, input, output, scratch, st);
    group_output<<<dim3((qd + kd) / 64, tokens), 128, 0, st>>>(b, output);
}

void exl3_swiglu(int type, const void* gate, const void* up, const void* input, void* output, int tokens, int k,
                 int width, void* scratch, void* stream) {
    const Bundle b{static_cast<const uint32_t*>(gate), static_cast<const uint32_t*>(up),
                   nullptr, nullptr, k, width, 0, tokens, type - 160};
    auto st = static_cast<cudaStream_t>(stream);
    auto* y = static_cast<float*>(scratch);
    grouped(b, input, y, y + 2 * width * tokens, st);
    group_swiglu<<<dim3(width / 128, tokens), 128, 0, st>>>(b, y, static_cast<__nv_bfloat16*>(output));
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
                int k, int rows, void* scratch, void* stream, float multiplier, float softcap, Exl3Tail resident) {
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
    const dim3 pre(k / 128, tokens);
    if (bf16)
        input_rows<<<pre, 128, 0, st>>>(static_cast<const __nv_bfloat16*>(input), suh, static_cast<half*>(scratch), k);
    else
        input_rows<<<pre, 128, 0, st>>>(static_cast<const float*>(input), suh, static_cast<half*>(scratch), k);
    const auto* x = static_cast<const uint2*>(scratch);
    float* tail = reinterpret_cast<float*>(static_cast<half*>(scratch) + tokens * k);
    // Larger groups use a single trellis decode for every 64 prompt rows.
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
    switch (type - 160) {
    case 3: launch_decode<3>(k, run); break;
    case 4: launch_decode<4>(k, run); break;
    case 5: launch_decode<5>(k, run); break;
    case 6: launch_decode<6>(k, run); break;
    case 7: launch_decode<7>(k, run); break;
    case 8: launch_decode<8>(k, run); break;
    }
    const dim3 post(padded / 128, tokens);
    if (softcap > 0.f)
        output_rows<true><<<post, 128, 0, st>>>(output, tail, suh + k, ld, rows, padded, multiplier, softcap);
    else
        output_rows<false><<<post, 128, 0, st>>>(output, tail, suh + k, ld, rows, padded, multiplier, softcap);
}
}  // namespace basalt::models::museglimmer
