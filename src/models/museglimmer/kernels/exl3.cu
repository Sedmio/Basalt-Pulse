// The dense EXL3 blob retains the checkpoint's [input tile, output tile, word] order, then suh and svh.
#include "basalt/models/museglimmer/exl3.hpp"
#include "../../../kernels/cuda/exl3_codes.cuh"
#include <cuda_bf16.h>
#include <stdexcept>

namespace basalt::models::museglimmer {
namespace {
namespace bk = basalt::kernels;

template<class Input>
__global__ void input_rows(const Input* x, const half* suh, half* scratch, int k) {
    __shared__ float sm[128];
    const int i = threadIdx.x, col = blockIdx.x * 128 + i, at = blockIdx.y * k + col;
    // Each MMA input operand spans eight features of eight tokens. Make the 32 lane loads contiguous.
    const int packed = (col / 8 * gridDim.y + blockIdx.y) * 8 + col % 8;
    scratch[packed] = __float2half_rn(bk::fwht128(float(x[at]) * __half2float(suh[col]), sm, i));
}

__device__ __forceinline__ uint32_t values(uint32_t s0, uint32_t s1) {
    // The byte sums are the mantissas of 1024 + sum in half precision.
    const auto a = __dp4a(s0 * bk::cpu::kExl3Mul1, 0x01010101u, 0x6400u);
    const auto b = __dp4a(s1 * bk::cpu::kExl3Mul1, 0x01010101u, 0x6400u);
    const auto v = __halves2half2(__ushort_as_half(a), __ushort_as_half(b));
    const auto h = __hfma2(v, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
    return __half_as_ushort(h.x) | (uint32_t(__half_as_ushort(h.y)) << 16);
}

// A block computes 16 outputs across groups of eight tokens.
// Four warps split the input tiles and reduce in a fixed order.
template<int K2, int Groups>
__global__ void dense(const uint32_t* w, const uint32_t* x, float* y, float* tail,
                      int ld, int tokens, int k, int rows, int padded) {
    constexpr int warps = 4;
    __shared__ float part[warps][Groups][4][32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tok = Groups * 8 * blockIdx.y + (lane >> 2);
    float v[Groups][4] = {};
#pragma unroll 2
    for (int j = warp; j < k / 16; j += warps) {
        uint32_t state[8];
        bk::states8<K2>(w + (size_t(j) * (padded / 16) + blockIdx.x) * (4 * K2), lane, state);
        const uint32_t w0 = values(state[0], state[1]), w1 = values(state[4], state[5]);
        const uint32_t w2 = values(state[2], state[3]), w3 = values(state[6], state[7]);
#pragma unroll
        for (int h = 0; h < Groups; ++h) {
            const int i = tok + 8*h;
            const int base = (2*j*tokens + (i < tokens ? i : 0)) * 4 + (lane & 3);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(v[h][0]), "+f"(v[h][1]), "+f"(v[h][2]), "+f"(v[h][3])
                         : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(x[base]), "r"(x[base+4*tokens]));
        }
    }
#pragma unroll
    for (int h = 0; h < Groups; ++h)
#pragma unroll
        for (int j = 0; j < 4; ++j) part[warp][h][j][lane] = v[h][j];
    __syncthreads();
    const int n = 16 * blockIdx.x + (lane >> 2) + (warp / 2) * 8;
#pragma unroll
    for (int h = 0; h < Groups; ++h) {
        const int row = Groups * 8 * blockIdx.y + 8*h + 2*(lane & 3) + (warp & 1);
        if (row >= tokens) continue;
        const float total = (part[0][h][warp][lane] + part[1][h][warp][lane]) +
                            (part[2][h][warp][lane] + part[3][h][warp][lane]);
        if (n < rows) y[row*ld + n] = total;
        else tail[row*(padded-rows) + n-rows] = total;
    }
}

__global__ void output_rows(float* y, const float* tail, const half* svh, int ld, int rows, int padded) {
    __shared__ float sm[128];
    const int i = threadIdx.x, n = blockIdx.x * 128 + i, r = blockIdx.y;
    const float z = n < rows ? y[r*ld + n] : tail[r*(padded-rows) + n-rows];
    const float result = bk::fwht128(z, sm, i) * __half2float(svh[n]);
    if (n < rows) y[r*ld + n] = result;
}
}  // namespace

void exl3_dense(int type, const void* weight, const void* input, bool bf16, float* output, int ld, int tokens,
                int k, int rows, void* scratch, void* stream) {
    if (!exl3_type(type) || k <= 0 || k % 128 || rows <= 0 || tokens <= 0 || ld < rows)
        throw std::invalid_argument("museglimmer: invalid EXL3 product");
    const int padded = exl3_padded(rows);
    const auto* w = static_cast<const uint32_t*>(weight);
    const auto* suh = reinterpret_cast<const half*>(w + size_t(k) * padded * (type - 160) / 64);
    auto st = static_cast<cudaStream_t>(stream);
    const dim3 pre(k / 128, tokens);
    if (bf16)
        input_rows<<<pre, 128, 0, st>>>(static_cast<const __nv_bfloat16*>(input), suh, static_cast<half*>(scratch), k);
    else
        input_rows<<<pre, 128, 0, st>>>(static_cast<const float*>(input), suh, static_cast<half*>(scratch), k);
    const auto* x = static_cast<const uint32_t*>(scratch);
    float* tail = reinterpret_cast<float*>(static_cast<half*>(scratch) + tokens * k);
    const int width = tokens > 16 ? 32 : tokens > 8 ? 16 : 8;
    const dim3 grid(padded / 16, (tokens + width - 1) / width);
    const auto run = [&]<int N>() {
        if (tokens > 16)
            dense<N, 4><<<grid, 128, 0, st>>>(w, x, output, tail, ld, tokens, k, rows, padded);
        else if (tokens > 8)
            dense<N, 2><<<grid, 128, 0, st>>>(w, x, output, tail, ld, tokens, k, rows, padded);
        else
            dense<N, 1><<<grid, 128, 0, st>>>(w, x, output, tail, ld, tokens, k, rows, padded);
    };
    switch (type - 160) {
    case 3: run.template operator()<3>(); break;
    case 4: run.template operator()<4>(); break;
    case 5: run.template operator()<5>(); break;
    case 6: run.template operator()<6>(); break;
    case 7: run.template operator()<7>(); break;
    case 8: run.template operator()<8>(); break;
    }
    output_rows<<<dim3(padded/128, tokens), 128, 0, st>>>(output, tail, suh + k, ld, rows, padded);
}
}  // namespace basalt::models::museglimmer
