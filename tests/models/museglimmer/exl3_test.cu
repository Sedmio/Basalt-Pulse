#include "basalt/models/museglimmer/exl3.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;
#define CHECK(call) do { if (auto err = (call); err != cudaSuccess) { std::printf("%s failed: %s\n", #call, cudaGetErrorString(err)); return false; } } while (0)

static void transform(double* v, int width) {
    for (int i = 0; i < width; i += 128) {
        for (int step = 1; step < 128; step *= 2) {
            for (int j = 0; j < 128; ++j) if (!(j & step)) {
                const double a = v[i+j], b = v[i+j+step];
                v[i+j] = a+b;
                v[i+j+step] = a-b;
            }
        }
        for (int j = 0; j < 128; ++j) v[i+j] /= std::sqrt(128.);
    }
}

// Decode the circular bitstream one bit at a time, independently of the GPU window helpers.
static bool trial(int rate, int k, int n) {
    constexpr int tokens = 65;
    const int stride = n + 4, padded = mg::exl3_padded(n);
    const size_t bytes = mg::exl3_bytes(160 + rate, k, n);
    std::mt19937 rng(rate);
    std::vector<uint32_t> weights(bytes / 4);
    for (auto& i : weights) i = rng();
    auto* a = reinterpret_cast<half*>(weights.data() + k * padded * rate / 64);
    auto* b = a + k;
    for (int i = 0; i < k + padded; ++i) a[i] = __float2half(float(int(rng() % 101) - 50) / (i < k ? 2048.f : 48.f));
    std::vector<float> input(tokens * k);
    std::vector<__nv_bfloat16> bf(input.size());
    for (int i = 0; i < k; ++i) input[i] = float(int(rng() % 127) - 63) / 32.f;
    for (int i = 0; i < tokens * k; ++i) {
        input[i] = (i / k == 0 || i / k == 7 || i / k == 16 || i / k == 31 || i / k == 63 || i / k == 64) ? input[i % k] : 0.f;
        bf[i] = __float2bfloat16(input[i]);
    }
    std::vector<double> x(k), y(padded, 0);
    for (int i = 0; i < k; ++i) x[i] = double(input[i]) * __half2float(a[i]);
    transform(x.data(), k);
    for (int it = 0; it < k / 16; ++it) for (int ot = 0; ot < padded / 16; ++ot) {
        const uint32_t* w = weights.data() + (it * padded / 16 + ot) * rate * 4;
        uint32_t state = w[rate*4-1] & 65535;
        int pos = 0;
        for (int t = 0; t < 256; ++t) {
            for (int j = 0; j < (rate + (t & 1)) / 2; ++j, ++pos)
                state = (state * 2 + ((w[pos/32] >> (31-pos%32)) & 1u)) & 65535;
            const uint32_t h = state * 0x83dcd12du;
            const int s = (h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + (h >> 24);
            const float m = __half2float(__float2half((1024.f + s) * 0x1.bb8p-8f - 0x1.4c4p+3f));
            const int row = it*16 + 2*((t/8)%4) + (t&1) + 4*(t&2);
            const int col = ot*16 + t/32 + 2*(t&4);
            y[col] += m*x[row];
        }
    }
    transform(y.data(), padded);
    for (int i = 0; i < n; ++i) y[i] *= __half2float(b[i]);
    void *dw, *dx, *ds;
    float* dy;
    CHECK(cudaMalloc(&dw, bytes));
    CHECK(cudaMalloc(&dx, input.size() * 4));
    CHECK(cudaMalloc(&ds, tokens*(k*2 + 4*(padded-n))));
    CHECK(cudaMalloc(&dy, tokens*stride*4));
    CHECK(cudaMemcpy(dw, weights.data(), bytes, cudaMemcpyHostToDevice));
    std::vector<float> z(tokens*stride);
    std::vector<float> first;
    double worst = 0, scale = 0;
    for (bool use_bf : {false,true}) for (int r : {1,8,16,17,32,64,65}) {
        if (use_bf) { CHECK(cudaMemcpy(dx, bf.data(), input.size()*2, cudaMemcpyHostToDevice)); }
        else { CHECK(cudaMemcpy(dx, input.data(), input.size()*4, cudaMemcpyHostToDevice)); }
        CHECK(cudaMemset(dy, 0, z.size()*4));
        mg::exl3_dense(160+rate, dw, dx, use_bf, dy, stride, r, k, n, ds, nullptr);
        CHECK(cudaMemcpy(z.data(), dy, z.size()*4, cudaMemcpyDeviceToHost));
        if (first.empty()) first.assign(z.begin(), z.begin()+n);
        for (int j = 0; j < tokens; ++j) for (int i = 0; i < stride; ++i) {
            const bool active = j < r && (j == 0 || j == 7 || j == 16 || j == 31 || j == 63 || j == 64) && i < n;
            const float got = z[j*stride+i];
            if (!std::isfinite(got) || got != (active ? first[i] : 0.f)) return false;
            if (active) {
                worst = std::max(worst, std::abs(y[i]-got));
                scale = std::max(scale, std::abs(y[i]));
            }
        }
    }
    CHECK(cudaFree(dw)); CHECK(cudaFree(dx)); CHECK(cudaFree(ds)); CHECK(cudaFree(dy));
    std::printf("EXL3 %g bpw %dx%d max abs %.7g / max ref %.7g = %.7g\n", rate*0.5, k, n, worst, scale, worst / scale);
    return scale > 0 && worst / scale < 0.001;
}
int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    for (int rate = 3; rate <= 8; ++rate)
        if (!trial(rate, rate == 4 ? 6656 : 256, rate == 8 ? 192 : 256)) return 1;
    return 0;
}
