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
    constexpr int tokens = 256;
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
        input[i] = (i / k == 0 || i / k == 7 || i / k == 16 || i / k == 31 || i / k == 63 || i / k == 64 || i / k == 129 || i / k == 224 || i / k == 255) ? input[i % k] : 0.f;
        bf[i] = __float2bfloat16(input[i]);
    }
    std::vector<double> x(k), y(padded, 0);
    for (int i = 0; i < k; ++i) x[i] = double(input[i]) * __half2float(a[i]);
    transform(x.data(), k);
    std::vector<double> y8(padded, 0), x8(k);
    double max_x = 0.0;
    for (const double f : x) max_x = std::max(max_x, std::abs(f));
    const double factor = max_x > 0 ? max_x / 127.0 : 1.;
    for (int i = 0; i < k; ++i) x8[i] = std::nearbyint(x[i] / factor);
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
            y8[col] += ((s >> 2) - 127) * x8[row];
        }
    }
    transform(y8.data(), padded);
    for (int j = 0; j < n; ++j) y8[j] *= factor * double(4.f * 0x1.bb8p-8f) * __half2float(b[j]);
    transform(y.data(), padded);
    for (int i = 0; i < n; ++i) y[i] *= __half2float(b[i]);
    void *dw, *dx, *ds;
    float* dy;
    CHECK(cudaMalloc(&dw, bytes));
    CHECK(cudaMalloc(&dx, input.size() * 4));
    CHECK(cudaMalloc(&ds, tokens*(k*2 + 4*(padded-n))));
    CHECK(cudaMalloc(&dy, tokens*stride*4));
    CHECK(cudaMemcpy(dw, weights.data(), bytes, cudaMemcpyHostToDevice));
    {
        const size_t payload = size_t(k) * padded * rate / 16;
        void* staged;
        CHECK(cudaMalloc(&staged, payload));
        mg::exl3_pair_tiles(160 + rate, dw, staged, k, n, nullptr);
        std::vector<uint32_t> paired(payload / 4), striped(payload / 4);
        CHECK(cudaMemcpy(paired.data(), staged, payload, cudaMemcpyDeviceToHost));
        for (int lanes : {1, 5}) {
            CHECK(cudaMemcpy(dw, weights.data(), bytes, cudaMemcpyHostToDevice));
            const size_t temp = size_t(k / 16) * (padded / 32) * 8 * lanes;
            mg::exl3_reorder_bounded(160 + rate, dw, k, n, staged, temp, nullptr);
            CHECK(cudaMemcpy(striped.data(), dw, payload, cudaMemcpyDeviceToHost));
            if (striped != paired) return false;
        }
        CHECK(cudaFree(staged));
    }
    std::vector<float> z(tokens*stride);
    if (n == padded && (k == 256 || k == 4096 || k == 6656 || k == 19968)) {
        CHECK(cudaMemcpy(dx, bf.data(), input.size() * 2, cudaMemcpyHostToDevice));
        std::vector<float> baseline;
        double max_abs = 0., max_ref = 0.;
        for (int r : {1, 7, 8, 9, 15, 16}) {
            mg::exl3_draft_product(160 + rate, dw, dx, dy, r, k, n, ds, nullptr);
            CHECK(cudaMemcpy(z.data(), dy, n * r * sizeof(float), cudaMemcpyDeviceToHost));
            if (baseline.empty()) baseline.assign(z.begin(), z.begin() + n);
            for (int i = 0; i < n * r; ++i) {
                const int m = i / n, j = i % n;
                const double expected = (m == 0 || m == 7) ? y8[j] : 0.;
                if (z[i] != ((m == 0 || m == 7) ? baseline[j] : 0.f)) return false;
                max_ref = std::max(max_ref, std::abs(expected));
                max_abs = std::max(max_abs, std::abs(z[i] - expected));
            }
        }
        std::printf("draft INT8 bits %.1f K=%d N=%d max abs %.7g / max ref %.7g = %.7g\n",
                    rate * 0.5, k, n, max_abs, max_ref, max_abs / max_ref);
        if (max_abs > 0.001 * max_ref + 0.00001) return false;
    }
    if (n == padded && (k == 4096 || k == 6656 || k == 19968)) {
        CHECK(cudaMemcpy(dx, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<float> full;
        for (int split : {0, 32, padded}) {
            const size_t cut = size_t(split) * k * rate / 16;
            void* suffix = nullptr;
            if (cut) {
                CHECK(cudaMalloc(&suffix, bytes - cut));
                CHECK(cudaMemcpy(suffix, static_cast<const uint8_t*>(dw) + cut, bytes - cut, cudaMemcpyDeviceToDevice));
            }
            CHECK(cudaMemset(dy, 0, z.size() * sizeof(float)));
            mg::exl3_dense(160 + rate, dw, dx, false, dy, stride, tokens, k, n, ds, nullptr, 1.f, 0.f,
                           {suffix, split}, true);
            CHECK(cudaMemcpy(z.data(), dy, z.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (suffix) CHECK(cudaFree(suffix));
            if (!split) full = z;
            if (full != z) return false;
        }
        for (int row = 0; row < tokens; ++row) for (int i = 0; i < stride; ++i) {
            const bool active = row == 0 || row == 7 || row == 16 || row == 31 || row == 63 || row == 64 || row == 129 || row == 224 || row == 255;
            const double want = active && i < n ? y8[i] : 0.;
            const double actual = full[row * stride + i];
            if (!std::isfinite(actual) || std::abs(want - actual) > 1e-4) return false;
        }
    }
    std::vector<float> first;
    double worst = 0, scale = 0;
    for (bool use_bf : {false,true}) for (int r : {1,8,16,17,32,64,65}) {
        if (use_bf) { CHECK(cudaMemcpy(dx, bf.data(), input.size()*2, cudaMemcpyHostToDevice)); }
        else { CHECK(cudaMemcpy(dx, input.data(), input.size()*4, cudaMemcpyHostToDevice)); }
        CHECK(cudaMemset(dy, 0, z.size()*4));
        mg::exl3_dense(160+rate, dw, dx, use_bf, dy, stride, r, k, n, ds, nullptr);
        CHECK(cudaMemcpy(z.data(), dy, z.size()*4, cudaMemcpyDeviceToHost));
        // Exercise both independently allocated ranges, including an
        // all-staged trellis with only the scale vectors resident.
        for (int split : {32, padded}) {
            const size_t offset = size_t(split) * k * rate / 16;
            void *prefix, *suffix;
            CHECK(cudaMalloc(&prefix, offset));
            CHECK(cudaMalloc(&suffix, bytes - offset));
            CHECK(cudaMemcpy(prefix, dw, offset, cudaMemcpyDeviceToDevice));
            CHECK(cudaMemcpy(suffix, static_cast<const unsigned char*>(dw) + offset, bytes - offset, cudaMemcpyDeviceToDevice));
            CHECK(cudaMemset(dy, 0, z.size()*4));
            mg::exl3_dense(160 + rate, prefix, dx, use_bf, dy, stride, r, k, n, ds, nullptr, 1.f, 0.f, {suffix, split});
            std::vector<float> split_result(z.size());
            CHECK(cudaMemcpy(split_result.data(), dy, z.size()*4, cudaMemcpyDeviceToHost));
            CHECK(cudaFree(prefix));
            CHECK(cudaFree(suffix));
            if (split_result != z) return false;
        }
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
// Compare the grouped kernels to independent calls with different input and
// output scales. Include partial final rows and two narrower KV projections.
__global__ void reference_swiglu(const float* g, __nv_bfloat16* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(g[i] / (1.0f + expf(-g[i])) * g[i + n]);
}

static bool group_trial(int rate) {
    const int k = rate == 4 ? 6656 : 512;
    constexpr int q = 384, kv = 128, max_t = 16, width = 2 * q + 2 * kv;
    std::mt19937 rand(142 + rate);
    void* weight[4];
    for (int j = 0; j < 4; ++j) {
        const int n = j < 2 ? q : kv;
        const size_t bytes = mg::exl3_bytes(160 + rate, k, n);
        std::vector<uint32_t> data(bytes / 4);
        for (auto& i : data) i = rand();
        auto* scale = reinterpret_cast<half*>(data.data() + k * n * rate / 64);
        for (int i = 0; i < k + n; ++i) scale[i] = __float2half(float(rand() % 128 + 1) / (i < k ? 2048.f : 96.f));
        CHECK(cudaMalloc(&weight[j], bytes));
        CHECK(cudaMemcpy(weight[j], data.data(), bytes, cudaMemcpyHostToDevice));
    }
    std::vector<__nv_bfloat16> input(max_t * k);
    for (auto& v : input) v = __float2bfloat16(float(int(rand() % 257) - 128) / 64.f);
    __nv_bfloat16 *x, *h, *ref;
    float *out, *one, *work;
    CHECK(cudaMalloc(&x, input.size() * 2));
    CHECK(cudaMemcpy(x, input.data(), input.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&h, max_t * q * 2));
    CHECK(cudaMalloc(&ref, max_t * q * 2));
    CHECK(cudaMalloc(&one, max_t * width * 4));
    CHECK(cudaMalloc(&out, max_t * width * 4));
    CHECK(cudaMalloc(&work, max_t * (2 * q + k) * 4));
    for (int t : {1, 7, 8, 9, 15, 16}) {
        int base = 0;
        for (int j = 0; j < 4; ++j) {
            const int n = j < 2 ? q : kv;
            mg::exl3_dense(160 + rate, weight[j], x, true, one + base, n, t, k, n, work, nullptr);
            base += n * t;
        }
        mg::exl3_qgkv(160 + rate, weight[0], weight[1], weight[2], weight[3], x, out, t, k, q, kv, work, nullptr);
        std::vector<uint32_t> have(t * width), want(t * width);
        CHECK(cudaMemcpy(have.data(), out, have.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(want.data(), one, want.size() * 4, cudaMemcpyDeviceToHost));
        if (have != want) return false;
        reference_swiglu<<<(t * q + 255) / 256, 256>>>(one, ref, t * q);
        mg::exl3_swiglu(160 + rate, weight[0], weight[1], x, h, t, k, q, work, nullptr);
        have.resize(t * q / 2);
        want.resize(have.size());
        CHECK(cudaMemcpy(have.data(), h, have.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(want.data(), ref, want.size() * 4, cudaMemcpyDeviceToHost));
        if (have != want) return false;
        if (k == 6656) {
            // Different random inputs in every lane, including the second
            // eight rows. Check both draft matrices against separate calls.
            for (int j = 0; j < 2; ++j)
                mg::exl3_draft_product(160 + rate, weight[j], x, one + j * t * q, t, k, q, work, nullptr);
            reference_swiglu<<<(t * q + 255) / 256, 256>>>(one, ref, t * q);
            mg::exl3_draft_product(160 + rate, weight[0], x, out, t, k, q, work, nullptr, weight[1], h);
            CHECK(cudaMemcpy(have.data(), h, have.size() * 4, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(want.data(), ref, want.size() * 4, cudaMemcpyDeviceToHost));
            if (have != want) return false;
        }
    }
    for (void* w : weight) CHECK(cudaFree(w));
    CHECK(cudaFree(x)); CHECK(cudaFree(h)); CHECK(cudaFree(ref));
    CHECK(cudaFree(out)); CHECK(cudaFree(one)); CHECK(cudaFree(work));
    return true;
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    for (int rate = 3; rate <= 8; ++rate)
        if (!group_trial(rate) || !trial(rate, rate == 4 ? 6656 : 256, rate == 8 ? 192 : 256)) return 1;
    if (!trial(3, 19968, 256) || !trial(6, 4096, 256) || !trial(8, 6656, 256)) return 1;
    if (!trial(5, 6656, 384) || !trial(7, 6656, 256)) return 1;
    if (!trial(3, 384, 128) || !trial(8, 128, 192)) return 1;
    return 0;
}
