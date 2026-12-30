#pragma once
#include <cstdint>

namespace basalt::models::museglimmer {
constexpr bool exl3_type(int t) { return t >= 163 && t <= 168; }
constexpr int exl3_padded(int rows) { return (rows + 127) / 128 * 128; }
constexpr uint64_t exl3_bytes(int t, int k, int rows) {
    return uint64_t(k) * exl3_padded(rows) * (t - 160) / 16 + 2ull * (k + exl3_padded(rows));
}

// Scratch holds tokens * k halves, then tokens * (padded - rows) floats. Input is contiguous BF16 or float, output is strided float.
void exl3_dense(int type, const void* weight, const void* input, bool bf16, float* output, int ld, int tokens,
                int k, int rows, void* scratch, void* stream);
}  // namespace basalt::models::museglimmer
