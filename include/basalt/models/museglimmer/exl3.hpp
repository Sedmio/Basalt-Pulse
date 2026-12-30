#pragma once
#include <cstdint>

namespace basalt::models::museglimmer {
constexpr bool exl3_type(int t) { return t >= 163 && t <= 168; }
constexpr int exl3_padded(int rows) { return (rows + 127) / 128 * 128; }
constexpr uint64_t exl3_bytes(int t, int k, int rows) {
    return uint64_t(k) * exl3_padded(rows) * (t - 160) / 16 + 2ull * (k + exl3_padded(rows));
}

// Rearrange the packed input tiles once. Each of four warps owns a contiguous
// range of tile pairs. Both scale vectors retain their original ordering.
void exl3_pair_tiles(int type, const void* src, void* dst, int k, int rows, void* stream);

// Permute a wide trellis in place. The temporary need only hold one
// 8-byte lane of every input-tile / output-pair combination.
void exl3_reorder_bounded(int type, void* data, int k, int rows, void* scratch, uint64_t scratch_bytes, void* stream);

// Combine the separate Q, gate, K and V products or the two MLP inputs.
// Each matrix keeps its own input transform. Buffers for the four attention
// outputs are consecutive. The MLP writes the BF16 SwiGLU result directly.
void exl3_qgkv(int type, const void* q, const void* gate, const void* key, const void* value, const void* input,
               float* output, int tokens, int k, int qd, int kd, void* scratch, void* stream);
void exl3_swiglu(int type, const void* gate, const void* up, const void* input, void* output, int tokens, int k,
                 int width, void* scratch, void* stream);

// Scratch holds tokens * k halves, then tokens * (padded - rows) floats. Input is contiguous BF16 or float, output is strided float.
void exl3_dense(int type, const void* weight, const void* input, bool bf16, float* output, int ld, int tokens,
                int k, int rows, void* scratch, void* stream, float multiplier = 1.f, float softcap = 0.f);
}  // namespace basalt::models::museglimmer
