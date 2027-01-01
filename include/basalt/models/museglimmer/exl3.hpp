#pragma once
#include <cstdint>

namespace basalt::models::museglimmer {
constexpr bool exl3_type(int t) { return t >= 163 && t <= 168; }
constexpr int exl3_padded(int rows) { return (rows + 127) / 128 * 128; }
constexpr uint64_t exl3_bytes(int t, int k, int rows) {
    return uint64_t(k) * exl3_padded(rows) * (t - 160) / 16 + 2ull * (k + exl3_padded(rows));
}

struct Exl3Tail {
    const void* data = nullptr;
    int first_row = 0;
    uint64_t prefix_bytes(int type, int k) const { return uint64_t(first_row) * k * (type - 160) / 16; }
};

inline const uint16_t* exl3_suh_ptr(int type, const void* weight, int k, int rows, Exl3Tail res = {}) {
    const int padded = exl3_padded(rows);
    const auto* base = res.data ? static_cast<const uint32_t*>(res.data) : static_cast<const uint32_t*>(weight);
    return reinterpret_cast<const uint16_t*>(base + size_t(k) * (padded - res.first_row) * (type - 160) / 64);
}

// Rearrange the packed input tiles once. Each of four warps owns a contiguous
// range of tile pairs. Both scale vectors retain their original ordering.
void exl3_pair_tiles(int type, const void* src, void* dst, int k, int rows, void* stream);

// Permute a wide trellis in place. The temporary need only hold one
// 8-byte lane of every input-tile / output-pair combination.
void exl3_reorder_bounded(int type, void* data, int k, int rows, void* scratch, uint64_t scratch_bytes, void* stream);

struct Exl3Projection {
    int type;
    const void* weight;
};

// Combine the separate Q, gate, K and V products or the two MLP inputs.
// Each matrix keeps its own bitrate and input transform. Buffers for the four attention
// outputs are consecutive. The MLP writes the BF16 SwiGLU result directly.
void exl3_qgkv(Exl3Projection q, Exl3Projection gate, Exl3Projection key, Exl3Projection value,
               const void* input, float* output, int tokens, int k, int qd, int kd, void* scratch, void* stream);
void exl3_swiglu(Exl3Projection gate, Exl3Projection up, const void* input, void* output, int tokens,
                 int k, int width, void* scratch, void* stream);

// Fused decode gate+up + SwiGLU + down input Hadamard/pack directly into `packed_down` (half[tokens * width]).
void exl3_swiglu_pack_down(Exl3Projection gate, Exl3Projection up, const uint16_t* down_suh,
                           const void* input, void* packed_down, int tokens, int k, int width,
                           void* scratch, void* stream);

// Fused post-projection sublayer tail for 6656-wide EXL3 projections (w.o and w.down):
// sums Split-K partials (decode) or scales INT32 GEMM output (prefill), applies fwht128*svh,
// optional directional ablation, post-sublayer RMSNorm + residual add into x, and optional next RMSNorm (-> act BF16 or xn FP32).
struct Exl3Post {
    float* x = nullptr;
    const float* n_post = nullptr;
    float eps_post = 1e-8f;
    const float* next_w = nullptr;
    float eps = 1e-5f;
    void* act = nullptr;
    float* xn = nullptr;
    const float* ablate_dir = nullptr;
    float ablate_scale = 0.0f;
};

// Decode dense EXL3 product when `packed_input` is already Hadamard-transformed and frag-packed FP16.
// When `post` is non-null and Split-K applies, fuses output_rows_splitk + ablate + add_norm + next norm directly
// without touching `output` (returns true); otherwise writes `output` and returns false.
bool exl3_dense_prepped(int type, const void* weight, const void* packed_input, float* output, int ld,
                        int tokens, int k, int rows, void* scratch, void* stream, Exl3Tail resident = {},
                        const Exl3Post* post = nullptr);

// DFlash only. The optional second matrix fuses SwiGLU and writes
// BF16 activations. Allocate rows * tokens floats per matrix for the
// output and tokens * (k + sizeof(float)) bytes per matrix for scratch.
void exl3_draft_product(int type, const void* weight, const void* input, float* output, int tokens,
                        int k, int rows, void* scratch, void* stream,
                        const void* up = nullptr, void* activated = nullptr);

// DFlash paired equal-shape projection (e.g., K and V): single prepare_i8 + single grid launch.
void exl3_draft_pair(int type, const void* wa, const void* wb, const void* input,
                     float* ya, float* yb, int tokens, int k, int rows, void* scratch, void* stream);

// DFlash lm_head projection in INT8 (supports rows != padded, e.g. 202048 -> 202112).
void exl3_draft_head(int type, const void* weight, const void* input, float* output, int ld,
                     int tokens, int k, int rows, void* scratch, void* stream);

// The optional INT8 path is only for full, non-final FP32 input
// chunks selected by PromptPath. Its packed input and row scales fit
// inside the same scratch. All other callers use the FP32 accumulator.
// Scratch holds tokens * k halves, then tokens * (padded - rows) floats. Input is contiguous BF16 or float, output is strided float.
void exl3_dense(int type, const void* weight, const void* input, bool bf16, float* output, int ld, int tokens,
                int k, int rows, void* scratch, void* stream, float multiplier = 1.f, float softcap = 0.f,
                Exl3Tail resident = {}, bool prompt_int8 = false);

// L2-resident EXL3 dequant -> INT8 strip + cublasLt INT8 GEMM (zero extra VRAM; uses caller's dead buffer w_buf >= 16.6 MiB).
// When `post` is non-null (and L2-strip path runs with rows==6656), fuses output_rows_i32 + ablate + add_norm + next norm.
bool exl3_prompt_dense_i8(Exl3Projection proj, const float* input, float* output, int ld,
                          int tokens, int k, int rows, void* scratch, void* w_buf, void* stream,
                          Exl3Tail resident = {}, const Exl3Post* post = nullptr);

// Fused INT8 prompt MLP: paired rotate_i8(gate, up) + L2-strip dequant/cublasLt(gate, up) +
// single-pass i32->fwht->SwiGLU->rotate_i8(down) + L2-strip dequant/cublasLt(down) (+ optional fused post-sublayer).
void exl3_prompt_mlp_i8(Exl3Projection gate, Exl3Projection up, Exl3Projection down,
                        const float* input, float* gate_buf, float* up_buf, float* output,
                        int tokens, int k, int ff, void* scratch, void* w_buf, void* stream,
                        Exl3Tail down_resident = {}, const Exl3Post* post = nullptr);

// Paired INT8 prompt Q/Gate/K/V via L2-strip dequant/cublasLt.
void exl3_prompt_qgkv_i8(Exl3Projection q, Exl3Projection gate, Exl3Projection key, Exl3Projection value,
                         const float* input, float* output, int ld, int tokens, int k, int qd, int kd,
                         void* scratch, void* w_buf, void* stream);
}  // namespace basalt::models::museglimmer
