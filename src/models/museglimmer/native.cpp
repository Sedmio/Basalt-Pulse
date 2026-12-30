// Native GGUF projections share the engine's Q8_1 activation and matrix-vector paths.
#include "models/museglimmer/model.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include <cstring>
#include <stdexcept>

namespace basalt::models::museglimmer {
namespace bk = basalt::kernels;

// One contiguous copy per projection, shared by every token in this pass.
const void* Mat::exl3_weight(cudaStream_t st) const {
    if (!transfer) return w;
    const auto bytes = exl3_bytes(type, (int) K, (int) rows);
    if (cudaMemcpyAsync(transfer, host_source, bytes, cudaMemcpyHostToDevice, st) != cudaSuccess)
        throw std::runtime_error("cannot stage EXL3 projection");
    return transfer;
}

// Bring only the token rows in this window into mapped host memory. The graph
// records the transfer and the gather, never a particular prompt's token IDs.
bool MuseGlimmerModel::open_token_rows(const std::string& path, std::string& err) {
    const auto* t = pack_.find("token_embd.weight");
    const auto& g = geo();
    if (!t || t->type != kTypeBF16 || t->shape.size() != 2 || t->shape[0] != (uint64_t) g.n_embd ||
        t->shape[1] != (uint64_t) g.n_vocab || t->bytes != 2ull * g.n_embd * g.n_vocab) {
        err = "EXL3 needs a BF16 token table";
        return false;
    }
    platform::MapOptions opt;
    opt.offset = t->offset;
    opt.bytes = t->bytes;
    opt.shared = true;
    auto mapping = platform::MappedFile::open_ro(path, &err, opt);
    if (!mapping) return false;
    token_map_ = std::move(*mapping);
    const int cap = prompt_chunk(g);
    const size_t table = size_t(cap) * g.n_embd * sizeof(uint16_t);
    void* host = nullptr;
    void* alias = nullptr;
    if (cudaHostAlloc(&host, table + cap * sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess) {
        err = "cannot pin the EXL3 token staging buffer";
        return false;
    }
    host_bufs_.push_back(host);
    if (cudaHostGetDevicePointer(&alias, host, 0) != cudaSuccess) {
        err = "cannot map the EXL3 token staging buffer";
        return false;
    }
    embd_.w = static_cast<uint8_t*>(alias);
    embd_.K = g.n_embd;
    embd_.rows = g.n_vocab;
    embd_.type = kTypeBF16;
    auto* ids = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(host) + table);
    for (int n = 1; n <= cap; ++n)
        token_gathers_.push_back({reinterpret_cast<const uint16_t*>(token_map_.data()), ids,
                                  static_cast<uint16_t*>(host), n, g.n_embd, g.n_vocab});
    return true;
}

void MuseGlimmerModel::token_rows(const int32_t* tokens, int rows, float* out, cudaStream_t stream, bool norm) const {
    if (rows < 1 || (size_t) rows > token_gathers_.size()) throw std::runtime_error("invalid token staging batch");
    const auto& job = token_gathers_[rows - 1];
    const auto gather = [](void* data) {
        const auto& work = *static_cast<const TokenRows*>(data);
        for (int i = 0; i < work.rows; ++i) {
            const int id = work.ids[i];
            uint16_t* dst = work.buffer + i * work.width;
            if (id >= 0 && id < work.vocab)
                std::memcpy(dst, work.table + size_t(id) * work.width, work.width * sizeof(uint16_t));
            else std::memset(dst, 0, work.width * sizeof(uint16_t));
        }
    };
    if (cudaMemcpyAsync(job.ids, tokens, rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaLaunchHostFunc(stream, gather, const_cast<TokenRows*>(&job)) != cudaSuccess)
        throw std::runtime_error("cannot enqueue EXL3 token gather");
    bk::to_f32(reinterpret_cast<const uint16_t*>(embd_.w), out, rows * job.width, stream);
    if (norm) bk::rms_norm_weighted(out, nullptr, rows, job.width, geo().rms_eps, stream);
}

void embedding_rows(const Mat& m, const int32_t* ids, int rows, float eps, float* out, cudaStream_t st, bool norm) {
    if (!m.native()) return embed_rows(m.w, m.scale, m.rows, ids, rows, (int) m.K, eps, out, st, norm);
    bk::iq_embed_rows(m.type, m.w, bk::iq_row_bytes(m.type, m.K), ids, rows, m.K, out, st);
    if (norm) bk::rms_norm_weighted(out, nullptr, rows, m.K, eps, st);
}

namespace {
const void* pack(const void* act, int64_t K, int rows, float* tmp, cudaStream_t st) {
    bk::to_f32(static_cast<const uint16_t*>(act), tmp, K * rows, st);
    void* q = tmp + K * rows;
    bk::quantize_q8_1_rows(tmp, rows, K, q, st);
    return q;
}

void product(const Mat& m, const void* q, float* y, int rows, cudaStream_t st) {
    if (bk::native_mmvq_supported(m.type))
        bk::native_mmvq(m.type, m.w, q, y, (int) m.K, (int) m.rows, rows, st);
    else
        bk::iq_mmvq(m.type, m.w, q, y, (int) m.K, (int) m.rows, rows, st);
    if (m.gguf_scale != 1.0f) bk::scale_inplace(y, m.rows * rows, m.gguf_scale, st);
}
}  // namespace

void native_product(const Mat& m, const void* act, float* y, int rows, const bk::wgemm::Workspace& ws, cudaStream_t st) {
    if (m.exl3()) return exl3_dense(m.type, m.exl3_weight(st), act, true, y, (int) m.rows, rows, (int) m.K, (int) m.rows, ws.partial, st);
    product(m, pack(act, m.K, rows, ws.partial, st), y, rows, st);
}

void native_swiglu(const Mat& gate, const Mat& up, const void* act, void* bf16, float* y, int rows,
                   const bk::wgemm::Workspace& ws, cudaStream_t st) {
    float* g = ws.partial;
    float* u = g + gate.rows * rows;
    float* tmp = u + gate.rows * rows;
    if (gate.exl3()) {
        for (const Mat* m : {&gate, &up})
            exl3_dense(m->type, m->exl3_weight(st), act, true, m == &gate ? g : u, (int) m->rows, rows, (int) m->K, (int) m->rows, tmp, st);
    } else {
        const void* q = pack(act, gate.K, rows, tmp, st);
        product(gate, q, g, rows, st);
        product(up, q, u, rows, st);
    }
    if (bf16) bk::swiglu_bf16(g, u, bf16, rows, gate.rows, gate.rows, st);
    else bk::swiglu_scaled(g, u, nullptr, nullptr, y, rows, gate.rows, gate.rows, st);
}
}  // namespace basalt::models::museglimmer
