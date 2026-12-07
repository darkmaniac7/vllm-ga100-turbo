#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
int ga100_turbo_probe_current_device(
    char* bdf_buf, int bdf_buf_len, int32_t* numa_out, uint32_t* device_id_out, uint64_t* root_hash_out);

void* ga100_turbo_create(
    uint32_t rank,
    uint32_t tp,
    const char* session_cstr,
    uint32_t numa_mask,
    uint32_t my_numa,
    uint32_t dual_numa,
    int32_t s0_numa_node,
    int32_t s1_numa_node,
    uint32_t is_s0_creator,
    uint32_t is_s1_creator,
    uint32_t alloc_p2p,
    uint8_t* ipc_handle_out);

int ga100_turbo_connect(
    void* comm_ptr,
    const char* session_cstr,
    int32_t s0_numa_node,
    int32_t s1_numa_node,
    const uint8_t* all_ipc_handles,
    uint32_t p2p_decode_max_tokens,
    uint32_t enable_p2p_prefill);

void ga100_turbo_set_p2p_mode(void* comm_ptr, uint32_t p2p_decode_max_tokens, uint32_t use_p2p_prefill);
void ga100_turbo_set_mcta_mode(void* comm_ptr, uint32_t mcta_fused, uint32_t mcta_ar);
void ga100_turbo_set_coop_caps(void* comm_ptr, uint32_t max_coop_sys, uint32_t max_coop_p2p);
int ga100_turbo_get_dispatch_info(
    void* comm_ptr, uint32_t* last_path_out, uint32_t* max_coop_sys_out, uint32_t* max_coop_p2p_out);
int ga100_turbo_set_mcta_seq_for_test(void* comm_ptr, uint32_t seq_sys, uint32_t seq_p2p);

int ga100_turbo_allreduce_bf16(
    void* comm_ptr, uint64_t src_va, uint64_t dst_va, uint32_t num_tokens, uint32_t dim, void* stream);

int ga100_turbo_fused_ar_rms_bf16(
    void* comm_ptr,
    uint64_t src_va,
    uint64_t dst_va,
    uint64_t res_va,
    uint64_t gamma_va,
    uint32_t num_tokens,
    uint32_t dim,
    uint32_t flags,
    float eps,
    void* stream);

void ga100_turbo_destroy(void* comm_ptr);
}

namespace ga100_turbo {
extern "C" void launch_ga100_marlin_moe_decode(
    const void* hidden_states,
    const void* w1,
    const void* w1_scale,
    const void* w2,
    const void* w2_scale,
    const void* topk_ids,
    const void* topk_weights,
    void* inter_buf,
    void* final_out,
    int B,
    int K,
    int N,
    int top_k,
    float swiglu_limit,
    int mul_input_weight,
    int mul_output_weight,
    cudaStream_t stream);

extern "C" void launch_ga100_marlin_linear_decode(
    const void* X,
    const void* W,
    const void* S,
    const void* bias,
    void* Y,
    int B,
    int K,
    int N,
    cudaStream_t stream);

extern "C" void launch_ga100_bf16_gemv(
    const void* X,
    const void* W,
    const void* bias,
    void* Y,
    int B,
    int K,
    int N,
    cudaStream_t stream);
extern "C" void launch_ga100_moe_decode_v2(
    const void* hidden_states, const void* w1, const void* w1_scale, const void* w2, const void* w2_scale,
    const void* topk_ids, const void* topk_weights, void* gu_acc, void* out_acc, void* out,
    int B, int K, int N, int top_k, float swiglu_limit, int mul_input_weight, int mul_output_weight,
    cudaStream_t stream);

extern "C" void launch_ga100_q8_quantize_weight(
    const void* W, void* Q, void* S, int64_t N, int64_t K, cudaStream_t stream);

extern "C" void launch_ga100_moe_decode_v3(
    const void* hidden_states, const void* w1, const void* w1_scale, const void* w2, const void* w2_scale,
    const void* topk_ids, const void* topk_weights, void* gu_acc, void* inter_h, void* out_acc, void* out,
    int B, int K, int N, int top_k, float swiglu_limit, int mul_input_weight, int mul_output_weight,
    int use_noatomic_w2, cudaStream_t stream);

extern "C" int launch_ga100_q8_shared_expert(
    const void* X, const void* Q_gu, const void* S_gu, const void* W_sg,
    const void* Q_dn, const void* S_dn, void* Mid, void* Sg, void* Y,
    int B, int K, int M, float swiglu_limit, cudaStream_t stream);

extern "C" void launch_ga100_topk8_256_softmax(
    const void* gating, void* topk_weights, void* topk_ids, int B, int renormalize, cudaStream_t stream);

extern "C" void launch_ga100_q6_quantize_weight(
    const void* W, void* QL, void* QH, void* S, int64_t N, int64_t K, cudaStream_t stream);

extern "C" int launch_ga100_q6_gemv(
    const void* X, const void* QL, const void* QH, const void* S, const void* bias, void* Y,
    int B, int K, int N, int rows_per_cta, cudaStream_t stream);

extern "C" int launch_ga100_q8_gemv(
    const void* X, const void* Q, const void* S, const void* bias, void* Y,
    int B, int K, int N, int rows_per_cta, cudaStream_t stream);

extern "C" int launch_ga100_q8_gemv_split2(
    const void* X, const void* Q, const void* S, void* Y1, void* Y2,
    int B, int K, int N_total, int N1, int rows_per_cta, cudaStream_t stream);

extern "C" void* ga100_ring_create(
    int rank, int world_size, int decode_max_bytes,
    int ring_pos, int ring_next, int hier_next, int hier_xpeer, int enable_hier2d,
    int rd_peer0, int rd_peer1, int rd_peer2,
    uint8_t* rd_ipc_out, uint8_t* ring_ipc_out, uint8_t* hier_ipc_out);

extern "C" int ga100_ring_connect(
    void* ptr, const uint8_t* rd_ipcs, const uint8_t* ring_ipcs, const uint8_t* hier_ipcs);

extern "C" void ga100_ring_destroy(void* ptr);

extern "C" int ga100_ring_allreduce_bf16(
    void* ptr, const void* inp, void* out, int nbytes, int mode, cudaStream_t stream);

extern "C" int ga100_ring_allreduce_rmsnorm_bf16(
    void* ptr, const void* inp, void* residual_inout, const void* weight, void* out,
    int rows, int hidden, float eps, int gemma_mode, cudaStream_t stream);

extern "C" int ga100_fp8_prefill_mqa_logits_f32(
    const uint8_t* q_ptr, const uint8_t* k_ptr, const float* kscale_ptr,
    const float* w_ptr, const int32_t* ks_ptr, const int32_t* ke_ptr,
    float* out_ptr, int M, int N, int H, int D,
    int64_t stride_qm, int64_t stride_qh, int64_t stride_wm, int64_t stride_om,
    int tiles_per_prog, int variant, int num_sms, cudaStream_t stream);

extern "C" int ga100_fp8_paged_mqa_logits_f32(
    const void* q_u8, const void* kv_u8, const void* weights_f32,
    const void* ctx_i32, const void* bt_i32,
    void* out_f32, void* page_max_f32, void* page_min_f32,
    int B, int next_n, int H, int D, int block_size,
    int max_model_len, int n_tiles_cap,
    int64_t stride_qb, int64_t stride_qt, int64_t stride_qh,
    int64_t stride_wm, int64_t stride_ctx_b, int64_t stride_ctx_t,
    int64_t stride_bt, int64_t page_bytes, cudaStream_t stream);

extern "C" int ga100_dsa_block_pruned_topk_i32(
    const void* logits_f32, const void* page_max_f32, const void* page_min_f32,
    const void* ctx_i32, void* out_idx_i32,
    int num_rows, int max_model_len, int n_tiles_cap, int topk, cudaStream_t stream);

extern "C" int ga100_dsa_decode_logits_v6(
    const void* q_u8, const void* kv_u8, const void* weights_f32, const void* ctx_i32,
    const void* bt_i32, void* out_f32, int num_rows, int H, int D, int block_size,
    int max_model_len, int n_tiles_cap, int num_pages, int skip_ctx,
    int64_t stride_qb, int64_t stride_qh, int64_t stride_wm, int64_t stride_ctx,
    int64_t stride_bt, int64_t page_bytes, int num_sms, int ctas_n_override, int variant,
    cudaStream_t stream);

extern "C" int ga100_dsa_decode_topk_v6_workspace_words(int max_len);

extern "C" int ga100_dsa_decode_topk_v6(
    const void* logits_f32, const void* starts_i32, const void* ends_i32, void* out_idx_i32,
    void* workspace_i32, int num_rows, int64_t stride0, int max_len, int topk, int num_sms, int mode,
    cudaStream_t stream);
} // namespace ga100_turbo

static void* g_active_tp_comm = nullptr;
static void* g_active_ring_comm = nullptr;

static std::tuple<std::string, int64_t, int64_t, int64_t> probe_current_device() {
    char bdf[64] = {0};
    int32_t numa = 0;
    uint32_t dev_id = 0;
    uint64_t rhash = 0;
    int rc = ga100_turbo_probe_current_device(bdf, sizeof(bdf), &numa, &dev_id, &rhash);
    TORCH_CHECK(rc == 0, "ga100_turbo_probe_current_device failed rc=", rc);
    return {std::string(bdf), static_cast<int64_t>(numa), static_cast<int64_t>(dev_id), static_cast<int64_t>(rhash)};
}

static std::tuple<int64_t, std::vector<int64_t>> create_comm(
    int64_t rank,
    int64_t tp,
    const std::string& session,
    int64_t numa_mask,
    int64_t my_numa,
    bool dual_numa,
    int64_t s0_numa_node,
    int64_t s1_numa_node,
    bool is_s0_creator,
    bool is_s1_creator,
    bool alloc_p2p) {
    uint8_t ipc_raw[64] = {0};
    void* ptr = ga100_turbo_create(
        static_cast<uint32_t>(rank),
        static_cast<uint32_t>(tp),
        session.c_str(),
        static_cast<uint32_t>(numa_mask),
        static_cast<uint32_t>(my_numa),
        dual_numa ? 1u : 0u,
        static_cast<int32_t>(s0_numa_node),
        static_cast<int32_t>(s1_numa_node),
        is_s0_creator ? 1u : 0u,
        is_s1_creator ? 1u : 0u,
        alloc_p2p ? 1u : 0u,
        ipc_raw);
    TORCH_CHECK(ptr != nullptr, "ga100_turbo_create failed");
    std::vector<int64_t> ipc_vec(64);
    for (int i = 0; i < 64; ++i) ipc_vec[i] = static_cast<int64_t>(ipc_raw[i]);
    return {reinterpret_cast<int64_t>(ptr), ipc_vec};
}

static void connect_comm(
    int64_t handle,
    const std::string& session,
    int64_t s0_numa_node,
    int64_t s1_numa_node,
    const std::vector<int64_t>& flat_ipc_handles,
    int64_t p2p_decode_max_tokens,
    bool enable_p2p_prefill,
    bool set_active_tp) {
    std::vector<uint8_t> raw;
    const uint8_t* ipc_ptr = nullptr;
    if (!flat_ipc_handles.empty()) {
        raw.resize(flat_ipc_handles.size());
        for (size_t i = 0; i < flat_ipc_handles.size(); ++i) {
            raw[i] = static_cast<uint8_t>(flat_ipc_handles[i] & 0xFF);
        }
        ipc_ptr = raw.data();
    }
    int rc = ga100_turbo_connect(
        reinterpret_cast<void*>(handle),
        session.c_str(),
        static_cast<int32_t>(s0_numa_node),
        static_cast<int32_t>(s1_numa_node),
        ipc_ptr,
        static_cast<uint32_t>(p2p_decode_max_tokens),
        enable_p2p_prefill ? 1u : 0u);
    TORCH_CHECK(rc == 0, "ga100_turbo_connect failed rc=", rc);
    if (set_active_tp) {
        g_active_tp_comm = reinterpret_cast<void*>(handle);
    }
}

static void set_p2p_mode(int64_t handle, int64_t p2p_decode_max_tokens, bool prefill_p2p) {
    ga100_turbo_set_p2p_mode(
        reinterpret_cast<void*>(handle), static_cast<uint32_t>(p2p_decode_max_tokens), prefill_p2p ? 1u : 0u);
}

static void set_mcta_mode(int64_t handle, bool mcta_fused, bool mcta_ar) {
    ga100_turbo_set_mcta_mode(
        reinterpret_cast<void*>(handle), mcta_fused ? 1u : 0u, mcta_ar ? 1u : 0u);
}

static void set_coop_caps(int64_t handle, int64_t max_coop_sys, int64_t max_coop_p2p) {
    ga100_turbo_set_coop_caps(
        reinterpret_cast<void*>(handle),
        static_cast<uint32_t>(max_coop_sys),
        static_cast<uint32_t>(max_coop_p2p));
}

static std::tuple<std::string, int64_t, int64_t> get_dispatch_info(int64_t handle) {
    uint32_t path = 0, coop_sys = 0, coop_p2p = 0;
    int rc = ga100_turbo_get_dispatch_info(
        reinterpret_cast<void*>(handle), &path, &coop_sys, &coop_p2p);
    TORCH_CHECK(rc == 0, "ga100_turbo_get_dispatch_info failed rc=", rc);
    const char* name = "none";
    switch (path) {
        case 1: name = "1cta_sysmem"; break;
        case 2: name = "1cta_p2p"; break;
        case 3: name = "mcta_sysmem"; break;
        case 4: name = "mcta_p2p"; break;
        default: break;
    }
    return {std::string(name), static_cast<int64_t>(coop_sys), static_cast<int64_t>(coop_p2p)};
}

static void set_mcta_seq_for_test(int64_t handle, int64_t seq_sys, int64_t seq_p2p) {
    int rc = ga100_turbo_set_mcta_seq_for_test(
        reinterpret_cast<void*>(handle),
        static_cast<uint32_t>(seq_sys),
        static_cast<uint32_t>(seq_p2p));
    TORCH_CHECK(rc == 0, "ga100_turbo_set_mcta_seq_for_test failed rc=", rc);
}

static void destroy_comm(int64_t handle) {
    void* ptr = reinterpret_cast<void*>(handle);
    if (ptr == g_active_tp_comm) {
        g_active_tp_comm = nullptr;
    }
    if (ptr != nullptr) {
        ga100_turbo_destroy(ptr);
    }
}

static std::tuple<int64_t, std::vector<int64_t>, std::vector<int64_t>, std::vector<int64_t>>
create_ring_comm(
    int64_t rank,
    int64_t ws,
    int64_t decode_max_bytes,
    int64_t ring_pos,
    int64_t ring_next,
    int64_t hier_next,
    int64_t hier_xpeer,
    bool enable_hier2d,
    int64_t rd_peer0,
    int64_t rd_peer1,
    int64_t rd_peer2) {
    uint8_t rd_raw[64] = {0}, ring_raw[64] = {0}, hier_raw[64] = {0};
    void* ptr = ga100_turbo::ga100_ring_create(
        static_cast<int>(rank),
        static_cast<int>(ws),
        static_cast<int>(decode_max_bytes),
        static_cast<int>(ring_pos),
        static_cast<int>(ring_next),
        static_cast<int>(hier_next),
        static_cast<int>(hier_xpeer),
        enable_hier2d ? 1 : 0,
        static_cast<int>(rd_peer0),
        static_cast<int>(rd_peer1),
        static_cast<int>(rd_peer2),
        rd_raw,
        ring_raw,
        hier_raw);
    auto to_vec = [](const uint8_t* b) {
        std::vector<int64_t> v(64);
        for (int i = 0; i < 64; ++i) v[i] = static_cast<int64_t>(b[i]);
        return v;
    };
    return {reinterpret_cast<int64_t>(ptr), to_vec(rd_raw), to_vec(ring_raw), to_vec(hier_raw)};
}

static int64_t connect_ring_comm(
    int64_t handle,
    const std::vector<int64_t>& flat_rd,
    const std::vector<int64_t>& flat_ring,
    const std::vector<int64_t>& flat_hier,
    bool set_active_tp) {
    if (handle == 0) return -1;
    auto to_bytes = [](const std::vector<int64_t>& v) {
        std::vector<uint8_t> b(v.size());
        for (size_t i = 0; i < v.size(); ++i) b[i] = static_cast<uint8_t>(v[i] & 0xFF);
        return b;
    };
    auto b_rd = to_bytes(flat_rd);
    auto b_ring = to_bytes(flat_ring);
    auto b_hier = to_bytes(flat_hier);
    int rc = ga100_turbo::ga100_ring_connect(
        reinterpret_cast<void*>(handle), b_rd.data(), b_ring.data(), b_hier.data());
    if (rc == 0 && set_active_tp) {
        g_active_ring_comm = reinterpret_cast<void*>(handle);
    }
    return static_cast<int64_t>(rc);
}

static void destroy_ring_comm(int64_t handle) {
    void* ptr = reinterpret_cast<void*>(handle);
    if (ptr == g_active_ring_comm) {
        g_active_ring_comm = nullptr;
    }
    if (ptr != nullptr) {
        ga100_turbo::ga100_ring_destroy(ptr);
    }
}

static torch::Tensor ring_allreduce_bf16_op(const torch::Tensor& input, int64_t mode) {
    TORCH_CHECK(g_active_ring_comm != nullptr, "ga100_turbo active ring comm not initialized");
    auto inp = input.is_contiguous() ? input : input.contiguous();
    auto out = torch::empty_like(inp);
    const int64_t nbytes = inp.numel() * 2;
    if (nbytes == 0) return out;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(inp.get_device()).stream();
    int rc = ga100_turbo::ga100_ring_allreduce_bf16(
        g_active_ring_comm, inp.data_ptr(), out.data_ptr(),
        static_cast<int>(nbytes), static_cast<int>(mode), stream);
    TORCH_CHECK(rc == 0, "ga100_ring_allreduce_bf16 failed rc=", rc);
    return out;
}

static torch::Tensor ring_allreduce_bf16_with_handle(int64_t handle, const torch::Tensor& input, int64_t mode) {
    TORCH_CHECK(handle != 0, "null ring comm handle");
    auto inp = input.is_contiguous() ? input : input.contiguous();
    auto out = torch::empty_like(inp);
    const int64_t nbytes = inp.numel() * 2;
    if (nbytes == 0) return out;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(inp.get_device()).stream();
    int rc = ga100_turbo::ga100_ring_allreduce_bf16(
        reinterpret_cast<void*>(handle), inp.data_ptr(), out.data_ptr(),
        static_cast<int>(nbytes), static_cast<int>(mode), stream);
    TORCH_CHECK(rc == 0, "ga100_ring_allreduce_bf16 failed rc=", rc);
    return out;
}

static torch::Tensor ring_allreduce_rmsnorm_bf16_impl(
    void* comm_ptr, const torch::Tensor& input, torch::Tensor residual,
    const torch::Tensor& weight, double eps, bool gemma_plus1
) {
    TORCH_CHECK(comm_ptr != nullptr, "null ring comm handle");
    TORCH_CHECK(input.dtype() == torch::kBFloat16 && residual.dtype() == torch::kBFloat16 && weight.dtype() == torch::kBFloat16,
                "ring_allreduce_rmsnorm_bf16 requires bfloat16 tensors");
    auto inp = input.is_contiguous() ? input : input.contiguous();
    TORCH_CHECK(residual.is_contiguous(), "residual must be contiguous for in-place update");
    auto w = weight.is_contiguous() ? weight : weight.contiguous();
    auto out = torch::empty_like(inp);
    const int64_t hidden = inp.size(-1);
    const int64_t rows = inp.numel() / hidden;
    if (rows == 0) return out;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(inp.get_device()).stream();
    int rc = ga100_turbo::ga100_ring_allreduce_rmsnorm_bf16(
        comm_ptr, inp.data_ptr(), residual.data_ptr(), w.data_ptr(), out.data_ptr(),
        static_cast<int>(rows), static_cast<int>(hidden),
        static_cast<float>(eps), gemma_plus1 ? 1 : 0, stream);
    TORCH_CHECK(rc == 0, "ga100_ring_allreduce_rmsnorm_bf16 failed rc=", rc);
    return out;
}

static torch::Tensor ring_allreduce_rmsnorm_bf16_op(
    const torch::Tensor& input, torch::Tensor residual,
    const torch::Tensor& weight, double eps, bool gemma_plus1
) {
    return ring_allreduce_rmsnorm_bf16_impl(g_active_ring_comm, input, residual, weight, eps, gemma_plus1);
}

static torch::Tensor ring_allreduce_rmsnorm_bf16_with_handle(
    int64_t handle, const torch::Tensor& input, torch::Tensor residual,
    const torch::Tensor& weight, double eps, bool gemma_plus1
) {
    return ring_allreduce_rmsnorm_bf16_impl(reinterpret_cast<void*>(handle), input, residual, weight, eps, gemma_plus1);
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fp8_paged_mqa_logits_op(
    const torch::Tensor& q,
    const torch::Tensor& kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& ctx_lens,
    const torch::Tensor& block_tables,
    int64_t max_model_len,
    int64_t page_bytes,
    int64_t max_seq_len,
    bool emit_page_bounds
) {
    TORCH_CHECK(q.dim() == 4 && q.stride(3) == 1, "q must be [B, next_n, H, D] with stride(3)==1");
    TORCH_CHECK(q.scalar_type() == torch::kUInt8 || q.scalar_type() == torch::kFloat8_e4m3fn, "q must be uint8 or float8_e4m3fn");
    TORCH_CHECK(weights.scalar_type() == torch::kFloat32, "weights must be fp32");
    TORCH_CHECK(ctx_lens.dim() == 2 && ctx_lens.scalar_type() == torch::kInt32, "ctx_lens must be [B, next_n] int32");
    TORCH_CHECK(block_tables.dim() == 2 && block_tables.scalar_type() == torch::kInt32 && block_tables.stride(1) == 1,
                "block_tables must be [B, max_blocks] int32 with stride(1)==1");
    const int64_t B = q.size(0);
    const int64_t next_n = q.size(1);
    const int64_t H = q.size(2);
    const int64_t D = q.size(3);
    const int64_t block_size = kv_cache.size(1);
    const int64_t num_rows = B * next_n;
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
    auto logits = torch::empty({num_rows, max_model_len}, opts_f32);
    int64_t eff_max_seq = (max_seq_len > 0) ? max_seq_len : std::min<int64_t>(block_tables.size(1) * block_size, max_model_len);
    int64_t n_tiles_cap = std::min<int64_t>((eff_max_seq + block_size - 1) / block_size, block_tables.size(1));
    auto page_max = emit_page_bounds
        ? torch::empty({num_rows, std::max<int64_t>(1, n_tiles_cap)}, opts_f32)
        : torch::empty({0}, opts_f32);
    auto page_min = emit_page_bounds
        ? torch::empty({num_rows, std::max<int64_t>(1, n_tiles_cap)}, opts_f32)
        : torch::empty({0}, opts_f32);
    if (B == 0 || n_tiles_cap <= 0) return {logits, page_max, page_min};
    auto w = weights.is_contiguous() ? weights : weights.contiguous();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    int rc = ga100_turbo::ga100_fp8_paged_mqa_logits_f32(
        q.data_ptr(), kv_cache.data_ptr(), w.data_ptr(),
        ctx_lens.data_ptr(), block_tables.data_ptr(),
        logits.data_ptr(),
        emit_page_bounds ? page_max.data_ptr() : nullptr,
        emit_page_bounds ? page_min.data_ptr() : nullptr,
        static_cast<int>(B), static_cast<int>(next_n), static_cast<int>(H), static_cast<int>(D),
        static_cast<int>(block_size), static_cast<int>(max_model_len), static_cast<int>(n_tiles_cap),
        q.stride(0), q.stride(1), q.stride(2),
        w.stride(0), ctx_lens.stride(0), ctx_lens.stride(1),
        block_tables.stride(0), page_bytes, stream);
    TORCH_CHECK(rc == 0, "ga100_fp8_paged_mqa_logits_f32 failed rc=", rc);
    return {logits, page_max, page_min};
}

static torch::Tensor fp8_prefill_mqa_logits_op(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& k_scale,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke,
    int64_t tiles_per_prog,
    int64_t variant,
    int64_t num_sms
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && k_scale.is_cuda() && weights.is_cuda() && cu_seqlen_ks.is_cuda() && cu_seqlen_ke.is_cuda(),
                "all inputs must be CUDA tensors");
    auto q8 = (q.scalar_type() == torch::kUInt8) ? q : q.view(torch::kUInt8);
    auto k8 = (k.scalar_type() == torch::kUInt8) ? k : k.view(torch::kUInt8);
    TORCH_CHECK(q8.dim() == 3 && k8.dim() == 2 && q8.stride(2) == 1, "q [M,H,D] stride(2)==1 and k [N,D]");
    const int64_t M = q8.size(0);
    const int64_t H = q8.size(1);
    const int64_t D = q8.size(2);
    const int64_t N = k8.size(0);
    TORCH_CHECK(k8.size(1) == D, "k head_dim mismatch");
    auto k_c = k8.is_contiguous() ? k8 : k8.contiguous();
    auto ks_c = k_scale.reshape({-1}).contiguous();
    auto w_c = weights.is_contiguous() ? weights : weights.contiguous();
    auto cu_ks = cu_seqlen_ks.is_contiguous() ? cu_seqlen_ks : cu_seqlen_ks.contiguous();
    auto cu_ke = cu_seqlen_ke.is_contiguous() ? cu_seqlen_ke : cu_seqlen_ke.contiguous();
    auto out = torch::empty({M, N}, torch::TensorOptions().dtype(torch::kFloat32).device(q8.device()));
    if (M == 0 || N == 0) return out;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q8.get_device()).stream();
    int rc = ga100_turbo::ga100_fp8_prefill_mqa_logits_f32(
        q8.data_ptr<uint8_t>(), k_c.data_ptr<uint8_t>(), ks_c.data_ptr<float>(),
        w_c.data_ptr<float>(), cu_ks.data_ptr<int32_t>(), cu_ke.data_ptr<int32_t>(),
        out.data_ptr<float>(), static_cast<int>(M), static_cast<int>(N),
        static_cast<int>(H), static_cast<int>(D),
        q8.stride(0), q8.stride(1), w_c.stride(0), out.stride(0),
        static_cast<int>(tiles_per_prog), static_cast<int>(variant),
        static_cast<int>(num_sms), stream);
    TORCH_CHECK(rc == 0, "ga100_fp8_prefill_mqa_logits_f32 failed rc=", rc);
    return out;
}

// Flattened decode rows: q [rows, 32, 128] or [rows, 1, 32, 128] e4m3 bytes, kv_cache
// [pages, 64, 132] uint8 (a strided page view is fine), weights [rows, 32] fp32, ctx_lens [rows]
// or [rows, 1] int32, block_tables [rows, max_pages] int32. Returns [rows, max_model_len] fp32.
// Rows with ctx <= skip_ctx are not computed (pass the top-k size when dsa_decode_topk_v6 follows).
static torch::Tensor dsa_decode_logits_v6_op(
    const torch::Tensor& q,
    const torch::Tensor& kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& ctx_lens,
    const torch::Tensor& block_tables,
    int64_t max_model_len,
    int64_t max_seq_len,
    int64_t num_sms,
    int64_t ctas_n,
    int64_t variant,
    int64_t skip_ctx
) {
    TORCH_CHECK(q.is_cuda() && kv_cache.is_cuda() && weights.is_cuda() && ctx_lens.is_cuda() && block_tables.is_cuda(),
                "all inputs must be CUDA tensors");
    auto q8 = (q.scalar_type() == torch::kUInt8) ? q : q.view(torch::kUInt8);
    if (q8.dim() == 4) {
        TORCH_CHECK(q8.size(1) == 1, "flattened decode rows expected: q [rows, 1, H, D]");
        q8 = q8.select(1, 0);
    }
    TORCH_CHECK(q8.dim() == 3 && q8.stride(2) == 1, "q must be [rows, H, D] with a contiguous last dim");
    const int64_t rows = q8.size(0);
    const int64_t H = q8.size(1);
    const int64_t D = q8.size(2);
    TORCH_CHECK(kv_cache.scalar_type() == torch::kUInt8 && kv_cache.dim() == 3,
                "kv_cache must be [pages, block, D + 4] uint8");
    const int64_t pages = kv_cache.size(0);
    const int64_t block = kv_cache.size(1);
    const int64_t entry = kv_cache.size(2);
    TORCH_CHECK(entry == D + 4 && kv_cache.stride(1) == entry && kv_cache.stride(2) == 1,
                "a kv_cache page must be contiguous [block, D + 4]");
    int64_t page_bytes = kv_cache.stride(0);
    if (pages <= 1 || page_bytes < block * entry) page_bytes = std::max<int64_t>(page_bytes, block * entry);
    TORCH_CHECK((reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) % 4) == 0 && page_bytes % 4 == 0,
                "kv_cache pages must be 4-byte aligned");
    auto w = weights.is_contiguous() ? weights : weights.contiguous();
    TORCH_CHECK(w.scalar_type() == torch::kFloat32 && w.dim() == 2 && w.size(0) >= rows && w.size(1) == H,
                "weights must be [rows, H] fp32");
    auto ctx = ctx_lens.reshape({-1});
    TORCH_CHECK(ctx.scalar_type() == torch::kInt32 && ctx.numel() >= rows, "ctx_lens must be int32, one entry per row");
    TORCH_CHECK(block_tables.scalar_type() == torch::kInt32 && block_tables.dim() == 2 &&
                block_tables.size(0) >= rows && block_tables.stride(1) == 1,
                "block_tables must be [rows, max_pages] int32 with stride(1)==1");
    TORCH_CHECK(max_model_len > 0 && max_model_len < (int64_t(1) << 30), "bad max_model_len");
    auto out = torch::empty({rows, max_model_len}, torch::TensorOptions().dtype(torch::kFloat32).device(q8.device()));
    if (rows == 0 || pages == 0) return out;
    const int64_t seq_cap = max_seq_len > 0 ? std::min(max_seq_len, max_model_len) : max_model_len;
    const int64_t n_tiles_cap = std::min<int64_t>((seq_cap + block - 1) / block, block_tables.size(1));
    if (n_tiles_cap <= 0) return out;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q8.get_device()).stream();
    int rc = ga100_turbo::ga100_dsa_decode_logits_v6(
        q8.data_ptr(), kv_cache.data_ptr(), w.data_ptr(), ctx.data_ptr(), block_tables.data_ptr(),
        out.data_ptr(), static_cast<int>(rows), static_cast<int>(H), static_cast<int>(D),
        static_cast<int>(block), static_cast<int>(max_model_len), static_cast<int>(n_tiles_cap),
        static_cast<int>(pages), static_cast<int>(skip_ctx), q8.stride(0), q8.stride(1), w.stride(0), ctx.stride(0),
        block_tables.stride(0), page_bytes, static_cast<int>(num_sms), static_cast<int>(ctas_n),
        static_cast<int>(variant), stream);
    TORCH_CHECK(rc == 0, "ga100_dsa_decode_logits_v6 failed or unsupported shape rc=", rc);
    return out;
}

// Exact top-k of logits[r, row_starts[r]:row_ends[r]) into out_indices[r, 0:topk] (row_starts
// optional: 0): indices relative to the row start, ties at the k-th value to the lowest indices,
// ascending, -1 fill when a row has fewer than topk keys.
static void dsa_decode_topk_v6_op(
    const torch::Tensor& logits,
    const torch::Tensor& row_ends,
    torch::Tensor out_indices,
    int64_t topk,
    int64_t num_sms,
    const std::optional<torch::Tensor>& row_starts,
    int64_t mode
) {
    TORCH_CHECK(logits.is_cuda() && row_ends.is_cuda() && out_indices.is_cuda(), "all inputs must be CUDA tensors");
    TORCH_CHECK(logits.scalar_type() == torch::kFloat32 && logits.dim() == 2 && logits.stride(1) == 1,
                "logits must be [rows, width] fp32 with a contiguous last dim");
    const int64_t rows = logits.size(0);
    const int64_t width = logits.size(1);
    auto ends = row_ends.reshape({-1});
    TORCH_CHECK(ends.scalar_type() == torch::kInt32 && ends.numel() >= rows && (rows <= 1 || ends.stride(0) == 1),
                "row_ends must be contiguous int32, one entry per row");
    TORCH_CHECK(out_indices.scalar_type() == torch::kInt32 && out_indices.dim() == 2 &&
                out_indices.size(0) >= rows && out_indices.size(1) == topk && out_indices.is_contiguous(),
                "out_indices must be contiguous [rows, topk] int32");
    if (rows == 0) return;
    torch::Tensor starts;
    if (row_starts.has_value()) {
        starts = row_starts->reshape({-1});
        TORCH_CHECK(starts.is_cuda() && starts.scalar_type() == torch::kInt32 && starts.numel() >= rows &&
                    (rows <= 1 || starts.stride(0) == 1), "row_starts must be contiguous int32, one entry per row");
    }
    // Rows go through in batches so the scratch (16,386 + width / 32 words per row) stays small:
    // a 1,536-row prefill sub-call would otherwise need over 100 MiB next to its logits.
    constexpr int64_t kBatchRows = 512;
    const int64_t batch = std::min(rows, kBatchRows);
    const int words = ga100_turbo::ga100_dsa_decode_topk_v6_workspace_words(static_cast<int>(width));
    auto ws = torch::empty({batch, words}, torch::TensorOptions().dtype(torch::kInt32).device(logits.device()));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
    const int64_t stride0 = rows > 1 ? logits.stride(0) : width;
    int rc = 0;
    for (int64_t r0 = 0; r0 < rows && rc == 0; r0 += kBatchRows) {
        const int64_t n = std::min(kBatchRows, rows - r0);
        rc = ga100_turbo::ga100_dsa_decode_topk_v6(
            logits.data_ptr<float>() + r0 * stride0,
            row_starts.has_value() ? starts.data_ptr<int32_t>() + r0 : nullptr,
            ends.data_ptr<int32_t>() + r0, out_indices.data_ptr<int32_t>() + r0 * topk, ws.data_ptr(),
            static_cast<int>(n), stride0, static_cast<int>(width), static_cast<int>(topk),
            static_cast<int>(num_sms), static_cast<int>(mode), stream);
    }
    TORCH_CHECK(rc == 0, "ga100_dsa_decode_topk_v6 failed or unsupported shape rc=", rc);
}

static void dsa_block_pruned_topk_op(
    const torch::Tensor& logits,
    const torch::Tensor& page_max,
    const torch::Tensor& page_min,
    const torch::Tensor& ctx_lens_flat,
    torch::Tensor out_indices,
    int64_t topk
) {
    TORCH_CHECK(logits.dim() == 2 && logits.scalar_type() == torch::kFloat32 && logits.is_contiguous());
    TORCH_CHECK(page_max.dim() == 2 && page_min.dim() == 2 && page_max.is_contiguous() && page_min.is_contiguous());
    TORCH_CHECK(out_indices.dim() == 2 && out_indices.scalar_type() == torch::kInt32 && out_indices.is_contiguous());
    auto ctx = ctx_lens_flat.reshape({-1}).to(torch::kInt32).contiguous();
    const int64_t num_rows = logits.size(0);
    if (num_rows == 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
    int rc = ga100_turbo::ga100_dsa_block_pruned_topk_i32(
        logits.data_ptr(), page_max.data_ptr(), page_min.data_ptr(),
        ctx.data_ptr(), out_indices.data_ptr(),
        static_cast<int>(num_rows), static_cast<int>(logits.size(1)),
        static_cast<int>(page_max.size(1)), static_cast<int>(topk), stream);
    TORCH_CHECK(rc == 0, "ga100_dsa_block_pruned_topk_i32 failed rc=", rc);
}

static torch::Tensor allreduce_bf16_op(const torch::Tensor& input) {
    TORCH_CHECK(g_active_tp_comm != nullptr, "ga100_turbo active TP comm not initialized");
    auto inp = input.is_contiguous() ? input : input.contiguous();
    auto out = torch::empty_like(inp);
    const int64_t numel = inp.numel();
    if (numel == 0) return out;

    uint32_t dim = static_cast<uint32_t>(inp.size(-1));
    uint32_t num_tokens = static_cast<uint32_t>(numel / dim);
    void* stream = reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(inp.get_device()).stream());

    int rc = ga100_turbo_allreduce_bf16(
        g_active_tp_comm,
        reinterpret_cast<uint64_t>(inp.data_ptr()),
        reinterpret_cast<uint64_t>(out.data_ptr()),
        num_tokens,
        dim,
        stream);
    TORCH_CHECK(rc == 0, "ga100_turbo_allreduce_bf16 failed rc=", rc);
    return out;
}

static torch::Tensor allreduce_bf16_with_handle(int64_t handle, const torch::Tensor& input) {
    TORCH_CHECK(handle != 0, "null comm handle");
    auto inp = input.is_contiguous() ? input : input.contiguous();
    auto out = torch::empty_like(inp);
    const int64_t numel = inp.numel();
    if (numel == 0) return out;

    uint32_t dim = static_cast<uint32_t>(inp.size(-1));
    uint32_t num_tokens = static_cast<uint32_t>(numel / dim);
    void* stream = reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(inp.get_device()).stream());

    int rc = ga100_turbo_allreduce_bf16(
        reinterpret_cast<void*>(handle),
        reinterpret_cast<uint64_t>(inp.data_ptr()),
        reinterpret_cast<uint64_t>(out.data_ptr()),
        num_tokens,
        dim,
        stream);
    TORCH_CHECK(rc == 0, "ga100_turbo_allreduce_bf16 failed rc=", rc);
    return out;
}

static std::tuple<torch::Tensor, torch::Tensor> fused_ar_add_rms_bf16_op(
    const torch::Tensor& input,
    const torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps,
    bool gemma_plus1) {
    TORCH_CHECK(g_active_tp_comm != nullptr, "ga100_turbo active TP comm not initialized");
    auto inp = input.is_contiguous() ? input : input.contiguous();
    auto w = weight.is_contiguous() ? weight : weight.contiguous();
    const int64_t numel = inp.numel();
    if (numel == 0) return {torch::empty_like(inp), residual.clone()};

    uint32_t dim = static_cast<uint32_t>(inp.size(-1));
    uint32_t num_tokens = static_cast<uint32_t>(numel / dim);

    if (num_tokens <= 16 && dim <= 8192 && (dim & 7) == 0) {
        auto res_out = residual.is_contiguous() ? residual.clone() : residual.contiguous();
        auto norm_out = torch::empty_like(inp);
        void* stream = reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(inp.get_device()).stream());
        uint32_t flags = 3u | (gemma_plus1 ? 4u : 0u);
        int rc = ga100_turbo_fused_ar_rms_bf16(
            g_active_tp_comm,
            reinterpret_cast<uint64_t>(inp.data_ptr()),
            reinterpret_cast<uint64_t>(norm_out.data_ptr()),
            reinterpret_cast<uint64_t>(res_out.data_ptr()),
            reinterpret_cast<uint64_t>(w.data_ptr()),
            num_tokens,
            dim,
            flags,
            static_cast<float>(eps),
            stream);
        TORCH_CHECK(rc == 0, "ga100_turbo_fused_ar_rms_bf16 failed rc=", rc);
        return {norm_out, res_out};
    }

    auto ar_out = allreduce_bf16_op(inp);
    auto res_f32 = residual.to(torch::kFloat32) + ar_out.to(torch::kFloat32);
    auto res_out = res_f32.to(torch::kBFloat16);
    auto x_f32 = res_out.to(torch::kFloat32);
    auto inv_rms = torch::rsqrt(x_f32.pow(2).mean(-1, /*keepdim=*/true) + eps);
    auto wf = gemma_plus1 ? (w.to(torch::kFloat32) + 1.0f) : w.to(torch::kFloat32);
    auto norm_out = (x_f32 * inv_rms * wf).to(torch::kBFloat16);
    return {norm_out, res_out};
}

static std::tuple<torch::Tensor, torch::Tensor> fused_ar_add_rms_inplace_bf16_op(
    torch::Tensor input,
    torch::Tensor residual,
    const torch::Tensor& weight,
    double eps,
    bool gemma_plus1) {
    TORCH_CHECK(g_active_tp_comm != nullptr, "ga100_turbo active TP comm not initialized");
    auto inp = input.is_contiguous() ? input : input.contiguous();
    auto w = weight.is_contiguous() ? weight : weight.contiguous();
    const int64_t numel = inp.numel();
    if (numel == 0) return {inp, residual};

    uint32_t dim = static_cast<uint32_t>(inp.size(-1));
    uint32_t num_tokens = static_cast<uint32_t>(numel / dim);

    if (num_tokens <= 16 && dim <= 8192 && (dim & 7) == 0 && residual.is_contiguous()) {
        void* stream = reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(inp.get_device()).stream());
        uint32_t flags = 3u | (gemma_plus1 ? 4u : 0u);
        int rc = ga100_turbo_fused_ar_rms_bf16(
            g_active_tp_comm,
            reinterpret_cast<uint64_t>(inp.data_ptr()),
            reinterpret_cast<uint64_t>(inp.data_ptr()),
            reinterpret_cast<uint64_t>(residual.data_ptr()),
            reinterpret_cast<uint64_t>(w.data_ptr()),
            num_tokens,
            dim,
            flags,
            static_cast<float>(eps),
            stream);
        TORCH_CHECK(rc == 0, "ga100_turbo_fused_ar_rms_bf16 inplace failed rc=", rc);
        return {inp, residual};
    }

    auto ar_out = allreduce_bf16_op(inp);
    auto res_f32 = residual.to(torch::kFloat32) + ar_out.to(torch::kFloat32);
    residual.copy_(res_f32.to(torch::kBFloat16));
    auto x_f32 = residual.to(torch::kFloat32);
    auto inv_rms = torch::rsqrt(x_f32.pow(2).mean(-1, /*keepdim=*/true) + eps);
    auto wf = gemma_plus1 ? (w.to(torch::kFloat32) + 1.0f) : w.to(torch::kFloat32);
    inp.copy_((x_f32 * inv_rms * wf).to(torch::kBFloat16));
    return {inp, residual};
}

static std::tuple<torch::Tensor, torch::Tensor> fused_ar_rms_bf16_op(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    double eps,
    bool gemma_plus1) {
    TORCH_CHECK(g_active_tp_comm != nullptr, "ga100_turbo active TP comm not initialized");
    auto inp = input.is_contiguous() ? input : input.contiguous();
    auto w = weight.is_contiguous() ? weight : weight.contiguous();
    const int64_t numel = inp.numel();
    if (numel == 0) return {torch::empty_like(inp), torch::empty_like(inp)};

    uint32_t dim = static_cast<uint32_t>(inp.size(-1));
    uint32_t num_tokens = static_cast<uint32_t>(numel / dim);

    if (num_tokens <= 16 && dim <= 8192 && (dim & 7) == 0) {
        auto norm_out = torch::empty_like(inp);
        auto ar_out = torch::empty_like(inp);
        void* stream = reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(inp.get_device()).stream());
        uint32_t flags = 2u | 8u | (gemma_plus1 ? 4u : 0u);
        int rc = ga100_turbo_fused_ar_rms_bf16(
            g_active_tp_comm,
            reinterpret_cast<uint64_t>(inp.data_ptr()),
            reinterpret_cast<uint64_t>(norm_out.data_ptr()),
            reinterpret_cast<uint64_t>(ar_out.data_ptr()),
            reinterpret_cast<uint64_t>(w.data_ptr()),
            num_tokens,
            dim,
            flags,
            static_cast<float>(eps),
            stream);
        TORCH_CHECK(rc == 0, "ga100_turbo_fused_ar_rms_bf16 (no-res) failed rc=", rc);
        return {norm_out, ar_out};
    }

    auto ar_out = allreduce_bf16_op(inp);
    auto x_f32 = ar_out.to(torch::kFloat32);
    auto inv_rms = torch::rsqrt(x_f32.pow(2).mean(-1, /*keepdim=*/true) + eps);
    auto wf = gemma_plus1 ? (w.to(torch::kFloat32) + 1.0f) : w.to(torch::kFloat32);
    auto norm_out = (x_f32 * inv_rms * wf).to(torch::kBFloat16);
    return {norm_out, ar_out};
}

static std::tuple<torch::Tensor, torch::Tensor> fused_ar_add_rms_mcta_bf16_op(
    const torch::Tensor& input,
    const torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps,
    bool gemma_plus1) {
    TORCH_CHECK(g_active_tp_comm != nullptr, "ga100_turbo active TP comm not initialized");
    auto inp = input.is_contiguous() ? input : input.contiguous();
    auto w = weight.is_contiguous() ? weight : weight.contiguous();
    const int64_t numel = inp.numel();
    if (numel == 0) return {torch::empty_like(inp), residual.clone()};

    uint32_t dim = static_cast<uint32_t>(inp.size(-1));
    uint32_t num_tokens = static_cast<uint32_t>(numel / dim);

    if (num_tokens <= 16 && dim <= 8192 && (dim & 7) == 0) {
        auto res_out = residual.is_contiguous() ? residual.clone() : residual.contiguous();
        auto norm_out = torch::empty_like(inp);
        void* stream = reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(inp.get_device()).stream());
        uint32_t flags = 3u | 16u | (gemma_plus1 ? 4u : 0u);
        int rc = ga100_turbo_fused_ar_rms_bf16(
            g_active_tp_comm,
            reinterpret_cast<uint64_t>(inp.data_ptr()),
            reinterpret_cast<uint64_t>(norm_out.data_ptr()),
            reinterpret_cast<uint64_t>(res_out.data_ptr()),
            reinterpret_cast<uint64_t>(w.data_ptr()),
            num_tokens,
            dim,
            flags,
            static_cast<float>(eps),
            stream);
        TORCH_CHECK(rc == 0, "ga100_turbo_fused_ar_rms_bf16 (mcta) failed rc=", rc);
        return {norm_out, res_out};
    }
    return fused_ar_add_rms_bf16_op(input, residual, weight, eps, gemma_plus1);
}

static std::tuple<torch::Tensor, torch::Tensor> fused_ar_add_rms_mcta_inplace_bf16_op(
    torch::Tensor input,
    torch::Tensor residual,
    const torch::Tensor& weight,
    double eps,
    bool gemma_plus1) {
    TORCH_CHECK(g_active_tp_comm != nullptr, "ga100_turbo active TP comm not initialized");
    auto inp = input.is_contiguous() ? input : input.contiguous();
    auto w = weight.is_contiguous() ? weight : weight.contiguous();
    const int64_t numel = inp.numel();
    if (numel == 0) return {inp, residual};

    uint32_t dim = static_cast<uint32_t>(inp.size(-1));
    uint32_t num_tokens = static_cast<uint32_t>(numel / dim);

    if (num_tokens <= 16 && dim <= 8192 && (dim & 7) == 0 && residual.is_contiguous()) {
        void* stream = reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(inp.get_device()).stream());
        uint32_t flags = 3u | 16u | (gemma_plus1 ? 4u : 0u);
        int rc = ga100_turbo_fused_ar_rms_bf16(
            g_active_tp_comm,
            reinterpret_cast<uint64_t>(inp.data_ptr()),
            reinterpret_cast<uint64_t>(inp.data_ptr()),
            reinterpret_cast<uint64_t>(residual.data_ptr()),
            reinterpret_cast<uint64_t>(w.data_ptr()),
            num_tokens,
            dim,
            flags,
            static_cast<float>(eps),
            stream);
        TORCH_CHECK(rc == 0, "ga100_turbo_fused_ar_rms_bf16 (mcta inplace) failed rc=", rc);
        return {inp, residual};
    }
    return fused_ar_add_rms_inplace_bf16_op(input, residual, weight, eps, gemma_plus1);
}

static std::tuple<torch::Tensor, torch::Tensor> fused_ar_add_rms_1cta_bf16_op(
    const torch::Tensor& input,
    const torch::Tensor& residual,
    const torch::Tensor& weight,
    double eps,
    bool gemma_plus1) {
    TORCH_CHECK(g_active_tp_comm != nullptr, "ga100_turbo active TP comm not initialized");
    auto inp = input.is_contiguous() ? input : input.contiguous();
    auto w = weight.is_contiguous() ? weight : weight.contiguous();
    const int64_t numel = inp.numel();
    if (numel == 0) return {torch::empty_like(inp), residual.clone()};

    uint32_t dim = static_cast<uint32_t>(inp.size(-1));
    uint32_t num_tokens = static_cast<uint32_t>(numel / dim);

    if (num_tokens <= 16 && dim <= 8192 && (dim & 7) == 0) {
        auto res_out = residual.is_contiguous() ? residual.clone() : residual.contiguous();
        auto norm_out = torch::empty_like(inp);
        void* stream = reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(inp.get_device()).stream());
        uint32_t flags = 3u | 32u | (gemma_plus1 ? 4u : 0u);
        int rc = ga100_turbo_fused_ar_rms_bf16(
            g_active_tp_comm,
            reinterpret_cast<uint64_t>(inp.data_ptr()),
            reinterpret_cast<uint64_t>(norm_out.data_ptr()),
            reinterpret_cast<uint64_t>(res_out.data_ptr()),
            reinterpret_cast<uint64_t>(w.data_ptr()),
            num_tokens,
            dim,
            flags,
            static_cast<float>(eps),
            stream);
        TORCH_CHECK(rc == 0, "ga100_turbo_fused_ar_rms_bf16 (1cta) failed rc=", rc);
        return {norm_out, res_out};
    }
    return fused_ar_add_rms_bf16_op(input, residual, weight, eps, gemma_plus1);
}

static std::tuple<torch::Tensor, torch::Tensor> fused_ar_add_rms_1cta_inplace_bf16_op(
    torch::Tensor input,
    torch::Tensor residual,
    const torch::Tensor& weight,
    double eps,
    bool gemma_plus1) {
    TORCH_CHECK(g_active_tp_comm != nullptr, "ga100_turbo active TP comm not initialized");
    auto inp = input.is_contiguous() ? input : input.contiguous();
    auto w = weight.is_contiguous() ? weight : weight.contiguous();
    const int64_t numel = inp.numel();
    if (numel == 0) return {inp, residual};

    uint32_t dim = static_cast<uint32_t>(inp.size(-1));
    uint32_t num_tokens = static_cast<uint32_t>(numel / dim);

    if (num_tokens <= 16 && dim <= 8192 && (dim & 7) == 0 && residual.is_contiguous()) {
        void* stream = reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(inp.get_device()).stream());
        uint32_t flags = 3u | 32u | (gemma_plus1 ? 4u : 0u);
        int rc = ga100_turbo_fused_ar_rms_bf16(
            g_active_tp_comm,
            reinterpret_cast<uint64_t>(inp.data_ptr()),
            reinterpret_cast<uint64_t>(inp.data_ptr()),
            reinterpret_cast<uint64_t>(residual.data_ptr()),
            reinterpret_cast<uint64_t>(w.data_ptr()),
            num_tokens,
            dim,
            flags,
            static_cast<float>(eps),
            stream);
        TORCH_CHECK(rc == 0, "ga100_turbo_fused_ar_rms_bf16 (1cta inplace) failed rc=", rc);
        return {inp, residual};
    }
    return fused_ar_add_rms_inplace_bf16_op(input, residual, weight, eps, gemma_plus1);
}

static void marlin_moe_decode_bf16_op(
    const torch::Tensor& hidden_states,
    const torch::Tensor& w1,
    const torch::Tensor& w1_scale,
    const torch::Tensor& w2,
    const torch::Tensor& w2_scale,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    torch::Tensor inter_buf,
    torch::Tensor output,
    double swiglu_limit,
    bool mul_input_weight,
    bool mul_output_weight) {
    auto x = hidden_states.is_contiguous() ? hidden_states : hidden_states.contiguous();
    auto ids = (topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_contiguous())
                   ? topk_ids
                   : topk_ids.to(torch::kInt32).contiguous();
    auto wts = (topk_weights.scalar_type() == torch::kFloat32 && topk_weights.is_contiguous())
                   ? topk_weights
                   : topk_weights.to(torch::kFloat32).contiguous();

    int B = static_cast<int>(x.size(0));
    int K = static_cast<int>(x.size(1));
    int top_k = static_cast<int>(ids.size(1));
    int N = static_cast<int>(w2.size(1)) * 16;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    ga100_turbo::launch_ga100_marlin_moe_decode(
        x.data_ptr(),
        w1.data_ptr(),
        w1_scale.data_ptr(),
        w2.data_ptr(),
        w2_scale.data_ptr(),
        ids.data_ptr(),
        wts.data_ptr(),
        inter_buf.data_ptr(),
        output.data_ptr(),
        B, K, N, top_k,
        static_cast<float>(swiglu_limit),
        mul_input_weight ? 1 : 0,
        mul_output_weight ? 1 : 0,
        stream);
}

static torch::Tensor marlin_linear_decode_bf16_op(
    const torch::Tensor& x,
    const torch::Tensor& w,
    const torch::Tensor& s,
    const c10::optional<torch::Tensor>& bias) {
    auto xc = x.is_contiguous() ? x : x.contiguous();
    int B = static_cast<int>(xc.size(0));
    int K = static_cast<int>(xc.size(1));
    int N = static_cast<int>(s.size(1));
    auto out = torch::empty({B, N}, xc.options());
    const void* bias_ptr = (bias.has_value() && bias.value().defined() && bias.value().numel() > 0)
                               ? bias.value().contiguous().data_ptr()
                               : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(xc.get_device()).stream();
    ga100_turbo::launch_ga100_marlin_linear_decode(
        xc.data_ptr(), w.data_ptr(), s.data_ptr(), bias_ptr, out.data_ptr(), B, K, N, stream);
    return out;
}

static torch::Tensor bf16_gemv_op(
    const torch::Tensor& x,
    const torch::Tensor& w,
    const c10::optional<torch::Tensor>& bias) {
    auto xc = x.is_contiguous() ? x : x.contiguous();
    auto wc = w.is_contiguous() ? w : w.contiguous();
    int K = static_cast<int>(xc.size(-1));
    int B = static_cast<int>(xc.numel() / K);
    int N = static_cast<int>(wc.size(0));
    auto out_sizes = xc.sizes().vec();
    out_sizes.back() = N;
    auto out = torch::empty(out_sizes, xc.options());
    const void* bias_ptr = (bias.has_value() && bias.value().defined() && bias.value().numel() > 0)
                               ? bias.value().contiguous().data_ptr()
                               : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(xc.get_device()).stream();
    ga100_turbo::launch_ga100_bf16_gemv(
        xc.data_ptr(), wc.data_ptr(), bias_ptr, out.data_ptr(), B, K, N, stream);
    return out;
}

static std::tuple<torch::Tensor, torch::Tensor> q8_quantize_weight_op(const torch::Tensor& w) {
    TORCH_CHECK(w.dim() == 2 && w.scalar_type() == torch::kBFloat16, "q8_quantize_weight: bf16 [N, K]");
    auto wc = w.contiguous();
    const int64_t N = wc.size(0), K = wc.size(1);
    TORCH_CHECK(K % 32 == 0, "q8_quantize_weight: K % 32");
    auto q = torch::empty({N, K}, wc.options().dtype(torch::kInt8));
    auto sc = torch::empty({N, K / 32}, wc.options().dtype(torch::kFloat16));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(wc.get_device()).stream();
    ga100_turbo::launch_ga100_q8_quantize_weight(wc.data_ptr(), q.data_ptr(), sc.data_ptr(), N, K, stream);
    return {q, sc};
}

static torch::Tensor q8_gemv_op(
    const torch::Tensor& x, const torch::Tensor& q, const torch::Tensor& sc,
    const c10::optional<torch::Tensor>& bias, int64_t rows_per_cta) {
    auto xc = x.is_contiguous() ? x : x.contiguous();
    const int K = static_cast<int>(xc.size(-1));
    const int B = static_cast<int>(xc.numel() / K);
    const int N = static_cast<int>(q.size(0));
    TORCH_CHECK(B >= 1 && B <= 8, "q8_gemv: 1 <= B <= 8");
    auto out_sizes = xc.sizes().vec();
    out_sizes.back() = N;
    auto out = torch::empty(out_sizes, xc.options());
    const void* bias_ptr = (bias.has_value() && bias.value().defined() && bias.value().numel() > 0)
                               ? bias.value().data_ptr() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(xc.get_device()).stream();
    int rc = ga100_turbo::launch_ga100_q8_gemv(
        xc.data_ptr(), q.data_ptr(), sc.data_ptr(), bias_ptr, out.data_ptr(), B, K, N,
        static_cast<int>(rows_per_cta), stream);
    TORCH_CHECK(rc == 0, "launch_ga100_q8_gemv failed: ", cudaGetErrorString(static_cast<cudaError_t>(rc)), " (", rc, ")");
    return out;
}

static std::tuple<torch::Tensor, torch::Tensor> q8_gemv_split2_op(
    const torch::Tensor& x, const torch::Tensor& q, const torch::Tensor& sc,
    int64_t n1, int64_t rows_per_cta) {
    auto xc = x.is_contiguous() ? x : x.contiguous();
    const int K = static_cast<int>(xc.size(-1));
    const int B = static_cast<int>(xc.numel() / K);
    const int N_total = static_cast<int>(q.size(0));
    const int N1 = static_cast<int>(n1);
    const int N2 = N_total - N1;
    TORCH_CHECK(B >= 1 && B <= 8, "q8_gemv_split2: 1 <= B <= 8");
    TORCH_CHECK(N1 > 0 && N2 > 0, "q8_gemv_split2: invalid split n1=", n1, " N_total=", N_total);
    auto out1_sizes = xc.sizes().vec();
    out1_sizes.back() = N1;
    auto out2_sizes = xc.sizes().vec();
    out2_sizes.back() = N2;
    auto y1 = torch::empty(out1_sizes, xc.options());
    auto y2 = torch::empty(out2_sizes, xc.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(xc.get_device()).stream();
    int rc = ga100_turbo::launch_ga100_q8_gemv_split2(
        xc.data_ptr(), q.data_ptr(), sc.data_ptr(), y1.data_ptr(), y2.data_ptr(),
        B, K, N_total, N1, static_cast<int>(rows_per_cta), stream);
    TORCH_CHECK(rc == 0, "launch_ga100_q8_gemv_split2 failed: ", cudaGetErrorString(static_cast<cudaError_t>(rc)), " (", rc, ")");
    return {y1, y2};
}

static void moe_decode_v2_op(
    const torch::Tensor& x, const torch::Tensor& w1, const torch::Tensor& s1,
    const torch::Tensor& w2, const torch::Tensor& s2, const torch::Tensor& ids, const torch::Tensor& wts,
    torch::Tensor gu_acc, torch::Tensor out_acc, torch::Tensor out,
    double swiglu_limit, bool mul_input_weight, bool mul_output_weight) {
    auto xc = x.is_contiguous() ? x : x.contiguous();
    auto idc = (ids.scalar_type() == torch::kInt32 && ids.is_contiguous()) ? ids : ids.to(torch::kInt32).contiguous();
    auto wc = (wts.scalar_type() == torch::kFloat32 && wts.is_contiguous()) ? wts : wts.to(torch::kFloat32).contiguous();
    const int B = static_cast<int>(xc.size(0));
    const int K = static_cast<int>(xc.size(1));
    const int top_k = static_cast<int>(idc.size(1));
    const int N = static_cast<int>(w2.size(1)) * 16;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(xc.get_device()).stream();
    ga100_turbo::launch_ga100_moe_decode_v2(
        xc.data_ptr(), w1.data_ptr(), s1.data_ptr(), w2.data_ptr(), s2.data_ptr(), idc.data_ptr(), wc.data_ptr(),
        gu_acc.data_ptr(), out_acc.data_ptr(), out.data_ptr(), B, K, N, top_k,
        static_cast<float>(swiglu_limit), mul_input_weight ? 1 : 0, mul_output_weight ? 1 : 0, stream);
}

static void moe_decode_v3_op(
    const torch::Tensor& x, const torch::Tensor& w1, const torch::Tensor& s1,
    const torch::Tensor& w2, const torch::Tensor& s2, const torch::Tensor& ids, const torch::Tensor& wts,
    torch::Tensor gu_acc, torch::Tensor inter_h, torch::Tensor out_acc, torch::Tensor out,
    double swiglu_limit, bool mul_input_weight, bool mul_output_weight, bool use_noatomic_w2) {
    auto xc = x.is_contiguous() ? x : x.contiguous();
    auto idc = (ids.scalar_type() == torch::kInt32 && ids.is_contiguous()) ? ids : ids.to(torch::kInt32).contiguous();
    auto wc = (wts.scalar_type() == torch::kFloat32 && wts.is_contiguous()) ? wts : wts.to(torch::kFloat32).contiguous();
    const int B = static_cast<int>(xc.size(0));
    const int K = static_cast<int>(xc.size(1));
    const int top_k = static_cast<int>(idc.size(1));
    const int N = static_cast<int>(w2.size(1)) * 16;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(xc.get_device()).stream();
    ga100_turbo::launch_ga100_moe_decode_v3(
        xc.data_ptr(), w1.data_ptr(), s1.data_ptr(), w2.data_ptr(), s2.data_ptr(), idc.data_ptr(), wc.data_ptr(),
        gu_acc.data_ptr(), inter_h.data_ptr(), out_acc.data_ptr(), out.data_ptr(), B, K, N, top_k,
        static_cast<float>(swiglu_limit), mul_input_weight ? 1 : 0, mul_output_weight ? 1 : 0,
        use_noatomic_w2 ? 1 : 0, stream);
}

static torch::Tensor q8_shared_expert_op(
    const torch::Tensor& x, const torch::Tensor& q_gu, const torch::Tensor& s_gu,
    const c10::optional<torch::Tensor>& w_sg, const torch::Tensor& q_dn, const torch::Tensor& s_dn,
    torch::Tensor mid, const c10::optional<torch::Tensor>& sg, double swiglu_limit) {
    auto xc = x.is_contiguous() ? x : x.contiguous();
    const int K = static_cast<int>(xc.size(-1));
    const int B = static_cast<int>(xc.numel() / K);
    const int M = static_cast<int>(q_dn.size(1));
    TORCH_CHECK(B >= 1 && B <= 8, "q8_shared_expert: 1 <= B <= 8");
    auto out_sizes = xc.sizes().vec();
    out_sizes.back() = K;
    auto out = torch::empty(out_sizes, xc.options());
    const void* wsg_ptr = (w_sg.has_value() && w_sg.value().defined() && w_sg.value().numel() > 0)
                              ? w_sg.value().data_ptr() : nullptr;
    void* sg_ptr = (sg.has_value() && sg.value().defined() && sg.value().numel() > 0)
                       ? sg.value().data_ptr() : nullptr;
    TORCH_CHECK(wsg_ptr == nullptr || sg_ptr != nullptr, "q8_shared_expert: sg scratch required when w_sg is set");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(xc.get_device()).stream();
    int rc = ga100_turbo::launch_ga100_q8_shared_expert(
        xc.data_ptr(), q_gu.data_ptr(), s_gu.data_ptr(), wsg_ptr,
        q_dn.data_ptr(), s_dn.data_ptr(), mid.data_ptr(), sg_ptr, out.data_ptr(),
        B, K, M, static_cast<float>(swiglu_limit), stream);
    TORCH_CHECK(rc == 0, "launch_ga100_q8_shared_expert failed: ", cudaGetErrorString(static_cast<cudaError_t>(rc)), " (", rc, ")");
    return out;
}

static void topk8_256_softmax_op(
    const torch::Tensor& gating, torch::Tensor topk_weights, torch::Tensor topk_ids, bool renormalize) {
    auto gc = gating.is_contiguous() ? gating : gating.contiguous();
    const int B = static_cast<int>(gc.size(0));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gc.get_device()).stream();
    ga100_turbo::launch_ga100_topk8_256_softmax(
        gc.data_ptr(), topk_weights.data_ptr(), topk_ids.data_ptr(), B, renormalize ? 1 : 0, stream);
}

static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> q6_quantize_weight_op(const torch::Tensor& w) {
    TORCH_CHECK(w.dim() == 2 && w.scalar_type() == torch::kBFloat16, "q6_quantize_weight: bf16 [N, K]");
    auto wc = w.contiguous();
    const int64_t N = wc.size(0), K = wc.size(1);
    TORCH_CHECK(K % 32 == 0, "q6_quantize_weight: K % 32");
    auto ql = torch::empty({N, K / 2}, wc.options().dtype(torch::kUInt8));
    auto qh = torch::empty({N, K / 4}, wc.options().dtype(torch::kUInt8));
    auto sc = torch::empty({N, K / 32}, wc.options().dtype(torch::kFloat16));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(wc.get_device()).stream();
    ga100_turbo::launch_ga100_q6_quantize_weight(wc.data_ptr(), ql.data_ptr(), qh.data_ptr(), sc.data_ptr(), N, K, stream);
    return {ql, qh, sc};
}

static torch::Tensor q6_gemv_op(
    const torch::Tensor& x, const torch::Tensor& ql, const torch::Tensor& qh, const torch::Tensor& sc,
    const c10::optional<torch::Tensor>& bias, int64_t rows_per_cta) {
    auto xc = x.is_contiguous() ? x : x.contiguous();
    const int K = static_cast<int>(xc.size(-1));
    const int B = static_cast<int>(xc.numel() / K);
    const int N = static_cast<int>(ql.size(0));
    TORCH_CHECK(B >= 1 && B <= 8, "q6_gemv: 1 <= B <= 8");
    auto out_sizes = xc.sizes().vec();
    out_sizes.back() = N;
    auto out = torch::empty(out_sizes, xc.options());
    const void* bias_ptr = (bias.has_value() && bias.value().defined() && bias.value().numel() > 0)
                               ? bias.value().data_ptr() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(xc.get_device()).stream();
    int rc = ga100_turbo::launch_ga100_q6_gemv(
        xc.data_ptr(), ql.data_ptr(), qh.data_ptr(), sc.data_ptr(), bias_ptr, out.data_ptr(),
        B, K, N, static_cast<int>(rows_per_cta), stream);
    TORCH_CHECK(rc == 0, "launch_ga100_q6_gemv failed: ", cudaGetErrorString(static_cast<cudaError_t>(rc)), " (", rc, ")");
    return out;
}

TORCH_LIBRARY(ga100_turbo, m) {
    m.def("allreduce_bf16(Tensor input) -> Tensor");
    m.def("ring_allreduce_bf16(Tensor input, int mode) -> Tensor");
    m.def("ring_allreduce_rmsnorm_bf16(Tensor input, Tensor(a!) residual, Tensor weight, float eps, bool gemma_plus1) -> Tensor");
    m.def("fp8_paged_mqa_logits(Tensor q, Tensor kv_cache, Tensor weights, Tensor ctx_lens, Tensor block_tables, int max_model_len, int page_bytes, int max_seq_len, bool emit_page_bounds) -> (Tensor, Tensor, Tensor)");
    m.def("fp8_prefill_mqa_logits(Tensor q, Tensor k, Tensor k_scale, Tensor weights, Tensor cu_seqlen_ks, Tensor cu_seqlen_ke, int tiles_per_prog, int variant, int num_sms) -> Tensor");
    m.def("dsa_block_pruned_topk(Tensor logits, Tensor page_max, Tensor page_min, Tensor ctx_lens_flat, Tensor(a!) out_indices, int topk) -> ()");
    m.def("dsa_decode_logits_v6(Tensor q, Tensor kv_cache, Tensor weights, Tensor ctx_lens, Tensor block_tables, int max_model_len, int max_seq_len, int num_sms, int ctas_n, int variant, int skip_ctx=0) -> Tensor");
    m.def("dsa_decode_topk_v6(Tensor logits, Tensor row_ends, Tensor(a!) out_indices, int topk, int num_sms, Tensor? row_starts=None, int mode=0) -> ()");
    m.def("fused_ar_add_rms_bf16(Tensor input, Tensor residual, Tensor weight, float eps, bool gemma_plus1) -> (Tensor, Tensor)");
    m.def("fused_ar_rms_bf16(Tensor input, Tensor weight, float eps, bool gemma_plus1) -> (Tensor, Tensor)");
    m.def("fused_ar_add_rms_inplace_bf16(Tensor(a!) input, Tensor(b!) residual, Tensor weight, float eps, bool gemma_plus1) -> (Tensor(a!), Tensor(b!))");
    m.def("fused_ar_add_rms_mcta_bf16(Tensor input, Tensor residual, Tensor weight, float eps, bool gemma_plus1) -> (Tensor, Tensor)");
    m.def("fused_ar_add_rms_mcta_inplace_bf16(Tensor(a!) input, Tensor(b!) residual, Tensor weight, float eps, bool gemma_plus1) -> (Tensor(a!), Tensor(b!))");
    m.def("fused_ar_add_rms_1cta_bf16(Tensor input, Tensor residual, Tensor weight, float eps, bool gemma_plus1) -> (Tensor, Tensor)");
    m.def("fused_ar_add_rms_1cta_inplace_bf16(Tensor(a!) input, Tensor(b!) residual, Tensor weight, float eps, bool gemma_plus1) -> (Tensor(a!), Tensor(b!))");
    m.def("marlin_moe_decode_bf16(Tensor hidden_states, Tensor w1, Tensor w1_scale, Tensor w2, Tensor w2_scale, Tensor topk_ids, Tensor topk_weights, Tensor(a!) inter_buf, Tensor(b!) output, float swiglu_limit, bool mul_input_weight, bool mul_output_weight) -> ()");
    m.def("marlin_linear_decode_bf16(Tensor x, Tensor w, Tensor s, Tensor? bias) -> Tensor");
    m.def("bf16_gemv(Tensor x, Tensor w, Tensor? bias) -> Tensor");
    m.def("q8_quantize_weight(Tensor w) -> (Tensor, Tensor)");
    m.def("moe_decode_v2(Tensor x, Tensor w1, Tensor s1, Tensor w2, Tensor s2, Tensor ids, Tensor wts, Tensor(a!) gu_acc, Tensor(b!) out_acc, Tensor(c!) out, float swiglu_limit, bool mul_input_weight, bool mul_output_weight) -> ()");
    m.def("q8_gemv(Tensor x, Tensor q, Tensor s, Tensor? bias, int rows_per_cta) -> Tensor");
    m.def("q8_gemv_split2(Tensor x, Tensor q, Tensor s, int n1, int rows_per_cta) -> (Tensor, Tensor)");
    m.def("topk8_256_softmax(Tensor gating, Tensor(a!) topk_weights, Tensor(b!) topk_ids, bool renormalize) -> ()");
    m.def("q6_quantize_weight(Tensor w) -> (Tensor, Tensor, Tensor)");
    m.def("q6_gemv(Tensor x, Tensor ql, Tensor qh, Tensor s, Tensor? bias, int rows_per_cta) -> Tensor");
    m.def("q8_shared_expert(Tensor x, Tensor q_gu, Tensor s_gu, Tensor? w_sg, Tensor q_dn, Tensor s_dn, Tensor(a!) mid, Tensor(b!)? sg=None, float swiglu_limit=0.0) -> Tensor");
    m.def("moe_decode_v3(Tensor x, Tensor w1, Tensor s1, Tensor w2, Tensor s2, Tensor ids, Tensor wts, Tensor(a!) gu_acc, Tensor(b!) inter_h, Tensor(c!) out_acc, Tensor(d!) out, float swiglu_limit, bool mul_input_weight, bool mul_output_weight, bool use_noatomic_w2) -> ()");
}

TORCH_LIBRARY_IMPL(ga100_turbo, CUDA, m) {
    m.impl("allreduce_bf16", allreduce_bf16_op);
    m.impl("ring_allreduce_bf16", ring_allreduce_bf16_op);
    m.impl("ring_allreduce_rmsnorm_bf16", ring_allreduce_rmsnorm_bf16_op);
    m.impl("fp8_paged_mqa_logits", fp8_paged_mqa_logits_op);
    m.impl("fp8_prefill_mqa_logits", fp8_prefill_mqa_logits_op);
    m.impl("dsa_block_pruned_topk", dsa_block_pruned_topk_op);
    m.impl("dsa_decode_logits_v6", dsa_decode_logits_v6_op);
    m.impl("dsa_decode_topk_v6", dsa_decode_topk_v6_op);
    m.impl("fused_ar_add_rms_bf16", fused_ar_add_rms_bf16_op);
    m.impl("fused_ar_rms_bf16", fused_ar_rms_bf16_op);
    m.impl("fused_ar_add_rms_inplace_bf16", fused_ar_add_rms_inplace_bf16_op);
    m.impl("fused_ar_add_rms_mcta_bf16", fused_ar_add_rms_mcta_bf16_op);
    m.impl("fused_ar_add_rms_mcta_inplace_bf16", fused_ar_add_rms_mcta_inplace_bf16_op);
    m.impl("fused_ar_add_rms_1cta_bf16", fused_ar_add_rms_1cta_bf16_op);
    m.impl("fused_ar_add_rms_1cta_inplace_bf16", fused_ar_add_rms_1cta_inplace_bf16_op);
    m.impl("marlin_moe_decode_bf16", marlin_moe_decode_bf16_op);
    m.impl("marlin_linear_decode_bf16", marlin_linear_decode_bf16_op);
    m.impl("bf16_gemv", bf16_gemv_op);
    m.impl("q8_quantize_weight", q8_quantize_weight_op);
    m.impl("moe_decode_v2", moe_decode_v2_op);
    m.impl("q8_gemv", q8_gemv_op);
    m.impl("q8_gemv_split2", q8_gemv_split2_op);
    m.impl("topk8_256_softmax", topk8_256_softmax_op);
    m.impl("q6_quantize_weight", q6_quantize_weight_op);
    m.impl("q6_gemv", q6_gemv_op);
    m.impl("q8_shared_expert", q8_shared_expert_op);
    m.impl("moe_decode_v3", moe_decode_v3_op);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("probe_current_device", &probe_current_device);
    m.def("create_comm", &create_comm);
    m.def("connect_comm", &connect_comm);
    m.def("set_p2p_mode", &set_p2p_mode);
    m.def("set_mcta_mode", &set_mcta_mode);
    m.def("set_coop_caps", &set_coop_caps);
    m.def("get_dispatch_info", &get_dispatch_info);
    m.def("set_mcta_seq_for_test", &set_mcta_seq_for_test);
    m.def("destroy_comm", &destroy_comm);
    m.def("allreduce_bf16_with_handle", &allreduce_bf16_with_handle);
    m.def("create_ring_comm", &create_ring_comm);
    m.def("connect_ring_comm", &connect_ring_comm);
    m.def("destroy_ring_comm", &destroy_ring_comm);
    m.def("ring_allreduce_bf16_with_handle", &ring_allreduce_bf16_with_handle);
    m.def("ring_allreduce_rmsnorm_bf16_with_handle", &ring_allreduce_rmsnorm_bf16_with_handle);
    m.def("fp8_paged_mqa_logits", &fp8_paged_mqa_logits_op);
    m.def("fp8_prefill_mqa_logits", &fp8_prefill_mqa_logits_op);
    m.def("dsa_block_pruned_topk", &dsa_block_pruned_topk_op);
    m.def("dsa_decode_logits_v6", &dsa_decode_logits_v6_op);
    m.def("dsa_decode_topk_v6", &dsa_decode_topk_v6_op);
    m.def("fused_ar_add_rms_inplace_bf16", &fused_ar_add_rms_inplace_bf16_op);
    m.def("marlin_moe_decode_bf16", &marlin_moe_decode_bf16_op);
    m.def("marlin_linear_decode_bf16", &marlin_linear_decode_bf16_op);
    m.def("bf16_gemv", &bf16_gemv_op);
}
