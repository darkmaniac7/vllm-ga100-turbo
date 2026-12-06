#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstring>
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
    m.def("fused_ar_add_rms_inplace_bf16", &fused_ar_add_rms_inplace_bf16_op);
    m.def("marlin_moe_decode_bf16", &marlin_moe_decode_bf16_op);
    m.def("marlin_linear_decode_bf16", &marlin_linear_decode_bf16_op);
    m.def("bf16_gemv", &bf16_gemv_op);
}
