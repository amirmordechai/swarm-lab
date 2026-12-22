#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <unordered_map>
#include <vector>
#include <cstring>
#include "kernel.h"

namespace {

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        TORCH_CHECK(err == cudaSuccess, "CUDA error: ", cudaGetErrorString(err)); \
    } while (0)

struct StaticArena {
    int cap_M_pad = 0;
    size_t ws_per_gemm = 0;

    float* d_scalars = nullptr;    // [0]=amax_in, [1..3]=alphas_qkv, [4]=alpha_o, [5]=amax_attn
    uint8_t* d_q_sf_b = nullptr;
    uint8_t* d_k_sf_b = nullptr;
    uint8_t* d_v_sf_b = nullptr;
    uint8_t* d_o_sf_b = nullptr;

    void* d_dyn_slab = nullptr;
    float* d_rstd = nullptr;
    void* d_attn_out = nullptr;
    void* d_x_fp4 = nullptr;
    void* d_x_sf_b = nullptr;
    void* d_q_buf = nullptr;
    void* d_k_buf = nullptr;
    void* d_v_buf = nullptr;
    void* d_out_pad = nullptr;
    void* d_ws0 = nullptr;
    void* d_ws1 = nullptr;
    void* d_ws2 = nullptr;

    bool streams_init = false;
    cudaStream_t cap_stream = nullptr;
    cudaStream_t aux_stream1 = nullptr;
    cudaStream_t aux_stream2 = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_swizzle_done = nullptr;
    cudaEvent_t ev_quant_done = nullptr;
    cudaEvent_t ev_k_done = nullptr;
    cudaEvent_t ev_v_done = nullptr;
    cudaEvent_t ev_o_swizzle_done = nullptr;

    static size_t align256(size_t x) { return (x + 255) & ~size_t(255); }

    void ensure_fixed() {
        init_flash_attn_smem();
        if (!d_scalars) {
            CUDA_CHECK(cudaMalloc(&d_scalars, 256));
            CUDA_CHECK(cudaMemset(d_scalars, 0, 256));
            CUDA_CHECK(cudaMalloc(&d_q_sf_b, 5120 * 320));
            CUDA_CHECK(cudaMalloc(&d_k_sf_b, 1024 * 320));
            CUDA_CHECK(cudaMalloc(&d_v_sf_b, 1024 * 320));
            CUDA_CHECK(cudaMalloc(&d_o_sf_b, 5120 * 320));
        }
        if (!streams_init) {
            int low_p = 0, high_p = 0;
            CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_p, &high_p));
            CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaStreamCreateWithPriority(&aux_stream1, cudaStreamNonBlocking, high_p));
            CUDA_CHECK(cudaStreamCreateWithPriority(&aux_stream2, cudaStreamNonBlocking, high_p));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_start, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_swizzle_done, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_quant_done, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_k_done, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_v_done, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_o_swizzle_done, cudaEventDisableTiming));
            streams_init = true;
        }
    }

    void ensure_dynamic(int M_pad, size_t req_ws) {
        ensure_fixed();
        if (M_pad <= cap_M_pad && req_ws <= ws_per_gemm) {
            return;
        }
        int new_M = std::max(M_pad, cap_M_pad);
        size_t new_ws = std::max(req_ws, ws_per_gemm);

        size_t sz_rstd = align256(static_cast<size_t>(new_M) * sizeof(float));
        size_t sz_attn = align256(static_cast<size_t>(new_M) * 5120 * 2);
        size_t sz_xfp4 = align256(static_cast<size_t>(new_M) * 2560);
        size_t sz_xsf  = align256(static_cast<size_t>(new_M) * 320);
        size_t sz_q    = align256(static_cast<size_t>(new_M) * 5120 * 2);
        size_t sz_k    = align256(static_cast<size_t>(new_M) * 1024 * 2);
        size_t sz_v    = align256(static_cast<size_t>(new_M) * 1024 * 2);
        size_t sz_opad = align256(static_cast<size_t>(new_M) * 5120 * 2);
        size_t sz_ws   = align256(new_ws);

        size_t total = sz_rstd + sz_attn + sz_xfp4 + sz_xsf + sz_q + sz_k + sz_v + sz_opad + 3 * sz_ws;
        if (d_dyn_slab) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaFree(d_dyn_slab));
            d_dyn_slab = nullptr;
        }
        CUDA_CHECK(cudaMalloc(&d_dyn_slab, total));
        cap_M_pad = new_M;
        ws_per_gemm = new_ws;

        uint8_t* p = static_cast<uint8_t*>(d_dyn_slab);
        d_rstd     = reinterpret_cast<float*>(p); p += sz_rstd;
        d_attn_out = p; p += sz_attn;
        d_x_fp4    = p; p += sz_xfp4;
        d_x_sf_b   = p; p += sz_xsf;
        d_q_buf    = p; p += sz_q;
        d_k_buf    = p; p += sz_k;
        d_v_buf    = p; p += sz_v;
        d_out_pad  = p; p += sz_opad;
        d_ws0      = (sz_ws > 0) ? p : nullptr; p += sz_ws;
        d_ws1      = (sz_ws > 0) ? p : nullptr; p += sz_ws;
        d_ws2      = (sz_ws > 0) ? p : nullptr;
    }
};

struct PipelineArgs {
    int B, S, M, M_pad;
    const void* hidden_states;
    const void* cos;
    const void* sin;
    const void* attention_mask;
    const void* input_layernorm_weight;
    const void* q_weight_fp4;
    const void* q_scale;
    const void* k_weight_fp4;
    const void* k_scale;
    const void* v_weight_fp4;
    const void* v_scale;
    const void* o_weight_fp4;
    const void* o_scale;
    const void* q_norm_weight;
    const void* k_norm_weight;
    void* out_ptr;
    void* arena_slab;
    float q_gs, k_gs, v_gs, o_gs, eps;

    bool operator==(const PipelineArgs& o) const {
        return std::memcmp(this, &o, sizeof(PipelineArgs)) == 0;
    }
};

struct GraphCacheEntry {
    cudaGraphExec_t exec = nullptr;
    PipelineArgs args{};
};

struct GraphCacheBucket {
    static constexpr int MAX_SLOTS = 8;
    GraphCacheEntry slots[MAX_SLOTS]{};
    int count = 0;
    int next_evict = 0;
};

static StaticArena g_arena;
static std::unordered_map<uint64_t, GraphCacheBucket> g_graph_cache;

static void enqueue_pipeline_linear(const PipelineArgs& a, cudaStream_t s) {
    const int K = 5120;
    float* d_alphas_qkv = g_arena.d_scalars + 1;
    float* d_alpha_o    = g_arena.d_scalars + 4;
    float* d_amax_attn  = g_arena.d_scalars + 5;
    uint32_t* d_sync_in = reinterpret_cast<uint32_t*>(g_arena.d_scalars + 8);
    uint32_t* d_sync_o  = reinterpret_cast<uint32_t*>(g_arena.d_scalars + 12);

    launch_coop_rmsnorm_quant_nvfp4_blocked(
        a.hidden_states, a.input_layernorm_weight, g_arena.d_rstd, d_sync_in,
        g_arena.d_x_fp4, g_arena.d_x_sf_b, d_alphas_qkv,
        a.q_gs, a.k_gs, a.v_gs, a.M, a.M_pad, a.eps, s);
    launch_swizzle_qkv_weight_scales(
        a.q_scale, a.k_scale, a.v_scale,
        g_arena.d_q_sf_b, g_arena.d_k_sf_b, g_arena.d_v_sf_b, s);

    launch_cutlass_nvfp4_gemm(g_arena.d_x_fp4, a.q_weight_fp4, g_arena.d_x_sf_b, g_arena.d_q_sf_b, g_arena.d_q_buf, nullptr, g_arena.d_ws0, a.M_pad, 5120, K, s);
    launch_cutlass_nvfp4_gemm(g_arena.d_x_fp4, a.k_weight_fp4, g_arena.d_x_sf_b, g_arena.d_k_sf_b, g_arena.d_k_buf, nullptr, g_arena.d_ws0, a.M_pad, 1024, K, s);
    launch_cutlass_nvfp4_gemm(g_arena.d_x_fp4, a.v_weight_fp4, g_arena.d_x_sf_b, g_arena.d_v_sf_b, g_arena.d_v_buf, nullptr, g_arena.d_ws0, a.M_pad, 1024, K, s);

    launch_k_post_rmsnorm_rope(
        g_arena.d_k_buf, a.k_norm_weight, a.cos, a.sin,
        d_alphas_qkv + 1, d_amax_attn, a.B, a.S, a.eps, s);
    launch_v_scale_post(g_arena.d_v_buf, d_alphas_qkv + 2, a.B, a.S, s);

    launch_swizzle_o_weight_scales(a.o_scale, g_arena.d_o_sf_b, s);

    if (can_use_coop_flash_oquant(a.B, a.S, a.M, a.M_pad)) {
        launch_flash_attn_fused_qrope_coop_oquant(
            g_arena.d_q_buf, g_arena.d_k_buf, g_arena.d_v_buf, a.attention_mask,
            a.q_norm_weight, a.cos, a.sin, d_alphas_qkv + 0,
            g_arena.d_x_fp4, g_arena.d_x_sf_b, d_alpha_o, d_sync_o, a.o_gs,
            a.B, a.S, 0.08838834764831845f, a.eps, s);
    } else {
        launch_flash_attn_fused_qrope_amax(
            g_arena.d_q_buf, g_arena.d_k_buf, g_arena.d_v_buf, a.attention_mask,
            a.q_norm_weight, a.cos, a.sin, d_alphas_qkv + 0,
            g_arena.d_attn_out, d_amax_attn, a.B, a.S, 0.08838834764831845f, a.eps, s);

        launch_quantize_nvfp4_blocked_u32(
            g_arena.d_attn_out, d_amax_attn, g_arena.d_x_fp4, g_arena.d_x_sf_b, d_alpha_o,
            a.o_gs, a.M, a.M_pad, s);
    }

    void* d_o_out = (a.M_pad == a.M) ? a.out_ptr : g_arena.d_out_pad;
    launch_cutlass_nvfp4_gemm(g_arena.d_x_fp4, a.o_weight_fp4, g_arena.d_x_sf_b, g_arena.d_o_sf_b, d_o_out, d_alpha_o, g_arena.d_ws0, a.M_pad, 5120, K, s);
    if (a.M_pad != a.M) {
        CUDA_CHECK(cudaMemcpyAsync(a.out_ptr, g_arena.d_out_pad, static_cast<size_t>(a.M) * 5120 * 2, cudaMemcpyDeviceToDevice, s));
    }
}

static cudaGraph_t capture_pipeline_graph(const PipelineArgs& a) {
    const int K = 5120;
    float* d_alphas_qkv = g_arena.d_scalars + 1;
    float* d_alpha_o    = g_arena.d_scalars + 4;
    float* d_amax_attn  = g_arena.d_scalars + 5;
    uint32_t* d_sync_in = reinterpret_cast<uint32_t*>(g_arena.d_scalars + 8);
    uint32_t* d_sync_o  = reinterpret_cast<uint32_t*>(g_arena.d_scalars + 12);

    cudaStream_t s0 = g_arena.cap_stream;
    cudaStream_t s1 = g_arena.aux_stream1;
    cudaStream_t s2 = g_arena.aux_stream2;

    CUDA_CHECK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeThreadLocal));

    // Fork 1: coalesced QKV weight-scale swizzle on s1 in parallel with zero-normbuf rmsnorm+quant on s0
    CUDA_CHECK(cudaEventRecord(g_arena.ev_start, s0));
    CUDA_CHECK(cudaStreamWaitEvent(s1, g_arena.ev_start, 0));

    launch_swizzle_qkv_weight_scales(
        a.q_scale, a.k_scale, a.v_scale,
        g_arena.d_q_sf_b, g_arena.d_k_sf_b, g_arena.d_v_sf_b, s1);
    CUDA_CHECK(cudaEventRecord(g_arena.ev_swizzle_done, s1));

    launch_coop_rmsnorm_quant_nvfp4_blocked(
        a.hidden_states, a.input_layernorm_weight, g_arena.d_rstd, d_sync_in,
        g_arena.d_x_fp4, g_arena.d_x_sf_b, d_alphas_qkv,
        a.q_gs, a.k_gs, a.v_gs, a.M, a.M_pad, a.eps, s0);

    CUDA_CHECK(cudaStreamWaitEvent(s0, g_arena.ev_swizzle_done, 0));

    // Fork 2: Parallel Q (s0), K+K_post (s1), V+V_scale (s2)
    CUDA_CHECK(cudaEventRecord(g_arena.ev_quant_done, s0));
    CUDA_CHECK(cudaStreamWaitEvent(s1, g_arena.ev_quant_done, 0));
    CUDA_CHECK(cudaStreamWaitEvent(s2, g_arena.ev_quant_done, 0));

    // s0: Q GEMM (5x larger than K/V)
    launch_cutlass_nvfp4_gemm(g_arena.d_x_fp4, a.q_weight_fp4, g_arena.d_x_sf_b, g_arena.d_q_sf_b, g_arena.d_q_buf, nullptr, g_arena.d_ws0, a.M_pad, 5120, K, s0);

    // s1: K GEMM -> vectorized K-RMSNorm+RoPE + zero d_amax_attn -> O-scale swizzle (overlapped with FlashAttn!)
    launch_cutlass_nvfp4_gemm(g_arena.d_x_fp4, a.k_weight_fp4, g_arena.d_x_sf_b, g_arena.d_k_sf_b, g_arena.d_k_buf, nullptr, g_arena.d_ws1, a.M_pad, 1024, K, s1);
    launch_k_post_rmsnorm_rope(
        g_arena.d_k_buf, a.k_norm_weight, a.cos, a.sin,
        d_alphas_qkv + 1, d_amax_attn, a.B, a.S, a.eps, s1);
    CUDA_CHECK(cudaEventRecord(g_arena.ev_k_done, s1));
    launch_swizzle_o_weight_scales(a.o_scale, g_arena.d_o_sf_b, s1);
    CUDA_CHECK(cudaEventRecord(g_arena.ev_o_swizzle_done, s1));

    // s2: V GEMM -> V-scale (overlapped with Q GEMM!)
    launch_cutlass_nvfp4_gemm(g_arena.d_x_fp4, a.v_weight_fp4, g_arena.d_x_sf_b, g_arena.d_v_sf_b, g_arena.d_v_buf, nullptr, g_arena.d_ws2, a.M_pad, 1024, K, s2);
    launch_v_scale_post(g_arena.d_v_buf, d_alphas_qkv + 2, a.B, a.S, s2);
    CUDA_CHECK(cudaEventRecord(g_arena.ev_v_done, s2));

    // Join before FlashAttn
    CUDA_CHECK(cudaStreamWaitEvent(s0, g_arena.ev_k_done, 0));
    CUDA_CHECK(cudaStreamWaitEvent(s0, g_arena.ev_v_done, 0));

    // Stage 4+5(+6) FUSED: On-the-fly Q-Scale + Q-RMSNorm + Q-RoPE inside 5:1 GQA FlashAttn
    // When resident CTAs fit, fuse O-Proj NVFP4 quantization directly into FlashGQA epilogue (ZERO BF16 round-trip)!
    if (can_use_coop_flash_oquant(a.B, a.S, a.M, a.M_pad)) {
        launch_flash_attn_fused_qrope_coop_oquant(
            g_arena.d_q_buf, g_arena.d_k_buf, g_arena.d_v_buf, a.attention_mask,
            a.q_norm_weight, a.cos, a.sin, d_alphas_qkv + 0,
            g_arena.d_x_fp4, g_arena.d_x_sf_b, d_alpha_o, d_sync_o, a.o_gs,
            a.B, a.S, 0.08838834764831845f, a.eps, s0);
    } else {
        launch_flash_attn_fused_qrope_amax(
            g_arena.d_q_buf, g_arena.d_k_buf, g_arena.d_v_buf, a.attention_mask,
            a.q_norm_weight, a.cos, a.sin, d_alphas_qkv + 0,
            g_arena.d_attn_out, d_amax_attn, a.B, a.S, 0.08838834764831845f, a.eps, s0);

        // Stage 6: Coalesced u32 NVFP4 Quantization (direct PDL from FlashAttn)
        launch_quantize_nvfp4_blocked_u32(
            g_arena.d_attn_out, d_amax_attn, g_arena.d_x_fp4, g_arena.d_x_sf_b, d_alpha_o,
            a.o_gs, a.M, a.M_pad, s0);
    }

    CUDA_CHECK(cudaStreamWaitEvent(s0, g_arena.ev_o_swizzle_done, 0));

    void* d_o_out = (a.M_pad == a.M) ? a.out_ptr : g_arena.d_out_pad;
    launch_cutlass_nvfp4_gemm(g_arena.d_x_fp4, a.o_weight_fp4, g_arena.d_x_sf_b, g_arena.d_o_sf_b, d_o_out, d_alpha_o, g_arena.d_ws0, a.M_pad, 5120, K, s0);
    if (a.M_pad != a.M) {
        CUDA_CHECK(cudaMemcpyAsync(a.out_ptr, g_arena.d_out_pad, static_cast<size_t>(a.M) * 5120 * 2, cudaMemcpyDeviceToDevice, s0));
    }

    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(s0, &graph));
    return graph;
}

} // namespace

torch::Tensor run(
    const torch::Tensor& hidden_states,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    const torch::Tensor& attention_mask,
    const torch::Tensor& input_layernorm_weight,
    const torch::Tensor& q_weight_fp4,
    const torch::Tensor& q_scale,
    double q_global_scale,
    const torch::Tensor& k_weight_fp4,
    const torch::Tensor& k_scale,
    double k_global_scale,
    const torch::Tensor& v_weight_fp4,
    const torch::Tensor& v_scale,
    double v_global_scale,
    const torch::Tensor& o_weight_fp4,
    const torch::Tensor& o_scale,
    double o_global_scale,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    double rms_norm_eps)
{
    const int B = hidden_states.size(0);
    const int S = hidden_states.size(1);
    const int M = B * S;
    const int M_pad = ((M + 127) / 128) * 128;

    cudaStream_t s = at::cuda::getCurrentCUDAStream();

    if (M_pad > g_arena.cap_M_pad) {
        size_t req_ws = std::max(
            get_cutlass_nvfp4_gemm_workspace_size(M_pad, 5120, 5120),
            get_cutlass_nvfp4_gemm_workspace_size(M_pad, 1024, 5120));
        g_arena.ensure_dynamic(M_pad, req_ws);
    }

    auto out = torch::empty({B, S, 5120}, hidden_states.options());

    PipelineArgs a{};
    a.B = B;
    a.S = S;
    a.M = M;
    a.M_pad = M_pad;
    a.hidden_states = hidden_states.data_ptr();
    a.cos = cos.data_ptr();
    a.sin = sin.data_ptr();
    a.attention_mask = attention_mask.data_ptr();
    a.input_layernorm_weight = input_layernorm_weight.data_ptr();
    a.q_weight_fp4 = q_weight_fp4.data_ptr();
    a.q_scale = q_scale.data_ptr();
    a.k_weight_fp4 = k_weight_fp4.data_ptr();
    a.k_scale = k_scale.data_ptr();
    a.v_weight_fp4 = v_weight_fp4.data_ptr();
    a.v_scale = v_scale.data_ptr();
    a.o_weight_fp4 = o_weight_fp4.data_ptr();
    a.o_scale = o_scale.data_ptr();
    a.q_norm_weight = q_norm_weight.data_ptr();
    a.k_norm_weight = k_norm_weight.data_ptr();
    a.out_ptr = out.data_ptr();
    a.arena_slab = g_arena.d_dyn_slab;
    a.q_gs = static_cast<float>(q_global_scale);
    a.k_gs = static_cast<float>(k_global_scale);
    a.v_gs = static_cast<float>(v_global_scale);
    a.o_gs = static_cast<float>(o_global_scale);
    a.eps = static_cast<float>(rms_norm_eps);

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(s, &cap_status);
    if (cap_status != cudaStreamCaptureStatusNone) {
        enqueue_pipeline_linear(a, s);
        return out;
    }

    uint64_t shape_key = (static_cast<uint64_t>(B) << 32) | static_cast<uint64_t>(S);
    auto& bucket = g_graph_cache[shape_key];
    for (int i = 0; i < bucket.count; ++i) {
        if (bucket.slots[i].exec != nullptr && bucket.slots[i].args == a) {
            CUDA_CHECK(cudaGraphLaunch(bucket.slots[i].exec, s));
            return out;
        }
    }

    cudaGraph_t new_graph = capture_pipeline_graph(a);
    int slot_idx = 0;
    if (bucket.count < GraphCacheBucket::MAX_SLOTS) {
        slot_idx = bucket.count++;
        CUDA_CHECK(cudaGraphInstantiate(&bucket.slots[slot_idx].exec, new_graph, 0));
    } else {
        slot_idx = bucket.next_evict;
        bucket.next_evict = (bucket.next_evict + 1) % GraphCacheBucket::MAX_SLOTS;
        auto& entry = bucket.slots[slot_idx];
        cudaGraphExecUpdateResultInfo info{};
        cudaError_t upd = cudaGraphExecUpdate(entry.exec, new_graph, &info);
        if (upd != cudaSuccess || info.result != cudaGraphExecUpdateSuccess) {
            cudaGetLastError();
            CUDA_CHECK(cudaGraphExecDestroy(entry.exec));
            entry.exec = nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&entry.exec, new_graph, 0));
        }
    }
    CUDA_CHECK(cudaGraphDestroy(new_graph));
    bucket.slots[slot_idx].args = a;

    CUDA_CHECK(cudaGraphLaunch(bucket.slots[slot_idx].exec, s));
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run, "NVFP4 CUTLASS SM120 + Fused On-the-Fly Q-RMSNorm+RoPE 5:1 GQA FlashAttention");
}
