#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

void init_flash_attn_smem();

void launch_coop_rmsnorm_quant_nvfp4_blocked(
    const void* hidden_states,
    const void* weight,
    float* d_rstd,
    uint32_t* d_sync_state,
    void* out_fp4,
    void* out_sf_blocked,
    float* d_alphas,
    float gs0,
    float gs1,
    float gs2,
    int M_valid,
    int M_pad,
    float eps,
    cudaStream_t s);

void launch_quantize_nvfp4_blocked_u32(
    const void* x_bf16,
    const float* d_global_amax,
    void* out_fp4,
    void* out_sf_blocked,
    float* d_alpha_o,
    float gs0,
    int M_valid,
    int M_pad,
    cudaStream_t s);

void launch_swizzle_qkv_weight_scales(
    const void* q_scale,
    const void* k_scale,
    const void* v_scale,
    void* q_sf_b,
    void* k_sf_b,
    void* v_sf_b,
    cudaStream_t s);

void launch_swizzle_o_weight_scales(
    const void* o_scale,
    void* o_sf_b,
    cudaStream_t s);

void launch_k_post_rmsnorm_rope(
    void* k,
    const void* k_norm_w,
    const void* cos,
    const void* sin,
    const float* d_alpha_k,
    float* d_amax_attn_zero,
    int B,
    int S,
    float eps,
    cudaStream_t s);

void launch_v_scale_post(
    void* v,
    const float* d_alpha_v,
    int B,
    int S,
    cudaStream_t s);

bool can_use_coop_flash_oquant(int B, int S, int M, int M_pad);

void launch_flash_attn_fused_qrope_amax(
    const void* q_raw,
    const void* k_rope,
    const void* v,
    const void* attn_mask,
    const void* q_norm_w,
    const void* cos,
    const void* sin,
    const float* d_alpha_q,
    void* out,
    float* d_global_amax,
    int B,
    int S,
    float scale,
    float eps,
    cudaStream_t s);

void launch_flash_attn_fused_qrope_coop_oquant(
    const void* q_raw,
    const void* k_rope,
    const void* v,
    const void* attn_mask,
    const void* q_norm_w,
    const void* cos,
    const void* sin,
    const float* d_alpha_q,
    void* out_fp4,
    void* out_sf_blocked,
    float* d_alpha_o,
    uint32_t* d_sync_o,
    float o_gs,
    int B,
    int S,
    float scale,
    float eps,
    cudaStream_t s);

size_t get_cutlass_nvfp4_gemm_workspace_size(int M, int N, int K);

void launch_cutlass_nvfp4_gemm(
    const void* A_fp4,
    const void* B_fp4,
    const void* SFA_blocked,
    const void* SFB_blocked,
    void* D_bf16,
    const float* d_alpha_ptr,
    void* ws_ptr,
    int M,
    int N,
    int K,
    cudaStream_t s);
