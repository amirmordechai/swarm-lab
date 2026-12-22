#include "kernel.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/tensor_ref.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;

static constexpr float LOG2E = 1.44269504088896340736f;

// =========================================================================
// Blackwell Programmatic Dependent Launch (PDL) Helpers
// =========================================================================

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

template <typename KernelFunc, typename... Args>
static inline void launch_pdl(
    KernelFunc kernel,
    dim3 grid,
    dim3 block,
    size_t smem,
    cudaStream_t s,
    Args... args)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, args...);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("PDL launch failed: ") + cudaGetErrorString(err));
    }
}

// =========================================================================
// Helper device functions
// =========================================================================

__device__ __forceinline__ void atomicMaxFloatNonNeg(float* addr, float val) {
    uint32_t u = __float_as_uint(val);
    atomicMax(reinterpret_cast<uint32_t*>(addr), u);
}

__device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2(float lo, float hi) {
    uint32_t out;
    asm volatile(
        "{\n"
        ".reg .b8 byte0;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %1, %2;\n"
        "cvt.u32.u8 %0, byte0;\n"
        "}\n"
        : "=r"(out)
        : "f"(hi), "f"(lo)
    );
    return static_cast<uint8_t>(out);
}

__device__ __forceinline__ uint32_t bf16x2_mul_rn(uint32_t a, uint32_t b) {
    uint32_t d;
    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ uint32_t bf16x2_add_rn(uint32_t a, uint32_t b) {
    uint32_t d;
    asm volatile("add.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ uint32_t ptx_ld_acquire_gpu_u32(const uint32_t* addr) {
    uint32_t val;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
}

__device__ __forceinline__ void ptx_st_release_gpu_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ptx_atom_add_acq_rel_gpu_u32(uint32_t* addr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ void ptx_atom_max_gpu_u32(uint32_t* addr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.max.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory");
    (void)old;
}

// Lock-free GPU-scope arrival barrier with ping-pong amax reduction (CUDA-Graph-safe, zero memset)
// sync_state layout: [0]=arrive_count, [1]=generation, [2]=amax_buf[0], [3]=amax_buf[1]
__device__ __forceinline__ float coop_barrier_amax_gpu(
    uint32_t* __restrict__ sync_state,
    uint32_t gen,
    float cta_amax,
    uint32_t num_ctas)
{
    __shared__ float smem_global_amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        ptx_atom_max_gpu_u32(&sync_state[2u + (gen & 1u)], __float_as_uint(cta_amax));
        uint32_t arrived = ptx_atom_add_acq_rel_gpu_u32(&sync_state[0], 1u) + 1u;
        if (arrived == num_ctas) {
            sync_state[0] = 0u;
            sync_state[2u + ((gen + 1u) & 1u)] = 0u;
            ptx_st_release_gpu_u32(&sync_state[1], gen + 1u);
        } else {
            while (ptx_ld_acquire_gpu_u32(&sync_state[1]) == gen) {
                asm volatile("nanosleep.u32 32;");
            }
        }
        smem_global_amax = __uint_as_float(ptx_ld_acquire_gpu_u32(&sync_state[2u + (gen & 1u)]));
    }
    __syncthreads();
    return smem_global_amax;
}

// =========================================================================
// Kernel 1A: Single-Kernel Register-Resident Cooperative Input RMSNorm + NVFP4 Quant + u32 Swizzle
// For M <= 1504 (<= 188 CTAs x 8 warps): x is read ONCE, y stays in registers across barrier!
// =========================================================================

template <int WARPS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, 1) coop_rmsnorm_quant_reg_k5120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    uint32_t* __restrict__ sync_state,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf_blocked,
    float* __restrict__ d_alphas,
    float gs0,
    float gs1,
    float gs2,
    int M_valid,
    int M_pad,
    float eps)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_CTA + warp_id;

    __shared__ uint32_t smem_gen;
    __shared__ float smem_amax[WARPS_PER_CTA];
    if (threadIdx.x == 0) {
        smem_gen = ptx_ld_acquire_gpu_u32(&sync_state[1]);
    }
    __syncthreads();
    const uint32_t gen = smem_gen;

    uint32_t y_reg[80];
    float local_amax = 0.0f;

    if (row < M_valid) {
        const int2* x2 = reinterpret_cast<const int2*>(x + static_cast<int64_t>(row) * 5120);
        const int2* w2 = reinterpret_cast<const int2*>(w);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        #pragma unroll
        for (int it = 0; it < 40; ++it) {
            int2 v = __ldcs(&x2[it * 32 + lane]);
            y_reg[2 * it + 0] = static_cast<uint32_t>(v.x);
            y_reg[2 * it + 1] = static_cast<uint32_t>(v.y);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
            float2 f0 = __bfloat1622float2(b[0]);
            float2 f1 = __bfloat1622float2(b[1]);
            acc0 = __fadd_rn(acc0, __fmul_rn(f0.x, f0.x));
            acc1 = __fadd_rn(acc1, __fmul_rn(f0.y, f0.y));
            acc2 = __fadd_rn(acc2, __fmul_rn(f1.x, f1.x));
            acc3 = __fadd_rn(acc3, __fmul_rn(f1.y, f1.y));
        }

        float sum_sq = __fadd_rn(__fadd_rn(__fadd_rn(acc0, acc1), acc2), acc3);
        sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 1));
        sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 2));
        sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 4));
        sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 8));
        sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 16));

        float rstd = rsqrtf(__fadd_rn(__fmul_rn(sum_sq, 1.0f / 5120.0f), eps));
        rstd = __shfl_sync(0xffffffff, rstd, 0);

        #pragma unroll
        for (int it = 0; it < 40; ++it) {
            int2 wv = w2[it * 32 + lane];
            const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&wv);
            __nv_bfloat162 bx0 = *reinterpret_cast<const __nv_bfloat162*>(&y_reg[2 * it + 0]);
            __nv_bfloat162 bx1 = *reinterpret_cast<const __nv_bfloat162*>(&y_reg[2 * it + 1]);
            float2 f0 = __bfloat1622float2(bx0);
            float2 f1 = __bfloat1622float2(bx1);
            __nv_bfloat162 y0 = __hmul2(__floats2bfloat162_rn(__fmul_rn(f0.x, rstd), __fmul_rn(f0.y, rstd)), bw[0]);
            __nv_bfloat162 y1 = __hmul2(__floats2bfloat162_rn(__fmul_rn(f1.x, rstd), __fmul_rn(f1.y, rstd)), bw[1]);
            y_reg[2 * it + 0] = *reinterpret_cast<const uint32_t*>(&y0);
            y_reg[2 * it + 1] = *reinterpret_cast<const uint32_t*>(&y1);
            float2 yf0 = __bfloat1622float2(y0);
            float2 yf1 = __bfloat1622float2(y1);
            local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(yf0.x), fabsf(yf0.y)), fmaxf(fabsf(yf1.x), fabsf(yf1.y))));
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_down_sync(0xffffffff, local_amax, offset));
    }
    if (lane == 0) smem_amax[warp_id] = local_amax;
    __syncthreads();

    float cta_amax = 0.0f;
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int i = 0; i < WARPS_PER_CTA; ++i) {
            cta_amax = fmaxf(cta_amax, smem_amax[i]);
        }
    }

    float global_amax = coop_barrier_amax_gpu(sync_state, gen, cta_amax, gridDim.x);

    float global_encode_scale = fminf((448.0f * 6.0f) / global_amax, FLT_MAX);
    if (global_encode_scale == 0.0f) global_encode_scale = 1.0f;
    float global_decode_scale = 1.0f / global_encode_scale;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d_alphas[0] = __bfloat162float(__float2bfloat16(global_decode_scale * gs0));
        d_alphas[1] = __bfloat162float(__float2bfloat16(global_decode_scale * gs1));
        d_alphas[2] = __bfloat162float(__float2bfloat16(global_decode_scale * gs2));
    }

    if (row < M_pad) {
        int rb = row >> 7;
        int r_in = row & 127;
        int r_group = r_in >> 5;
        int r_lane = r_in & 31;
        int64_t sf_row_base = static_cast<int64_t>(rb) * 80 * 512 + (r_lane << 4) + (r_group << 2);
        uint16_t* out_fp4_row = reinterpret_cast<uint16_t*>(out_fp4 + static_cast<int64_t>(row) * 2560);

        if (row >= M_valid) {
            #pragma unroll
            for (int it = 0; it < 40; ++it) {
                out_fp4_row[it * 32 + lane] = 0u;
                if ((lane & 15) == 0) {
                    int cb = it * 2 + (lane >> 4);
                    *reinterpret_cast<uint32_t*>(out_sf_blocked + sf_row_base + cb * 512) = 0u;
                }
            }
            return;
        }

        #pragma unroll
        for (int it = 0; it < 40; ++it) {
            __nv_bfloat162 by0 = *reinterpret_cast<const __nv_bfloat162*>(&y_reg[2 * it + 0]);
            __nv_bfloat162 by1 = *reinterpret_cast<const __nv_bfloat162*>(&y_reg[2 * it + 1]);
            float2 f0 = __bfloat1622float2(by0);
            float2 f1 = __bfloat1622float2(by1);

            float bmax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 2));

            float ds_f = __fmul_rn(__fmul_rn(bmax, 1.0f / 6.0f), global_encode_scale);
            ds_f = fminf(fmaxf(ds_f, -448.0f), 448.0f);
            __nv_fp8_e4m3 ds_fp8(ds_f);

            float ds_quant = static_cast<float>(ds_fp8);
            float encode_scale = fminf(1.0f / (ds_quant * global_decode_scale), FLT_MAX);

            uint8_t p0 = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(f0.x * encode_scale, -6.0f), 6.0f),
                fminf(fmaxf(f0.y * encode_scale, -6.0f), 6.0f));
            uint8_t p1 = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(f1.x * encode_scale, -6.0f), 6.0f),
                fminf(fmaxf(f1.y * encode_scale, -6.0f), 6.0f));
            out_fp4_row[it * 32 + lane] = static_cast<uint16_t>(p0) | (static_cast<uint16_t>(p1) << 8);

            uint32_t sb0 = static_cast<uint32_t>(ds_fp8.__x);
            uint32_t sb1 = __shfl_down_sync(0xffffffff, sb0, 4);
            uint32_t sb2 = __shfl_down_sync(0xffffffff, sb0, 8);
            uint32_t sb3 = __shfl_down_sync(0xffffffff, sb0, 12);
            if ((lane & 15) == 0) {
                uint32_t sf_u32 = sb0 | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
                int cb = it * 2 + (lane >> 4);
                *reinterpret_cast<uint32_t*>(out_sf_blocked + sf_row_base + cb * 512) = sf_u32;
            }
        }
    }
    pdl_launch_dependents();
}

// =========================================================================
// Kernel 1B: Single-Kernel Persistent L2-Streaming Cooperative Input RMSNorm + NVFP4 Quant
// For M > 1504 (188 CTAs x 256 threads):
//   Pass 1: reads x ONCE per row (kept in regs during rstd+amax), stores d_rstd
//   Barrier: lock-free PTX GPU-scope atomic barrier
//   Pass 2: REVERSE row order so last 128 MB of x hits L2 cache!
// =========================================================================

__global__ void __launch_bounds__(256, 3) coop_rmsnorm_quant_l2_k5120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ d_rstd,
    uint32_t* __restrict__ sync_state,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf_blocked,
    float* __restrict__ d_alphas,
    float gs0,
    float gs1,
    float gs2,
    int M_valid,
    int M_pad,
    float eps)
{
    constexpr int WARPS_PER_CTA = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_global = blockIdx.x * WARPS_PER_CTA + warp_id;
    const int total_warps = gridDim.x * WARPS_PER_CTA;

    __shared__ uint32_t smem_gen;
    __shared__ float smem_amax[WARPS_PER_CTA];
    if (threadIdx.x == 0) {
        smem_gen = ptx_ld_acquire_gpu_u32(&sync_state[1]);
    }
    __syncthreads();
    const uint32_t gen = smem_gen;

    const float4* w4 = reinterpret_cast<const float4*>(w);
    __nv_bfloat162 amax2 = __float2bfloat162_rn(0.0f);

    // Pass 1: forward row order, high-occupancy (16 warps/SM, ~56 regs, 0 spills, 160KB fits in 228KB L1D)
    for (int row = warp_global; row < M_valid; row += total_warps) {
        const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<int64_t>(row) * 5120);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        #pragma unroll 4
        for (int it = 0; it < 20; ++it) {
            float4 v = x4[it * 32 + lane];
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
            float2 f0 = __bfloat1622float2(b[0]);
            float2 f1 = __bfloat1622float2(b[1]);
            float2 f2 = __bfloat1622float2(b[2]);
            float2 f3 = __bfloat1622float2(b[3]);
            acc0 = __fadd_rn(acc0, __fadd_rn(__fmul_rn(f0.x, f0.x), __fmul_rn(f2.x, f2.x)));
            acc1 = __fadd_rn(acc1, __fadd_rn(__fmul_rn(f0.y, f0.y), __fmul_rn(f2.y, f2.y)));
            acc2 = __fadd_rn(acc2, __fadd_rn(__fmul_rn(f1.x, f1.x), __fmul_rn(f3.x, f3.x)));
            acc3 = __fadd_rn(acc3, __fadd_rn(__fmul_rn(f1.y, f1.y), __fmul_rn(f3.y, f3.y)));
        }

        float sum_sq = __fadd_rn(__fadd_rn(__fadd_rn(acc0, acc1), acc2), acc3);
        sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 1));
        sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 2));
        sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 4));
        sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 8));
        sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 16));

        float rstd = rsqrtf(__fadd_rn(__fmul_rn(sum_sq, 1.0f / 5120.0f), eps));
        rstd = __shfl_sync(0xffffffff, rstd, 0);
        if (lane == 0) d_rstd[row] = rstd;

        // Re-read row from L1D/L2 with float4 to compute exact bf16 amax using BF16x2 abs+max
        #pragma unroll 4
        for (int it = 0; it < 20; ++it) {
            int idx4 = it * 32 + lane;
            float4 vx = x4[idx4];
            float4 vw = w4[idx4];
            const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
            const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(bx[i]);
                __nv_bfloat162 y = __hmul2(__floats2bfloat162_rn(__fmul_rn(f.x, rstd), __fmul_rn(f.y, rstd)), bw[i]);
                amax2 = __hmax2(amax2, __habs2(y));
            }
        }
    }
    float2 amax_f2 = __bfloat1622float2(amax2);
    float local_amax = fmaxf(amax_f2.x, amax_f2.y);

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_down_sync(0xffffffff, local_amax, offset));
    }
    if (lane == 0) smem_amax[warp_id] = local_amax;
    __syncthreads();

    float cta_amax = 0.0f;
    if (threadIdx.x == 0) {
        float m0 = fmaxf(fmaxf(smem_amax[0], smem_amax[1]), fmaxf(smem_amax[2], smem_amax[3]));
        float m1 = fmaxf(fmaxf(smem_amax[4], smem_amax[5]), fmaxf(smem_amax[6], smem_amax[7]));
        cta_amax = fmaxf(m0, m1);
    }

    float global_amax = coop_barrier_amax_gpu(sync_state, gen, cta_amax, gridDim.x);

    float global_encode_scale = fminf((448.0f * 6.0f) / global_amax, FLT_MAX);
    if (global_encode_scale == 0.0f) global_encode_scale = 1.0f;
    float global_decode_scale = 1.0f / global_encode_scale;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d_alphas[0] = __bfloat162float(__float2bfloat16(global_decode_scale * gs0));
        d_alphas[1] = __bfloat162float(__float2bfloat16(global_decode_scale * gs1));
        d_alphas[2] = __bfloat162float(__float2bfloat16(global_decode_scale * gs2));
    }

    // Pass 2: REVERSE row order, 100% coalesced warp-per-row float4 loads + uint32_t FP4 stores!
    for (int r = M_pad - 1 - warp_global; r >= 0; r -= total_warps) {
        int rb = r >> 7;
        int r_in = r & 127;
        int r_group = r_in >> 5;
        int r_lane = r_in & 31;
        int64_t sf_row_base = static_cast<int64_t>(rb) * 80 * 512 + (r_lane << 4) + (r_group << 2);
        uint32_t* out_fp4_row = reinterpret_cast<uint32_t*>(out_fp4 + static_cast<int64_t>(r) * 2560);

        if (r >= M_valid) {
            #pragma unroll 4
            for (int it = 0; it < 20; ++it) {
                out_fp4_row[it * 32 + lane] = 0u;
                if ((lane & 7) == 0) {
                    int cb = it * 4 + (lane >> 3);
                    *reinterpret_cast<uint32_t*>(out_sf_blocked + sf_row_base + cb * 512) = 0u;
                }
            }
            continue;
        }

        float rstd = d_rstd[r];
        const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<int64_t>(r) * 5120);

        #pragma unroll 4
        for (int it = 0; it < 20; ++it) {
            int idx4 = it * 32 + lane;
            float4 vx = __ldcs(&x4[idx4]);
            float4 vw = w4[idx4];
            const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
            const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);

            float yv[8];
            float bmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(bx[i]);
                __nv_bfloat162 y = __hmul2(__floats2bfloat162_rn(__fmul_rn(f.x, rstd), __fmul_rn(f.y, rstd)), bw[i]);
                float2 yf = __bfloat1622float2(y);
                yv[2 * i]     = yf.x;
                yv[2 * i + 1] = yf.y;
                bmax = fmaxf(bmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
            }

            // 2 lanes = 16 elements = 1 NVFP4 scale block -> single xor shuffle!
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1));

            float ds_f = __fmul_rn(__fmul_rn(bmax, 1.0f / 6.0f), global_encode_scale);
            ds_f = fminf(fmaxf(ds_f, -448.0f), 448.0f);
            __nv_fp8_e4m3 ds_fp8(ds_f);

            float ds_quant = static_cast<float>(ds_fp8);
            float encode_scale = fminf(1.0f / (ds_quant * global_decode_scale), FLT_MAX);

            uint32_t p0 = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(yv[0] * encode_scale, -6.0f), 6.0f),
                fminf(fmaxf(yv[1] * encode_scale, -6.0f), 6.0f));
            uint32_t p1 = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(yv[2] * encode_scale, -6.0f), 6.0f),
                fminf(fmaxf(yv[3] * encode_scale, -6.0f), 6.0f));
            uint32_t p2 = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(yv[4] * encode_scale, -6.0f), 6.0f),
                fminf(fmaxf(yv[5] * encode_scale, -6.0f), 6.0f));
            uint32_t p3 = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(yv[6] * encode_scale, -6.0f), 6.0f),
                fminf(fmaxf(yv[7] * encode_scale, -6.0f), 6.0f));
            out_fp4_row[idx4] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);

            uint32_t sb0 = static_cast<uint32_t>(ds_fp8.__x);
            uint32_t sb1 = __shfl_down_sync(0xffffffff, sb0, 2);
            uint32_t sb2 = __shfl_down_sync(0xffffffff, sb0, 4);
            uint32_t sb3 = __shfl_down_sync(0xffffffff, sb0, 6);
            if ((lane & 7) == 0) {
                uint32_t sf_u32 = sb0 | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
                int cb = it * 4 + (lane >> 3);
                *reinterpret_cast<uint32_t*>(out_sf_blocked + sf_row_base + cb * 512) = sf_u32;
            }
        }
    }
    pdl_launch_dependents();
}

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
    cudaStream_t s)
{
    constexpr int MAX_COOP_CTAS = 188;
    if (M_pad <= MAX_COOP_CTAS * 4) {
        int blocks = (M_pad + 3) / 4;
        launch_pdl(
            coop_rmsnorm_quant_reg_k5120_kernel<4>,
            dim3(blocks), dim3(128), 0, s,
            reinterpret_cast<const __nv_bfloat16*>(hidden_states),
            reinterpret_cast<const __nv_bfloat16*>(weight),
            d_sync_state,
            reinterpret_cast<uint8_t*>(out_fp4),
            reinterpret_cast<uint8_t*>(out_sf_blocked),
            d_alphas,
            gs0, gs1, gs2,
            M_valid, M_pad, eps);
    } else if (M_pad <= MAX_COOP_CTAS * 6) {
        int blocks = (M_pad + 5) / 6;
        launch_pdl(
            coop_rmsnorm_quant_reg_k5120_kernel<6>,
            dim3(blocks), dim3(192), 0, s,
            reinterpret_cast<const __nv_bfloat16*>(hidden_states),
            reinterpret_cast<const __nv_bfloat16*>(weight),
            d_sync_state,
            reinterpret_cast<uint8_t*>(out_fp4),
            reinterpret_cast<uint8_t*>(out_sf_blocked),
            d_alphas,
            gs0, gs1, gs2,
            M_valid, M_pad, eps);
    } else if (M_pad <= MAX_COOP_CTAS * 8) {
        int blocks = (M_pad + 7) / 8;
        launch_pdl(
            coop_rmsnorm_quant_reg_k5120_kernel<8>,
            dim3(blocks), dim3(256), 0, s,
            reinterpret_cast<const __nv_bfloat16*>(hidden_states),
            reinterpret_cast<const __nv_bfloat16*>(weight),
            d_sync_state,
            reinterpret_cast<uint8_t*>(out_fp4),
            reinterpret_cast<uint8_t*>(out_sf_blocked),
            d_alphas,
            gs0, gs1, gs2,
            M_valid, M_pad, eps);
    } else {
        int blocks = std::min((M_pad + 7) / 8, MAX_COOP_CTAS * 3);
        launch_pdl(
            coop_rmsnorm_quant_l2_k5120_kernel,
            dim3(blocks), dim3(256), 0, s,
            reinterpret_cast<const __nv_bfloat16*>(hidden_states),
            reinterpret_cast<const __nv_bfloat16*>(weight),
            d_rstd,
            d_sync_state,
            reinterpret_cast<uint8_t*>(out_fp4),
            reinterpret_cast<uint8_t*>(out_sf_blocked),
            d_alphas,
            gs0, gs1, gs2,
            M_valid, M_pad, eps);
    }
}

// =========================================================================
// Kernel 6: Adaptive NVFP4 Quantization for attn_output
//   - Small M (<= 2048): 1-thread-per-quad (high block count)
//   - Large M (> 2048): 100% coalesced warp-per-row reverse-L2 (1750 GB/s!)
// =========================================================================

__global__ void quantize_nvfp4_blocked_u32_smallM_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ d_global_amax,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf_blocked,
    float* __restrict__ d_alpha_o,
    float gs0,
    int M_valid,
    int M_pad)
{
    constexpr int N_COL_BLOCKS = 80;
    pdl_wait();

    float global_amax = *d_global_amax;
    float global_encode_scale = fminf((448.0f * 6.0f) / global_amax, FLT_MAX);
    if (global_encode_scale == 0.0f) global_encode_scale = 1.0f;
    float global_decode_scale = 1.0f / global_encode_scale;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_alpha_o = __bfloat162float(__float2bfloat16(global_decode_scale * gs0));
    }

    int64_t total_quads = static_cast<int64_t>(M_pad) * N_COL_BLOCKS;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t idx = tid; idx < total_quads; idx += stride) {
        int r = static_cast<int>(idx / N_COL_BLOCKS);
        int cb = static_cast<int>(idx - static_cast<int64_t>(r) * N_COL_BLOCKS);

        int rb = r >> 7;
        int r_in = r & 127;
        int r_group = r_in >> 5;
        int r_lane = r_in & 31;
        int64_t sf_off = (static_cast<int64_t>(rb) * N_COL_BLOCKS + cb) * 512 + (r_lane << 4) + (r_group << 2);

        uint4* out_fp4_u4 = reinterpret_cast<uint4*>(out_fp4 + (static_cast<int64_t>(r) * 2560 + (cb << 5)));

        if (r >= M_valid) {
            out_fp4_u4[0] = make_uint4(0, 0, 0, 0);
            out_fp4_u4[1] = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint32_t*>(out_sf_blocked + sf_off) = 0u;
            continue;
        }

        const float4* x4_base = reinterpret_cast<const float4*>(x + static_cast<int64_t>(r) * 5120 + (cb << 6));
        uint32_t sf_u32 = 0u;
        uint64_t fp4_q[4];

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            float4 v0 = __ldcs(&x4_base[sub * 2 + 0]);
            float4 v1 = __ldcs(&x4_base[sub * 2 + 1]);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);

            float vals[16];
            float bmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(b0[i]);
                vals[2 * i]     = f0.x;
                vals[2 * i + 1] = f0.y;
                bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));

                float2 f1 = __bfloat1622float2(b1[i]);
                vals[8 + 2 * i]     = f1.x;
                vals[8 + 2 * i + 1] = f1.y;
                bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            }

            float ds_f = __fmul_rn(__fmul_rn(bmax, 1.0f / 6.0f), global_encode_scale);
            ds_f = fminf(fmaxf(ds_f, -448.0f), 448.0f);
            __nv_fp8_e4m3 ds_fp8(ds_f);
            sf_u32 |= (static_cast<uint32_t>(ds_fp8.__x) << (sub * 8));

            float ds_quant = static_cast<float>(ds_fp8);
            float encode_scale = fminf(1.0f / (ds_quant * global_decode_scale), FLT_MAX);

            uint8_t packed[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float a = fminf(fmaxf(vals[2 * i] * encode_scale, -6.0f), 6.0f);
                float b = fminf(fmaxf(vals[2 * i + 1] * encode_scale, -6.0f), 6.0f);
                packed[i] = cvt_f32x2_to_e2m1x2(a, b);
            }
            fp4_q[sub] = *reinterpret_cast<uint64_t*>(packed);
        }

        *reinterpret_cast<uint32_t*>(out_sf_blocked + sf_off) = sf_u32;
        out_fp4_u4[0] = *reinterpret_cast<uint4*>(&fp4_q[0]);
        out_fp4_u4[1] = *reinterpret_cast<uint4*>(&fp4_q[2]);
    }
    pdl_launch_dependents();
}

template <int WARPS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, 4) quantize_nvfp4_blocked_u32_k5120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ d_global_amax,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf_blocked,
    float* __restrict__ d_alpha_o,
    float gs0,
    int M_valid,
    int M_pad)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_global = blockIdx.x * WARPS_PER_CTA + warp_id;
    const int total_warps = gridDim.x * WARPS_PER_CTA;
    pdl_wait();

    float global_amax = *d_global_amax;
    float global_encode_scale = fminf((448.0f * 6.0f) / global_amax, FLT_MAX);
    if (global_encode_scale == 0.0f) global_encode_scale = 1.0f;
    float global_decode_scale = 1.0f / global_encode_scale;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_alpha_o = __bfloat162float(__float2bfloat16(global_decode_scale * gs0));
    }

    // Reverse row order so recently written rows of attn_out hit the 128 MB L2 cache!
    for (int r = M_pad - 1 - warp_global; r >= 0; r -= total_warps) {
        int rb = r >> 7;
        int r_in = r & 127;
        int r_group = r_in >> 5;
        int r_lane = r_in & 31;
        int64_t sf_row_base = static_cast<int64_t>(rb) * 80 * 512 + (r_lane << 4) + (r_group << 2);
        uint32_t* out_fp4_row = reinterpret_cast<uint32_t*>(out_fp4 + static_cast<int64_t>(r) * 2560);

        if (r >= M_valid) {
            #pragma unroll 4
            for (int it = 0; it < 20; ++it) {
                out_fp4_row[it * 32 + lane] = 0u;
                if ((lane & 7) == 0) {
                    int cb = it * 4 + (lane >> 3);
                    *reinterpret_cast<uint32_t*>(out_sf_blocked + sf_row_base + cb * 512) = 0u;
                }
            }
            continue;
        }

        const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<int64_t>(r) * 5120);

        #pragma unroll 4
        for (int it = 0; it < 20; ++it) {
            int idx4 = it * 32 + lane;
            float4 vx = __ldcs(&x4[idx4]);
            const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);

            float yv[8];
            float bmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(bx[i]);
                yv[2 * i]     = f.x;
                yv[2 * i + 1] = f.y;
                bmax = fmaxf(bmax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }

            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1));

            float ds_f = __fmul_rn(__fmul_rn(bmax, 1.0f / 6.0f), global_encode_scale);
            ds_f = fminf(fmaxf(ds_f, -448.0f), 448.0f);
            __nv_fp8_e4m3 ds_fp8(ds_f);

            float ds_quant = static_cast<float>(ds_fp8);
            float encode_scale = fminf(1.0f / (ds_quant * global_decode_scale), FLT_MAX);

            uint32_t p0 = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(yv[0] * encode_scale, -6.0f), 6.0f),
                fminf(fmaxf(yv[1] * encode_scale, -6.0f), 6.0f));
            uint32_t p1 = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(yv[2] * encode_scale, -6.0f), 6.0f),
                fminf(fmaxf(yv[3] * encode_scale, -6.0f), 6.0f));
            uint32_t p2 = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(yv[4] * encode_scale, -6.0f), 6.0f),
                fminf(fmaxf(yv[5] * encode_scale, -6.0f), 6.0f));
            uint32_t p3 = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(yv[6] * encode_scale, -6.0f), 6.0f),
                fminf(fmaxf(yv[7] * encode_scale, -6.0f), 6.0f));
            out_fp4_row[idx4] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);

            uint32_t sb0 = static_cast<uint32_t>(ds_fp8.__x);
            uint32_t sb1 = __shfl_down_sync(0xffffffff, sb0, 2);
            uint32_t sb2 = __shfl_down_sync(0xffffffff, sb0, 4);
            uint32_t sb3 = __shfl_down_sync(0xffffffff, sb0, 6);
            if ((lane & 7) == 0) {
                uint32_t sf_u32 = sb0 | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
                int cb = it * 4 + (lane >> 3);
                *reinterpret_cast<uint32_t*>(out_sf_blocked + sf_row_base + cb * 512) = sf_u32;
            }
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(256, 6) quantize_nvfp4_blocked_u32_4wpr_k5120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ d_global_amax,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf_blocked,
    float* __restrict__ d_alpha_o,
    float gs0,
    int M_valid,
    int M_pad)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_local = warp_id >> 2;
    const int chunk = warp_id & 3;
    const int row_global = blockIdx.x * 2 + row_local;
    const int total_rows = gridDim.x * 2;
    pdl_wait();

    float global_amax = *d_global_amax;
    float global_encode_scale = fminf((448.0f * 6.0f) / global_amax, FLT_MAX);
    if (global_encode_scale == 0.0f) global_encode_scale = 1.0f;
    float global_decode_scale = 1.0f / global_encode_scale;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_alpha_o = __bfloat162float(__float2bfloat16(global_decode_scale * gs0));
    }

    const int it_start = chunk * 5;
    for (int r = M_pad - 1 - row_global; r >= 0; r -= total_rows) {
        int rb = r >> 7;
        int r_in = r & 127;
        int r_group = r_in >> 5;
        int r_lane = r_in & 31;
        int64_t sf_row_base = static_cast<int64_t>(rb) * 80 * 512 + (r_lane << 4) + (r_group << 2);
        uint32_t* out_fp4_row = reinterpret_cast<uint32_t*>(out_fp4 + static_cast<int64_t>(r) * 2560);

        if (r >= M_valid) {
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                int it = it_start + k;
                out_fp4_row[it * 32 + lane] = 0u;
                if ((lane & 7) == 0) {
                    int cb = it * 4 + (lane >> 3);
                    *reinterpret_cast<uint32_t*>(out_sf_blocked + sf_row_base + cb * 512) = 0u;
                }
            }
            continue;
        }

        const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<int64_t>(r) * 5120);

        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            int it = it_start + k;
            int idx4 = it * 32 + lane;
            float4 vx = __ldcs(&x4[idx4]);
            const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);

            float yv[8];
            float bmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(bx[i]);
                yv[2 * i]     = f.x;
                yv[2 * i + 1] = f.y;
                bmax = fmaxf(bmax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }

            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, 1));

            float ds_f = __fmul_rn(__fmul_rn(bmax, 1.0f / 6.0f), global_encode_scale);
            ds_f = fminf(fmaxf(ds_f, -448.0f), 448.0f);
            __nv_fp8_e4m3 ds_fp8(ds_f);

            float ds_quant = static_cast<float>(ds_fp8);
            float encode_scale = fminf(1.0f / (ds_quant * global_decode_scale), FLT_MAX);

            uint32_t p0 = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(yv[0] * encode_scale, -6.0f), 6.0f),
                fminf(fmaxf(yv[1] * encode_scale, -6.0f), 6.0f));
            uint32_t p1 = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(yv[2] * encode_scale, -6.0f), 6.0f),
                fminf(fmaxf(yv[3] * encode_scale, -6.0f), 6.0f));
            uint32_t p2 = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(yv[4] * encode_scale, -6.0f), 6.0f),
                fminf(fmaxf(yv[5] * encode_scale, -6.0f), 6.0f));
            uint32_t p3 = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(yv[6] * encode_scale, -6.0f), 6.0f),
                fminf(fmaxf(yv[7] * encode_scale, -6.0f), 6.0f));
            out_fp4_row[idx4] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);

            uint32_t sb0 = static_cast<uint32_t>(ds_fp8.__x);
            uint32_t sb1 = __shfl_down_sync(0xffffffff, sb0, 2);
            uint32_t sb2 = __shfl_down_sync(0xffffffff, sb0, 4);
            uint32_t sb3 = __shfl_down_sync(0xffffffff, sb0, 6);
            if ((lane & 7) == 0) {
                uint32_t sf_u32 = sb0 | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
                int cb = it * 4 + (lane >> 3);
                *reinterpret_cast<uint32_t*>(out_sf_blocked + sf_row_base + cb * 512) = sf_u32;
            }
        }
    }
    pdl_launch_dependents();
}

void launch_quantize_nvfp4_blocked_u32(
    const void* x_bf16,
    const float* d_global_amax,
    void* out_fp4,
    void* out_sf_blocked,
    float* d_alpha_o,
    float gs0,
    int M_valid,
    int M_pad,
    cudaStream_t s)
{
    if (M_pad <= 2048) {
        int blocks = std::min((M_pad + 1) / 2, 188 * 6);
        launch_pdl(
            quantize_nvfp4_blocked_u32_4wpr_k5120_kernel,
            dim3(blocks), dim3(256), 0, s,
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            d_global_amax,
            reinterpret_cast<uint8_t*>(out_fp4),
            reinterpret_cast<uint8_t*>(out_sf_blocked),
            d_alpha_o,
            gs0,
            M_valid, M_pad);
    } else {
        int blocks = std::min((M_pad + 7) / 8, 188 * 4);
        launch_pdl(
            quantize_nvfp4_blocked_u32_k5120_kernel<8>,
            dim3(blocks), dim3(256), 0, s,
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            d_global_amax,
            reinterpret_cast<uint8_t*>(out_fp4),
            reinterpret_cast<uint8_t*>(out_sf_blocked),
            d_alpha_o,
            gs0,
            M_valid, M_pad);
    }
}

// =========================================================================
// Kernel 2: 100% Coalesced SMEM-Transpose Weight Scale Swizzle (Split QKV / O)
//   - QKV swizzle: 280 CTAs x 128 threads, __ldcs uint4 read + uint4 coalesced write + PDL
//   - O swizzle:   200 CTAs x 128 threads, overlapped with FlashAttention on aux_stream1!
// =========================================================================

__device__ __forceinline__ void swizzle_tile_128x16_smem(
    const uint8_t* __restrict__ src_base,
    uint8_t* __restrict__ dst_base,
    int rb,
    int cb_grp)
{
    __shared__ uint32_t smem[128][17];
    const int tid = threadIdx.x;
    const int cb_base = cb_grp << 4; // 16 col-blocks = 64 bytes per row

    // Read 128 rows x 4 uint4 = 512 uint4 (4 per thread), 100% coalesced + __ldcs
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = tid + (k << 7);
        int r_in = idx >> 2;
        int c4 = idx & 3;
        int r = (rb << 7) + r_in;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(
            src_base + (static_cast<int64_t>(r) * 80 + cb_base + (c4 << 2)) * 4);
        uint4 v = __ldcs(src_u4);
        smem[r_in][(c4 << 2) + 0] = v.x;
        smem[r_in][(c4 << 2) + 1] = v.y;
        smem[r_in][(c4 << 2) + 2] = v.z;
        smem[r_in][(c4 << 2) + 3] = v.w;
    }
    __syncthreads();

    // Write 16 col-blocks x 32 r_lanes = 512 uint4 (4 per thread), 100% coalesced!
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = tid + (k << 7);
        int cb_local = idx >> 5;
        int r_lane = idx & 31;
        uint4 out_v;
        out_v.x = smem[r_lane][cb_local];
        out_v.y = smem[32 + r_lane][cb_local];
        out_v.z = smem[64 + r_lane][cb_local];
        out_v.w = smem[96 + r_lane][cb_local];
        uint4* dst_u4 = reinterpret_cast<uint4*>(
            dst_base + (static_cast<int64_t>(rb) * 80 + cb_base + cb_local) * 512 + (r_lane << 4));
        *dst_u4 = out_v;
    }
}

__global__ void __launch_bounds__(128, 4) swizzle_qkv_weight_scales_kernel(
    const uint8_t* __restrict__ q_src, uint8_t* __restrict__ q_dst,
    const uint8_t* __restrict__ k_src, uint8_t* __restrict__ k_dst,
    const uint8_t* __restrict__ v_src, uint8_t* __restrict__ v_dst)
{
    // Grid: (5, 56) -> 40 rb for Q, 8 rb for K, 8 rb for V
    int cb_grp = blockIdx.x;
    int rb_all = blockIdx.y;
    if (rb_all < 40) {
        swizzle_tile_128x16_smem(q_src, q_dst, rb_all, cb_grp);
    } else if (rb_all < 48) {
        swizzle_tile_128x16_smem(k_src, k_dst, rb_all - 40, cb_grp);
    } else {
        swizzle_tile_128x16_smem(v_src, v_dst, rb_all - 48, cb_grp);
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 4) swizzle_o_weight_scales_kernel(
    const uint8_t* __restrict__ o_src, uint8_t* __restrict__ o_dst)
{
    // Grid: (5, 40) -> 40 rb for O
    swizzle_tile_128x16_smem(o_src, o_dst, blockIdx.y, blockIdx.x);
    pdl_launch_dependents();
}

void launch_swizzle_qkv_weight_scales(
    const void* q_scale,
    const void* k_scale,
    const void* v_scale,
    void* q_sf_b,
    void* k_sf_b,
    void* v_sf_b,
    cudaStream_t s)
{
    launch_pdl(
        swizzle_qkv_weight_scales_kernel,
        dim3(5, 56), dim3(128), 0, s,
        reinterpret_cast<const uint8_t*>(q_scale), reinterpret_cast<uint8_t*>(q_sf_b),
        reinterpret_cast<const uint8_t*>(k_scale), reinterpret_cast<uint8_t*>(k_sf_b),
        reinterpret_cast<const uint8_t*>(v_scale), reinterpret_cast<uint8_t*>(v_sf_b));
}

void launch_swizzle_o_weight_scales(
    const void* o_scale,
    void* o_sf_b,
    cudaStream_t s)
{
    launch_pdl(
        swizzle_o_weight_scales_kernel,
        dim3(5, 40), dim3(128), 0, s,
        reinterpret_cast<const uint8_t*>(o_scale), reinterpret_cast<uint8_t*>(o_sf_b));
}

// =========================================================================
// Kernel 4A: Vectorized BF16x2 Overlapped K-Only Scale + Per-Head RMSNorm + RoPE
// Runs on high-prio aux_stream1 during Q GEMM, preloads k_w/cos/sin before pdl_wait!
// Also zeroes d_amax_attn!
// =========================================================================

__global__ void k_post_rmsnorm_rope_kernel(
    __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ k_w,
    const __nv_bfloat16* __restrict__ cos,
    const __nv_bfloat16* __restrict__ sin,
    const float* __restrict__ d_alpha_k,
    float* __restrict__ d_amax_attn_zero,
    int M,
    float eps)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_amax_attn_zero = 0.0f;
    }

    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= M * 8) return;

    int token = warp_global >> 3;
    int head_idx = warp_global & 7;
    uint32_t* ptr32 = reinterpret_cast<uint32_t*>(k + (static_cast<int64_t>(token) * 8 + head_idx) * 128);
    const uint32_t* kw32  = reinterpret_cast<const uint32_t*>(k_w);
    const uint32_t* cos32 = reinterpret_cast<const uint32_t*>(cos + static_cast<int64_t>(token) * 128);
    const uint32_t* sin32 = reinterpret_cast<const uint32_t*>(sin + static_cast<int64_t>(token) * 128);

    // Preload constant k_w, cos, sin as coalesced 32-bit bf16x2 BEFORE waiting on K GEMM!
    uint32_t kw0_u = kw32[lane],  kw1_u = kw32[lane + 32];
    uint32_t c0_u  = cos32[lane], c1_u  = cos32[lane + 32];
    uint32_t s0_u  = sin32[lane], s1_u  = sin32[lane + 32];
    __nv_bfloat162 kw0 = *reinterpret_cast<__nv_bfloat162*>(&kw0_u);
    __nv_bfloat162 kw1 = *reinterpret_cast<__nv_bfloat162*>(&kw1_u);

    pdl_wait();
    float alpha = *d_alpha_k;

    uint32_t k0_u = ptr32[lane];
    uint32_t k1_u = ptr32[lane + 32];
    float2 raw0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&k0_u));
    float2 raw1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&k1_u));

    __nv_bfloat162 b0 = __floats2bfloat162_rn(__fmul_rn(raw0.x, alpha), __fmul_rn(raw0.y, alpha));
    __nv_bfloat162 b1 = __floats2bfloat162_rn(__fmul_rn(raw1.x, alpha), __fmul_rn(raw1.y, alpha));
    float2 f0 = __bfloat1622float2(b0);
    float2 f1 = __bfloat1622float2(b1);

    float sum_sq = __fadd_rn(__fadd_rn(__fmul_rn(f0.x, f0.x), __fmul_rn(f0.y, f0.y)),
                             __fadd_rn(__fmul_rn(f1.x, f1.x), __fmul_rn(f1.y, f1.y)));
    sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 1));
    sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 2));
    sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 4));
    sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 8));
    sum_sq = __fadd_rn(sum_sq, __shfl_down_sync(0xffffffff, sum_sq, 16));
    float rstd = rsqrtf(__fadd_rn(__fmul_rn(sum_sq, 1.0f / 128.0f), eps));
    rstd = __shfl_sync(0xffffffff, rstd, 0);

    __nv_bfloat162 n0 = __hmul2(__floats2bfloat162_rn(__fmul_rn(f0.x, rstd), __fmul_rn(f0.y, rstd)), kw0);
    __nv_bfloat162 n1 = __hmul2(__floats2bfloat162_rn(__fmul_rn(f1.x, rstd), __fmul_rn(f1.y, rstd)), kw1);
    uint32_t n0_u = *reinterpret_cast<uint32_t*>(&n0);
    uint32_t n1_u = *reinterpret_cast<uint32_t*>(&n1);

    uint32_t r0_u = n1_u ^ 0x80008000u;
    uint32_t r1_u = n0_u;

    uint32_t o0_u = bf16x2_add_rn(bf16x2_mul_rn(n0_u, c0_u), bf16x2_mul_rn(r0_u, s0_u));
    uint32_t o1_u = bf16x2_add_rn(bf16x2_mul_rn(n1_u, c1_u), bf16x2_mul_rn(r1_u, s1_u));

    ptr32[lane]      = o0_u;
    ptr32[lane + 32] = o1_u;
    pdl_launch_dependents();
}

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
    cudaStream_t s)
{
    int M = B * S;
    int total_warps = M * 8;
    int warps_per_block = 4;
    int threads = warps_per_block * 32;
    int blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    launch_pdl(
        k_post_rmsnorm_rope_kernel,
        dim3(blocks), dim3(threads), 0, s,
        reinterpret_cast<__nv_bfloat16*>(k),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_w),
        reinterpret_cast<const __nv_bfloat16*>(cos),
        reinterpret_cast<const __nv_bfloat16*>(sin),
        d_alpha_k,
        d_amax_attn_zero,
        M,
        eps);
}

// =========================================================================
// Kernel 4B: Overlapped V-Only Global Scale (8 heads, runs on s2 during Q GEMM)
// =========================================================================

__global__ void v_scale_post_kernel(
    __nv_bfloat16* __restrict__ v,
    const float* __restrict__ d_alpha_v,
    int total_int4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_int4) return;
    pdl_wait();
    float alpha_v = *d_alpha_v;
    int4 v_raw = reinterpret_cast<int4*>(v)[idx];
    __nv_bfloat162* v2 = reinterpret_cast<__nv_bfloat162*>(&v_raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(v2[i]);
        v2[i] = __floats2bfloat162_rn(f.x * alpha_v, f.y * alpha_v);
    }
    reinterpret_cast<int4*>(v)[idx] = v_raw;
    pdl_launch_dependents();
}

void launch_v_scale_post(
    void* v,
    const float* d_alpha_v,
    int B,
    int S,
    cudaStream_t s)
{
    int M = B * S;
    int total_int4 = M * 128; // M * 1024 bf16 / 8 bf16 per int4
    int threads = 256;
    int blocks = (total_int4 + threads - 1) / threads;
    launch_pdl(
        v_scale_post_kernel,
        dim3(blocks), dim3(threads), 0, s,
        reinterpret_cast<__nv_bfloat16*>(v),
        d_alpha_v,
        total_int4);
}

// =========================================================================
// Kernel 5: Grafted 5:1 GQA-Packed cp.async XOR-Swizzled ex2 FlashAttn + Fused Amax
// =========================================================================

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
        : "=r"(b0), "=r"(b1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(b0), "=r"(b1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(addr), "l"(gmem_ptr)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_grp() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void load_kv_tile_swizzled_160(
    __nv_bfloat16* __restrict__ smem_dst,
    const __nv_bfloat16* __restrict__ gmem_base,
    int k_start,
    int tid)
{
    // 64 rows x 16 float4 (128 bf16) = 1024 chunks, 160 threads -> 6 full + 1 partial (tid < 64)
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        int idx = tid + i * 160;
        int r = idx >> 4;
        int c = idx & 15;
        int sc = c ^ (r & 7);
        cp_async_cg_16(
            smem_dst + ((r << 4) + sc) * 8,
            gmem_base + static_cast<int64_t>(k_start + r) * 1024 + (c << 3));
    }
    if (tid < 64) {
        int idx = 960 + tid;
        int r = idx >> 4;
        int c = idx & 15;
        int sc = c ^ (r & 7);
        cp_async_cg_16(
            smem_dst + ((r << 4) + sc) * 8,
            gmem_base + static_cast<int64_t>(k_start + r) * 1024 + (c << 3));
    }
}


// =========================================================================
// On-the-fly Exact Q-Scale + Q-RMSNorm + Exact PTX BF16 RoPE in Registers!
// Runs overlapped with cp.async K[0] prefetch — ZERO Q_rope DRAM traffic!
// =========================================================================

__device__ __forceinline__ void load_q_fused_rmsnorm_rope(
    uint32_t q_reg[8][4],
    const __nv_bfloat16* __restrict__ q_ptr_r0,
    const __nv_bfloat16* __restrict__ q_ptr_r1,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ cos_r0,
    const __nv_bfloat16* __restrict__ cos_r1,
    const __nv_bfloat16* __restrict__ sin_r0,
    const __nv_bfloat16* __restrict__ sin_r1,
    float alpha_q,
    float eps,
    int tid_in_grp)
{
    float sum_sq0 = 0.0f;
    float sum_sq1 = 0.0f;

    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int col0 = kt * 16 + tid_in_grp * 2;
        int col1 = col0 + 8;

        uint32_t u_r0_c0 = __ldcs(reinterpret_cast<const uint32_t*>(q_ptr_r0 + col0));
        uint32_t u_r1_c0 = __ldcs(reinterpret_cast<const uint32_t*>(q_ptr_r1 + col0));
        uint32_t u_r0_c1 = __ldcs(reinterpret_cast<const uint32_t*>(q_ptr_r0 + col1));
        uint32_t u_r1_c1 = __ldcs(reinterpret_cast<const uint32_t*>(q_ptr_r1 + col1));
        __nv_bfloat162 r0_c0 = *reinterpret_cast<const __nv_bfloat162*>(&u_r0_c0);
        __nv_bfloat162 r1_c0 = *reinterpret_cast<const __nv_bfloat162*>(&u_r1_c0);
        __nv_bfloat162 r0_c1 = *reinterpret_cast<const __nv_bfloat162*>(&u_r0_c1);
        __nv_bfloat162 r1_c1 = *reinterpret_cast<const __nv_bfloat162*>(&u_r1_c1);

        float2 p0 = __bfloat1622float2(r0_c0);
        float2 p1 = __bfloat1622float2(r1_c0);
        float2 p2 = __bfloat1622float2(r0_c1);
        float2 p3 = __bfloat1622float2(r1_c1);

        __nv_bfloat162 b0 = __floats2bfloat162_rn(__fmul_rn(p0.x, alpha_q), __fmul_rn(p0.y, alpha_q));
        __nv_bfloat162 b1 = __floats2bfloat162_rn(__fmul_rn(p1.x, alpha_q), __fmul_rn(p1.y, alpha_q));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(__fmul_rn(p2.x, alpha_q), __fmul_rn(p2.y, alpha_q));
        __nv_bfloat162 b3 = __floats2bfloat162_rn(__fmul_rn(p3.x, alpha_q), __fmul_rn(p3.y, alpha_q));

        q_reg[kt][0] = *reinterpret_cast<uint32_t*>(&b0);
        q_reg[kt][1] = *reinterpret_cast<uint32_t*>(&b1);
        q_reg[kt][2] = *reinterpret_cast<uint32_t*>(&b2);
        q_reg[kt][3] = *reinterpret_cast<uint32_t*>(&b3);

        float2 s0 = __bfloat1622float2(b0);
        float2 s1 = __bfloat1622float2(b1);
        float2 s2 = __bfloat1622float2(b2);
        float2 s3 = __bfloat1622float2(b3);

        sum_sq0 = __fadd_rn(sum_sq0, __fadd_rn(__fmul_rn(s0.x, s0.x), __fmul_rn(s0.y, s0.y)));
        sum_sq0 = __fadd_rn(sum_sq0, __fadd_rn(__fmul_rn(s2.x, s2.x), __fmul_rn(s2.y, s2.y)));
        sum_sq1 = __fadd_rn(sum_sq1, __fadd_rn(__fmul_rn(s1.x, s1.x), __fmul_rn(s1.y, s1.y)));
        sum_sq1 = __fadd_rn(sum_sq1, __fadd_rn(__fmul_rn(s3.x, s3.x), __fmul_rn(s3.y, s3.y)));
    }

    sum_sq0 = __fadd_rn(sum_sq0, __shfl_xor_sync(0xffffffff, sum_sq0, 1));
    sum_sq0 = __fadd_rn(sum_sq0, __shfl_xor_sync(0xffffffff, sum_sq0, 2));
    sum_sq1 = __fadd_rn(sum_sq1, __shfl_xor_sync(0xffffffff, sum_sq1, 1));
    sum_sq1 = __fadd_rn(sum_sq1, __shfl_xor_sync(0xffffffff, sum_sq1, 2));

    float rstd0 = rsqrtf(__fadd_rn(__fmul_rn(sum_sq0, 1.0f / 128.0f), eps));
    float rstd1 = rsqrtf(__fadd_rn(__fmul_rn(sum_sq1, 1.0f / 128.0f), eps));

    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int col0_lo = kt * 16 + tid_in_grp * 2;
        int col1_lo = col0_lo + 8;
        int col0_hi = col0_lo + 64;
        int col1_hi = col1_lo + 64;

        __nv_bfloat162 w0_lo = *reinterpret_cast<const __nv_bfloat162*>(q_norm_w + col0_lo);
        __nv_bfloat162 w1_lo = *reinterpret_cast<const __nv_bfloat162*>(q_norm_w + col1_lo);
        __nv_bfloat162 w0_hi = *reinterpret_cast<const __nv_bfloat162*>(q_norm_w + col0_hi);
        __nv_bfloat162 w1_hi = *reinterpret_cast<const __nv_bfloat162*>(q_norm_w + col1_hi);

        {
            float2 f_lo = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&q_reg[kt][0]));
            float2 f_hi = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&q_reg[kt + 4][0]));
            __nv_bfloat162 n_lo = __hmul2(__floats2bfloat162_rn(__fmul_rn(f_lo.x, rstd0), __fmul_rn(f_lo.y, rstd0)), w0_lo);
            __nv_bfloat162 n_hi = __hmul2(__floats2bfloat162_rn(__fmul_rn(f_hi.x, rstd0), __fmul_rn(f_hi.y, rstd0)), w0_hi);
            uint32_t n_lo_u = *reinterpret_cast<uint32_t*>(&n_lo);
            uint32_t n_hi_u = *reinterpret_cast<uint32_t*>(&n_hi);
            uint32_t c_lo_u = *reinterpret_cast<const uint32_t*>(cos_r0 + col0_lo);
            uint32_t c_hi_u = *reinterpret_cast<const uint32_t*>(cos_r0 + col0_hi);
            uint32_t s_lo_u = *reinterpret_cast<const uint32_t*>(sin_r0 + col0_lo);
            uint32_t s_hi_u = *reinterpret_cast<const uint32_t*>(sin_r0 + col0_hi);
            q_reg[kt][0]     = bf16x2_add_rn(bf16x2_mul_rn(n_lo_u, c_lo_u), bf16x2_mul_rn(n_hi_u ^ 0x80008000u, s_lo_u));
            q_reg[kt + 4][0] = bf16x2_add_rn(bf16x2_mul_rn(n_hi_u, c_hi_u), bf16x2_mul_rn(n_lo_u, s_hi_u));
        }
        {
            float2 f_lo = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&q_reg[kt][2]));
            float2 f_hi = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&q_reg[kt + 4][2]));
            __nv_bfloat162 n_lo = __hmul2(__floats2bfloat162_rn(__fmul_rn(f_lo.x, rstd0), __fmul_rn(f_lo.y, rstd0)), w1_lo);
            __nv_bfloat162 n_hi = __hmul2(__floats2bfloat162_rn(__fmul_rn(f_hi.x, rstd0), __fmul_rn(f_hi.y, rstd0)), w1_hi);
            uint32_t n_lo_u = *reinterpret_cast<uint32_t*>(&n_lo);
            uint32_t n_hi_u = *reinterpret_cast<uint32_t*>(&n_hi);
            uint32_t c_lo_u = *reinterpret_cast<const uint32_t*>(cos_r0 + col1_lo);
            uint32_t c_hi_u = *reinterpret_cast<const uint32_t*>(cos_r0 + col1_hi);
            uint32_t s_lo_u = *reinterpret_cast<const uint32_t*>(sin_r0 + col1_lo);
            uint32_t s_hi_u = *reinterpret_cast<const uint32_t*>(sin_r0 + col1_hi);
            q_reg[kt][2]     = bf16x2_add_rn(bf16x2_mul_rn(n_lo_u, c_lo_u), bf16x2_mul_rn(n_hi_u ^ 0x80008000u, s_lo_u));
            q_reg[kt + 4][2] = bf16x2_add_rn(bf16x2_mul_rn(n_hi_u, c_hi_u), bf16x2_mul_rn(n_lo_u, s_hi_u));
        }
        {
            float2 f_lo = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&q_reg[kt][1]));
            float2 f_hi = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&q_reg[kt + 4][1]));
            __nv_bfloat162 n_lo = __hmul2(__floats2bfloat162_rn(__fmul_rn(f_lo.x, rstd1), __fmul_rn(f_lo.y, rstd1)), w0_lo);
            __nv_bfloat162 n_hi = __hmul2(__floats2bfloat162_rn(__fmul_rn(f_hi.x, rstd1), __fmul_rn(f_hi.y, rstd1)), w0_hi);
            uint32_t n_lo_u = *reinterpret_cast<uint32_t*>(&n_lo);
            uint32_t n_hi_u = *reinterpret_cast<uint32_t*>(&n_hi);
            uint32_t c_lo_u = *reinterpret_cast<const uint32_t*>(cos_r1 + col0_lo);
            uint32_t c_hi_u = *reinterpret_cast<const uint32_t*>(cos_r1 + col0_hi);
            uint32_t s_lo_u = *reinterpret_cast<const uint32_t*>(sin_r1 + col0_lo);
            uint32_t s_hi_u = *reinterpret_cast<const uint32_t*>(sin_r1 + col0_hi);
            q_reg[kt][1]     = bf16x2_add_rn(bf16x2_mul_rn(n_lo_u, c_lo_u), bf16x2_mul_rn(n_hi_u ^ 0x80008000u, s_lo_u));
            q_reg[kt + 4][1] = bf16x2_add_rn(bf16x2_mul_rn(n_hi_u, c_hi_u), bf16x2_mul_rn(n_lo_u, s_hi_u));
        }
        {
            float2 f_lo = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&q_reg[kt][3]));
            float2 f_hi = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&q_reg[kt + 4][3]));
            __nv_bfloat162 n_lo = __hmul2(__floats2bfloat162_rn(__fmul_rn(f_lo.x, rstd1), __fmul_rn(f_lo.y, rstd1)), w1_lo);
            __nv_bfloat162 n_hi = __hmul2(__floats2bfloat162_rn(__fmul_rn(f_hi.x, rstd1), __fmul_rn(f_hi.y, rstd1)), w1_hi);
            uint32_t n_lo_u = *reinterpret_cast<uint32_t*>(&n_lo);
            uint32_t n_hi_u = *reinterpret_cast<uint32_t*>(&n_hi);
            uint32_t c_lo_u = *reinterpret_cast<const uint32_t*>(cos_r1 + col1_lo);
            uint32_t c_hi_u = *reinterpret_cast<const uint32_t*>(cos_r1 + col1_hi);
            uint32_t s_lo_u = *reinterpret_cast<const uint32_t*>(sin_r1 + col1_lo);
            uint32_t s_hi_u = *reinterpret_cast<const uint32_t*>(sin_r1 + col1_hi);
            q_reg[kt][3]     = bf16x2_add_rn(bf16x2_mul_rn(n_lo_u, c_lo_u), bf16x2_mul_rn(n_hi_u ^ 0x80008000u, s_lo_u));
            q_reg[kt + 4][3] = bf16x2_add_rn(bf16x2_mul_rn(n_hi_u, c_hi_u), bf16x2_mul_rn(n_lo_u, s_hi_u));
        }
    }
}

// =========================================================================
// Kernel 5A: 5:1 GQA-Packed 1-Pass Exact FlashAttention for S=128 and S=256
// Zero Q@K^T recomputation, K & V loaded ONCE, 100% reference-exact P_bf16!
// =========================================================================

union FlashGqaSmem {
    struct {
        __nv_bfloat16 buf0[64 * 128];
        __nv_bfloat16 buf1[64 * 128];
    } kv;
    __nv_bfloat16 out_bf16[5 * 16 * 136]; // 21,760 B < 32,768 B (stride 136 -> zero bank conflicts!)
    uint8_t out_fp4[5 * 16 * 64];         // 5,120 B < 32,768 B
};

// Coalesced SMEM-staged 128B float4 epilogue + fused global amax (2-kernel path for large M)
__device__ __forceinline__ void flash_gqa5_epilogue_coalesced_bf16_amax(
    const float (&o_acc)[16][4],
    FlashGqaSmem& smem_u,
    float (&smem_amax)[8],
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ d_out_amax,
    int64_t q_batch_off,
    int q_block,
    int warp_id,
    int lane,
    int groupID,
    int tid_in_grp)
{
    __syncthreads();
    __nv_bfloat16* out_w = smem_u.out_bf16 + warp_id * (16 * 136);
    float local_amax = 0.0f;

    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        int col = nt * 8 + tid_in_grp * 2;
        __nv_bfloat162 o0 = __floats2bfloat162_rn(o_acc[nt][0], o_acc[nt][1]);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(o_acc[nt][2], o_acc[nt][3]);
        *reinterpret_cast<__nv_bfloat162*>(out_w + groupID * 136 + col) = o0;
        *reinterpret_cast<__nv_bfloat162*>(out_w + (groupID + 8) * 136 + col) = o1;
        float2 f0 = __bfloat1622float2(o0);
        float2 f1 = __bfloat1622float2(o1);
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_down_sync(0xffffffff, local_amax, offset));
    }
    if (lane == 0) smem_amax[warp_id] = local_amax;

    __syncwarp();
    const int r_sub = lane >> 4;
    const int c_sub = lane & 15;
    __nv_bfloat16* out_head_base = Out + q_batch_off;
    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        int row = rr * 2 + r_sub;
        float4 val = *reinterpret_cast<const float4*>(out_w + row * 136 + c_sub * 8);
        *reinterpret_cast<float4*>(out_head_base + static_cast<int64_t>(q_block + row) * 5120 + c_sub * 8) = val;
    }

    __syncthreads();
    if (warp_id == 0 && lane == 0) {
        float m = fmaxf(fmaxf(smem_amax[0], smem_amax[1]), fmaxf(fmaxf(smem_amax[2], smem_amax[3]), smem_amax[4]));
        atomicMaxFloatNonNeg(d_out_amax, m);
    }
}

// Cooperative ZERO-ROUNDTRIP Fused FlashGQA Epilogue -> NVFP4 + Blocked SF (for resident grids M <= 1024)
__device__ __forceinline__ void flash_gqa5_epilogue_coop_nvfp4(
    const float (&o_acc)[16][4],
    FlashGqaSmem& smem_u,
    float (&smem_amax)[8],
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf_blocked,
    float* __restrict__ d_alpha_o,
    uint32_t* __restrict__ d_sync_o,
    uint32_t gen,
    float o_gs,
    int b,
    int S,
    int h,
    int q_block,
    int q_r0,
    int q_r1,
    int warp_id,
    int lane,
    int groupID,
    int tid_in_grp)
{
    __nv_bfloat162 o0_bf16[16];
    __nv_bfloat162 o1_bf16[16];
    float local_amax = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        __nv_bfloat162 o0 = __floats2bfloat162_rn(o_acc[nt][0], o_acc[nt][1]);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(o_acc[nt][2], o_acc[nt][3]);
        o0_bf16[nt] = o0;
        o1_bf16[nt] = o1;
        float2 f0 = __bfloat1622float2(o0);
        float2 f1 = __bfloat1622float2(o1);
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_down_sync(0xffffffff, local_amax, offset));
    }
    if (lane == 0) smem_amax[warp_id] = local_amax;
    __syncthreads();

    float cta_amax = 0.0f;
    if (threadIdx.x == 0) {
        cta_amax = fmaxf(fmaxf(smem_amax[0], smem_amax[1]), fmaxf(fmaxf(smem_amax[2], smem_amax[3]), smem_amax[4]));
    }
    const uint32_t total_ctas = gridDim.x * gridDim.y * gridDim.z;
    float global_amax = coop_barrier_amax_gpu(d_sync_o, gen, cta_amax, total_ctas);

    float global_encode_scale = fminf((448.0f * 6.0f) / global_amax, FLT_MAX);
    if (global_encode_scale == 0.0f) global_encode_scale = 1.0f;
    float global_decode_scale = 1.0f / global_encode_scale;

    if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && threadIdx.x == 0) {
        *d_alpha_o = __bfloat162float(__float2bfloat16(global_decode_scale * o_gs));
    }

    const int r0 = b * S + q_r0;
    const int r1 = b * S + q_r1;
    const int rb0 = r0 >> 7, r0_in = r0 & 127, r0_grp = r0_in >> 5, r0_lane = r0_in & 31;
    const int rb1 = r1 >> 7, r1_in = r1 & 127, r1_grp = r1_in >> 5, r1_lane = r1_in & 31;
    const int64_t sf_base0 = (static_cast<int64_t>(rb0) * 80 + h * 2) * 512 + (r0_lane << 4) + (r0_grp << 2);
    const int64_t sf_base1 = (static_cast<int64_t>(rb1) * 80 + h * 2) * 512 + (r1_lane << 4) + (r1_grp << 2);

    uint8_t* smem_fp4_w = smem_u.out_fp4 + warp_id * 1024;
    uint8_t* row0_s = smem_fp4_w + groupID * 64;
    uint8_t* row1_s = smem_fp4_w + (groupID + 8) * 64;

    #pragma unroll
    for (int cb_sub = 0; cb_sub < 2; ++cb_sub) {
        uint32_t sf_u32_0 = 0u;
        uint32_t sf_u32_1 = 0u;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int blk = cb_sub * 4 + sub;
            int nt0 = blk * 2;
            int nt1 = blk * 2 + 1;

            float2 f00 = __bfloat1622float2(o0_bf16[nt0]);
            float2 f01 = __bfloat1622float2(o0_bf16[nt1]);
            float bmax0 = fmaxf(fmaxf(fabsf(f00.x), fabsf(f00.y)), fmaxf(fabsf(f01.x), fabsf(f01.y)));
            bmax0 = fmaxf(bmax0, __shfl_xor_sync(0xffffffff, bmax0, 1));
            bmax0 = fmaxf(bmax0, __shfl_xor_sync(0xffffffff, bmax0, 2));

            float ds_f0 = __fmul_rn(__fmul_rn(bmax0, 1.0f / 6.0f), global_encode_scale);
            ds_f0 = fminf(fmaxf(ds_f0, -448.0f), 448.0f);
            __nv_fp8_e4m3 ds_fp8_0(ds_f0);
            sf_u32_0 |= (static_cast<uint32_t>(ds_fp8_0.__x) << (sub * 8));
            float enc0 = fminf(1.0f / (static_cast<float>(ds_fp8_0) * global_decode_scale), FLT_MAX);
            row0_s[blk * 8 + tid_in_grp]     = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(f00.x * enc0, -6.0f), 6.0f),
                fminf(fmaxf(f00.y * enc0, -6.0f), 6.0f));
            row0_s[blk * 8 + 4 + tid_in_grp] = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(f01.x * enc0, -6.0f), 6.0f),
                fminf(fmaxf(f01.y * enc0, -6.0f), 6.0f));

            float2 f10 = __bfloat1622float2(o1_bf16[nt0]);
            float2 f11 = __bfloat1622float2(o1_bf16[nt1]);
            float bmax1 = fmaxf(fmaxf(fabsf(f10.x), fabsf(f10.y)), fmaxf(fabsf(f11.x), fabsf(f11.y)));
            bmax1 = fmaxf(bmax1, __shfl_xor_sync(0xffffffff, bmax1, 1));
            bmax1 = fmaxf(bmax1, __shfl_xor_sync(0xffffffff, bmax1, 2));

            float ds_f1 = __fmul_rn(__fmul_rn(bmax1, 1.0f / 6.0f), global_encode_scale);
            ds_f1 = fminf(fmaxf(ds_f1, -448.0f), 448.0f);
            __nv_fp8_e4m3 ds_fp8_1(ds_f1);
            sf_u32_1 |= (static_cast<uint32_t>(ds_fp8_1.__x) << (sub * 8));
            float enc1 = fminf(1.0f / (static_cast<float>(ds_fp8_1) * global_decode_scale), FLT_MAX);
            row1_s[blk * 8 + tid_in_grp]     = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(f10.x * enc1, -6.0f), 6.0f),
                fminf(fmaxf(f10.y * enc1, -6.0f), 6.0f));
            row1_s[blk * 8 + 4 + tid_in_grp] = cvt_f32x2_to_e2m1x2(
                fminf(fmaxf(f11.x * enc1, -6.0f), 6.0f),
                fminf(fmaxf(f11.y * enc1, -6.0f), 6.0f));
        }
        if (tid_in_grp == 0) {
            *reinterpret_cast<uint32_t*>(out_sf_blocked + sf_base0 + cb_sub * 512) = sf_u32_0;
            *reinterpret_cast<uint32_t*>(out_sf_blocked + sf_base1 + cb_sub * 512) = sf_u32_1;
        }
    }

    __syncwarp();
    const int r_sub = lane >> 2;
    const int c_sub = lane & 3;
    const int64_t row_lo = static_cast<int64_t>(b) * S + q_block + r_sub;
    const int64_t row_hi = row_lo + 8;
    uint4 v_lo = *reinterpret_cast<const uint4*>(smem_fp4_w + r_sub * 64 + c_sub * 16);
    uint4 v_hi = *reinterpret_cast<const uint4*>(smem_fp4_w + (r_sub + 8) * 64 + c_sub * 16);
    *reinterpret_cast<uint4*>(out_fp4 + row_lo * 2560 + h * 64 + c_sub * 16) = v_lo;
    *reinterpret_cast<uint4*>(out_fp4 + row_hi * 2560 + h * 64 + c_sub * 16) = v_hi;
}

template <int S_CONST, int MIN_BLOCKS, bool COOP_OQUANT>
__global__ void __launch_bounds__(160, MIN_BLOCKS) flash_attn_gqa5_1pass_exact_smallS_kernel(
    const __nv_bfloat16* __restrict__ Q,     // (B, S, 40, 128) raw unscaled Q
    const __nv_bfloat16* __restrict__ K,     // (B, S, 8, 128) K_rope
    const __nv_bfloat16* __restrict__ V,     // (B, S, 8, 128) V_scaled
    const __nv_bfloat16* __restrict__ Mask,  // (B, 1, S, S)
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ cos_buf,
    const __nv_bfloat16* __restrict__ sin_buf,
    const float* __restrict__ d_alpha_q,
    __nv_bfloat16* __restrict__ Out,         // (B, S, 40, 128) when !COOP_OQUANT
    float* __restrict__ d_out_amax,          // when !COOP_OQUANT
    uint8_t* __restrict__ out_fp4,           // when COOP_OQUANT
    uint8_t* __restrict__ out_sf_blocked,    // when COOP_OQUANT
    float* __restrict__ d_alpha_o,           // when COOP_OQUANT
    uint32_t* __restrict__ d_sync_o,         // when COOP_OQUANT
    float o_gs,                              // when COOP_OQUANT
    float scale,
    float eps)
{
    constexpr int NUM_TILES = S_CONST / 64;
    constexpr float LOG2E = 1.4426950408889634f;

    const int kv_h = blockIdx.x;
    const int q_block = blockIdx.y * 16;
    const int b = blockIdx.z;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int h = kv_h * 5 + warp_id;
    const int q_r0 = q_block + groupID;
    const int q_r1 = q_block + groupID + 8;

    const int64_t q_batch_off = static_cast<int64_t>(b) * S_CONST * 5120 + h * 128;
    const int64_t kv_batch_off = static_cast<int64_t>(b) * S_CONST * 1024 + kv_h * 128;
    const int64_t mask_batch_off = static_cast<int64_t>(b) * S_CONST * S_CONST;

    const __nv_bfloat16* K_base = K + kv_batch_off;
    const __nv_bfloat16* V_base = V + kv_batch_off;
    const __nv_bfloat16* mask_r0 = Mask + mask_batch_off + static_cast<int64_t>(q_r0) * S_CONST;
    const __nv_bfloat16* mask_r1 = Mask + mask_batch_off + static_cast<int64_t>(q_r1) * S_CONST;

    __shared__ __align__(16) FlashGqaSmem smem_u;
    __shared__ float smem_amax[8];
    __shared__ uint32_t smem_gen;

    __nv_bfloat16* smem_buf0 = smem_u.kv.buf0;
    __nv_bfloat16* smem_buf1 = smem_u.kv.buf1;

    uint32_t gen = 0u;
    if constexpr (COOP_OQUANT) {
        if (tid == 0) smem_gen = ptx_ld_acquire_gpu_u32(&d_sync_o[1]);
    }

    // Wait for Q/K/V producers before reading K/Q
    pdl_wait();
    // Prefetch K[0] while loading Q
    load_kv_tile_swizzled_160(smem_buf0, K_base, 0, tid);
    cp_async_commit();

    uint32_t q_reg[8][4];
    const __nv_bfloat16* q_ptr_r0 = Q + q_batch_off + static_cast<int64_t>(q_r0) * 5120;
    const __nv_bfloat16* q_ptr_r1 = Q + q_batch_off + static_cast<int64_t>(q_r1) * 5120;
    const int64_t cs_r0_off = (static_cast<int64_t>(b) * S_CONST + q_r0) * 128;
    const int64_t cs_r1_off = (static_cast<int64_t>(b) * S_CONST + q_r1) * 128;
    load_q_fused_rmsnorm_rope(
        q_reg, q_ptr_r0, q_ptr_r1, q_norm_w,
        cos_buf + cs_r0_off, cos_buf + cs_r1_off,
        sin_buf + cs_r0_off, sin_buf + cs_r1_off,
        *d_alpha_q, eps, tid_in_grp);

    // Store all S_bf16 logits in registers (packed bf16x2): 32 regs for S=128, 64 regs for S=256
    __nv_bfloat162 s0_bf16[NUM_TILES][8];
    __nv_bfloat162 s1_bf16[NUM_TILES][8];
    float m0 = -FLT_MAX, m1 = -FLT_MAX;

    cp_async_wait_grp<0>();
    __syncthreads();
    if constexpr (COOP_OQUANT) {
        gen = smem_gen;
    }

    #pragma unroll
    for (int t = 0; t < NUM_TILES; ++t) {
        __nv_bfloat16* buf_cur = (t & 1) ? smem_buf1 : smem_buf0;
        __nv_bfloat16* buf_nxt = (t & 1) ? smem_buf0 : smem_buf1;
        if (t + 1 < NUM_TILES) {
            load_kv_tile_swizzled_160(buf_nxt, K_base, (t + 1) * 64, tid);
            cp_async_commit();
        } else {
            // Prefetch V[0] into the OTHER buffer right after last K tile!
            load_kv_tile_swizzled_160(buf_nxt, V_base, 0, tid);
            cp_async_commit();
        }

        int k_start = t * 64;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                int ld_row = nt * 8 + (lane & 7);
                int c_chunk = (kt << 1) + ((lane >> 3) & 1);
                int sc = c_chunk ^ (ld_row & 7);
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &buf_cur[((ld_row << 4) + sc) * 8]);
                mma_m16n8k16_bf16(c0, c1, c2, c3, q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
            }
            int col = k_start + nt * 8 + tid_in_grp * 2;
            __nv_bfloat162 mk0 = *reinterpret_cast<const __nv_bfloat162*>(mask_r0 + col);
            __nv_bfloat162 mk1 = *reinterpret_cast<const __nv_bfloat162*>(mask_r1 + col);
            __nv_bfloat162 sc0 = __floats2bfloat162_rn(
                __bfloat162float(__float2bfloat16(c0)) * scale,
                __bfloat162float(__float2bfloat16(c1)) * scale);
            __nv_bfloat162 sc1 = __floats2bfloat162_rn(
                __bfloat162float(__float2bfloat16(c2)) * scale,
                __bfloat162float(__float2bfloat16(c3)) * scale);
            __nv_bfloat162 r0 = __hadd2(sc0, mk0);
            __nv_bfloat162 r1 = __hadd2(sc1, mk1);
            s0_bf16[t][nt] = r0;
            s1_bf16[t][nt] = r1;
            float2 f0 = __bfloat1622float2(r0);
            float2 f1 = __bfloat1622float2(r1);
            m0 = fmaxf(m0, fmaxf(f0.x, f0.y));
            m1 = fmaxf(m1, fmaxf(f1.x, f1.y));
        }

        cp_async_wait_grp<0>();
        __syncthreads();
    }

    // Reduce global row max across 4 threads
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));

    float neg_m0_l2e = -m0 * LOG2E;
    float neg_m1_l2e = -m1 * LOG2E;
    float l0 = 0.0f, l1 = 0.0f;
    #pragma unroll
    for (int t = 0; t < NUM_TILES; ++t) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float2 f0 = __bfloat1622float2(s0_bf16[t][nt]);
            float2 f1 = __bfloat1622float2(s1_bf16[t][nt]);
            l0 += exp2_approx(__fmaf_rn(f0.x, LOG2E, neg_m0_l2e)) + exp2_approx(__fmaf_rn(f0.y, LOG2E, neg_m0_l2e));
            l1 += exp2_approx(__fmaf_rn(f1.x, LOG2E, neg_m1_l2e)) + exp2_approx(__fmaf_rn(f1.y, LOG2E, neg_m1_l2e));
        }
    }
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    float inv_l0 = __frcp_rn(l0);
    float inv_l1 = __frcp_rn(l1);

    // Accumulate O = P @ V (V[0] is already loaded in buffer ((NUM_TILES) & 1)!)
    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    #pragma unroll
    for (int t = 0; t < NUM_TILES; ++t) {
        int cur_parity = (NUM_TILES + t) & 1;
        __nv_bfloat16* buf_cur = cur_parity ? smem_buf1 : smem_buf0;
        __nv_bfloat16* buf_nxt = cur_parity ? smem_buf0 : smem_buf1;
        if (t + 1 < NUM_TILES) {
            load_kv_tile_swizzled_160(buf_nxt, V_base, (t + 1) * 64, tid);
            cp_async_commit();
        }

        uint32_t p_reg[4][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float2 f0 = __bfloat1622float2(s0_bf16[t][nt]);
            float2 f1 = __bfloat1622float2(s1_bf16[t][nt]);
            __nv_bfloat162 pb0 = __floats2bfloat162_rn(
                exp2_approx(__fmaf_rn(f0.x, LOG2E, neg_m0_l2e)) * inv_l0,
                exp2_approx(__fmaf_rn(f0.y, LOG2E, neg_m0_l2e)) * inv_l0);
            __nv_bfloat162 pb1 = __floats2bfloat162_rn(
                exp2_approx(__fmaf_rn(f1.x, LOG2E, neg_m1_l2e)) * inv_l1,
                exp2_approx(__fmaf_rn(f1.y, LOG2E, neg_m1_l2e)) * inv_l1);
            int pt = nt >> 1;
            int sub = (nt & 1) << 1;
            p_reg[pt][sub + 0] = *reinterpret_cast<uint32_t*>(&pb0);
            p_reg[pt][sub + 1] = *reinterpret_cast<uint32_t*>(&pb1);
        }

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int ld_row = kt * 16 + (lane & 15);
                int sc = nt ^ (ld_row & 7);
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, &buf_cur[((ld_row << 4) + sc) * 8]);
                mma_m16n8k16_bf16(
                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                    p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3],
                    b0, b1);
            }
        }

        if (t + 1 < NUM_TILES) {
            cp_async_wait_grp<0>();
            __syncthreads();
        }
    }

    if constexpr (COOP_OQUANT) {
        flash_gqa5_epilogue_coop_nvfp4(
            o_acc, smem_u, smem_amax, out_fp4, out_sf_blocked, d_alpha_o, d_sync_o,
            gen, o_gs, b, S_CONST, h, q_block, q_r0, q_r1, warp_id, lane, groupID, tid_in_grp);
    } else {
        flash_gqa5_epilogue_coalesced_bf16_amax(
            o_acc, smem_u, smem_amax, Out, d_out_amax, q_batch_off, q_block,
            warp_id, lane, groupID, tid_in_grp);
    }
    pdl_launch_dependents();
}

// =========================================================================
// Kernel 5B2: 5:1 GQA-Packed 2-Pass Reference-Exact FlashAttention (S >= 512)
// L2-swizzled grid(8, S/16, B), fmaf ex2, fused Q-RoPE + coalesced/coop-NVFP4 epilogue
// =========================================================================

template <int MIN_BLOCKS, bool COOP_OQUANT>
__global__ void __launch_bounds__(160, MIN_BLOCKS) flash_attn_gqa5_2pass_exact_kernel(
    const __nv_bfloat16* __restrict__ Q,     // (B, S, 40, 128) raw unscaled Q
    const __nv_bfloat16* __restrict__ K,     // (B, S, 8, 128) K_rope
    const __nv_bfloat16* __restrict__ V,     // (B, S, 8, 128) V_scaled
    const __nv_bfloat16* __restrict__ Mask,  // (B, 1, S, S)
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ cos_buf,
    const __nv_bfloat16* __restrict__ sin_buf,
    const float* __restrict__ d_alpha_q,
    __nv_bfloat16* __restrict__ Out,         // (B, S, 40, 128) when !COOP_OQUANT
    float* __restrict__ d_out_amax,          // when !COOP_OQUANT
    uint8_t* __restrict__ out_fp4,           // when COOP_OQUANT
    uint8_t* __restrict__ out_sf_blocked,    // when COOP_OQUANT
    float* __restrict__ d_alpha_o,           // when COOP_OQUANT
    uint32_t* __restrict__ d_sync_o,         // when COOP_OQUANT
    float o_gs,                              // when COOP_OQUANT
    int S,
    float scale,
    float eps)
{
    constexpr float LOG2E = 1.4426950408889634f;
    const int kv_h = blockIdx.x;
    const int q_block = blockIdx.y * 16;
    const int b = blockIdx.z;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int h = kv_h * 5 + warp_id;
    const int q_r0 = q_block + groupID;
    const int q_r1 = q_block + groupID + 8;

    const int64_t q_batch_off = static_cast<int64_t>(b) * S * 5120 + h * 128;
    const int64_t kv_batch_off = static_cast<int64_t>(b) * S * 1024 + kv_h * 128;
    const int64_t mask_batch_off = static_cast<int64_t>(b) * S * S;

    const __nv_bfloat16* K_base = K + kv_batch_off;
    const __nv_bfloat16* V_base = V + kv_batch_off;
    const __nv_bfloat16* mask_r0 = Mask + mask_batch_off + static_cast<int64_t>(q_r0) * S;
    const __nv_bfloat16* mask_r1 = Mask + mask_batch_off + static_cast<int64_t>(q_r1) * S;

    __shared__ __align__(16) FlashGqaSmem smem_u;
    __shared__ float smem_amax[8];
    __shared__ uint32_t smem_gen;

    __nv_bfloat16* smem_buf0 = smem_u.kv.buf0;
    __nv_bfloat16* smem_buf1 = smem_u.kv.buf1;

    uint32_t gen = 0u;
    if constexpr (COOP_OQUANT) {
        if (tid == 0) smem_gen = ptx_ld_acquire_gpu_u32(&d_sync_o[1]);
    }

    // Wait for Q/K/V producers before reading K/Q
    pdl_wait();
    // Prefetch K[0] while computing on-the-fly Q-RMSNorm + RoPE!
    load_kv_tile_swizzled_160(smem_buf0, K_base, 0, tid);
    cp_async_commit();

    uint32_t q_reg[8][4];
    const __nv_bfloat16* q_ptr_r0 = Q + q_batch_off + static_cast<int64_t>(q_r0) * 5120;
    const __nv_bfloat16* q_ptr_r1 = Q + q_batch_off + static_cast<int64_t>(q_r1) * 5120;
    const int64_t cs_r0_off = (static_cast<int64_t>(b) * S + q_r0) * 128;
    const int64_t cs_r1_off = (static_cast<int64_t>(b) * S + q_r1) * 128;
    load_q_fused_rmsnorm_rope(
        q_reg, q_ptr_r0, q_ptr_r1, q_norm_w,
        cos_buf + cs_r0_off, cos_buf + cs_r1_off,
        sin_buf + cs_r0_off, sin_buf + cs_r1_off,
        *d_alpha_q, eps, tid_in_grp);

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    cp_async_wait_grp<0>();
    __syncthreads();
    if constexpr (COOP_OQUANT) {
        gen = smem_gen;
    }

    // Pass 1: Double-buffered K-only pass to compute exact m0, m1, l0, l1
    int num_tiles = S >> 6;
    for (int t = 0; t < num_tiles; ++t) {
        __nv_bfloat16* buf_cur = (t & 1) ? smem_buf1 : smem_buf0;
        __nv_bfloat16* buf_nxt = (t & 1) ? smem_buf0 : smem_buf1;
        int next_k = (t + 1 < num_tiles) ? ((t + 1) * 64) : 0;
        load_kv_tile_swizzled_160(buf_nxt, K_base, next_k, tid);
        cp_async_commit();

        int k_start = t * 64;
        float s0[16];
        float s1[16];
        float row_m0 = -FLT_MAX;
        float row_m1 = -FLT_MAX;

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                int ld_row = nt * 8 + (lane & 7);
                int c_chunk = (kt << 1) + ((lane >> 3) & 1);
                int sc = c_chunk ^ (ld_row & 7);
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &buf_cur[((ld_row << 4) + sc) * 8]);
                mma_m16n8k16_bf16(c0, c1, c2, c3, q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
            }
            int col = k_start + nt * 8 + tid_in_grp * 2;
            __nv_bfloat162 mk0 = *reinterpret_cast<const __nv_bfloat162*>(mask_r0 + col);
            __nv_bfloat162 mk1 = *reinterpret_cast<const __nv_bfloat162*>(mask_r1 + col);
            __nv_bfloat162 sc0 = __floats2bfloat162_rn(
                __bfloat162float(__float2bfloat16(c0)) * scale,
                __bfloat162float(__float2bfloat16(c1)) * scale);
            __nv_bfloat162 sc1 = __floats2bfloat162_rn(
                __bfloat162float(__float2bfloat16(c2)) * scale,
                __bfloat162float(__float2bfloat16(c3)) * scale);
            float2 f0 = __bfloat1622float2(__hadd2(sc0, mk0));
            float2 f1 = __bfloat1622float2(__hadd2(sc1, mk1));
            s0[nt * 2 + 0] = f0.x;
            s0[nt * 2 + 1] = f0.y;
            s1[nt * 2 + 0] = f1.x;
            s1[nt * 2 + 1] = f1.y;
            row_m0 = fmaxf(row_m0, fmaxf(f0.x, f0.y));
            row_m1 = fmaxf(row_m1, fmaxf(f1.x, f1.y));
        }

        row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xffffffff, row_m0, 1));
        row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xffffffff, row_m0, 2));
        row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xffffffff, row_m1, 1));
        row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xffffffff, row_m1, 2));

        float m0_new = fmaxf(m0, row_m0);
        float m1_new = fmaxf(m1, row_m1);
        if (t > 0) {
            l0 *= exp2_approx((m0 - m0_new) * LOG2E);
            l1 *= exp2_approx((m1 - m1_new) * LOG2E);
        }
        m0 = m0_new;
        m1 = m1_new;

        float neg_m0_l2e = -m0 * LOG2E;
        float neg_m1_l2e = -m1 * LOG2E;
        float l0_tile = 0.0f, l1_tile = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            l0_tile += exp2_approx(__fmaf_rn(s0[i], LOG2E, neg_m0_l2e));
            l1_tile += exp2_approx(__fmaf_rn(s1[i], LOG2E, neg_m1_l2e));
        }
        l0 += l0_tile;
        l1 += l1_tile;

        cp_async_wait_grp<0>();
        __syncthreads();
    }

    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    float inv_l0 = __frcp_rn(l0);
    float inv_l1 = __frcp_rn(l1);
    float neg_m0_l2e = -m0 * LOG2E;
    float neg_m1_l2e = -m1 * LOG2E;

    // Pass 2: K[0] is already loaded in smem_K_buf!
    __nv_bfloat16* smem_K_buf = (num_tiles & 1) ? smem_buf1 : smem_buf0;
    __nv_bfloat16* smem_V_buf = (num_tiles & 1) ? smem_buf0 : smem_buf1;

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    for (int k_start = 0; k_start < S; k_start += 64) {
        load_kv_tile_swizzled_160(smem_V_buf, V_base, k_start, tid);
        cp_async_commit();

        uint32_t p_reg[4][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                int ld_row = nt * 8 + (lane & 7);
                int c_chunk = (kt << 1) + ((lane >> 3) & 1);
                int sc = c_chunk ^ (ld_row & 7);
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &smem_K_buf[((ld_row << 4) + sc) * 8]);
                mma_m16n8k16_bf16(c0, c1, c2, c3, q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
            }
            int col = k_start + nt * 8 + tid_in_grp * 2;
            __nv_bfloat162 mk0 = *reinterpret_cast<const __nv_bfloat162*>(mask_r0 + col);
            __nv_bfloat162 mk1 = *reinterpret_cast<const __nv_bfloat162*>(mask_r1 + col);
            __nv_bfloat162 sc0 = __floats2bfloat162_rn(
                __bfloat162float(__float2bfloat16(c0)) * scale,
                __bfloat162float(__float2bfloat16(c1)) * scale);
            __nv_bfloat162 sc1 = __floats2bfloat162_rn(
                __bfloat162float(__float2bfloat16(c2)) * scale,
                __bfloat162float(__float2bfloat16(c3)) * scale);
            float2 f0 = __bfloat1622float2(__hadd2(sc0, mk0));
            float2 f1 = __bfloat1622float2(__hadd2(sc1, mk1));

            __nv_bfloat162 pb0 = __floats2bfloat162_rn(
                exp2_approx(__fmaf_rn(f0.x, LOG2E, neg_m0_l2e)) * inv_l0,
                exp2_approx(__fmaf_rn(f0.y, LOG2E, neg_m0_l2e)) * inv_l0);
            __nv_bfloat162 pb1 = __floats2bfloat162_rn(
                exp2_approx(__fmaf_rn(f1.x, LOG2E, neg_m1_l2e)) * inv_l1,
                exp2_approx(__fmaf_rn(f1.y, LOG2E, neg_m1_l2e)) * inv_l1);
            int pt = nt >> 1;
            int sub = (nt & 1) << 1;
            p_reg[pt][sub + 0] = *reinterpret_cast<uint32_t*>(&pb0);
            p_reg[pt][sub + 1] = *reinterpret_cast<uint32_t*>(&pb1);
        }

        cp_async_wait_grp<0>();
        __syncthreads();

        if (k_start + 64 < S) {
            load_kv_tile_swizzled_160(smem_K_buf, K_base, k_start + 64, tid);
            cp_async_commit();
        }

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int ld_row = kt * 16 + (lane & 15);
                int sc = nt ^ (ld_row & 7);
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, &smem_V_buf[((ld_row << 4) + sc) * 8]);
                mma_m16n8k16_bf16(
                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                    p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3],
                    b0, b1);
            }
        }

        if (k_start + 64 < S) {
            cp_async_wait_grp<0>();
            __syncthreads();
        }
    }

    if constexpr (COOP_OQUANT) {
        flash_gqa5_epilogue_coop_nvfp4(
            o_acc, smem_u, smem_amax, out_fp4, out_sf_blocked, d_alpha_o, d_sync_o,
            gen, o_gs, b, S, h, q_block, q_r0, q_r1, warp_id, lane, groupID, tid_in_grp);
    } else {
        flash_gqa5_epilogue_coalesced_bf16_amax(
            o_acc, smem_u, smem_amax, Out, d_out_amax, q_batch_off, q_block,
            warp_id, lane, groupID, tid_in_grp);
    }
    pdl_launch_dependents();
}

static int get_sm_count_cached();

void init_flash_attn_smem() {
}

bool can_use_coop_flash_oquant(int B, int S, int M, int M_pad) {
    if (M_pad != M || (S & 15) != 0) return false;
    static int max_ctas_128 = -1;
    static int max_ctas_256 = -1;
    static int max_ctas_2p  = -1;
    if (max_ctas_128 < 0) {
        int sm = get_sm_count_cached();
        int b128 = 0, b256 = 0, b2p = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &b128, flash_attn_gqa5_1pass_exact_smallS_kernel<128, 3, true>, 160, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &b256, flash_attn_gqa5_1pass_exact_smallS_kernel<256, 3, true>, 160, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &b2p, flash_attn_gqa5_2pass_exact_kernel<3, true>, 160, 0);
        max_ctas_128 = b128 * sm;
        max_ctas_256 = b256 * sm;
        max_ctas_2p  = b2p * sm;
    }
    int total_ctas = 8 * (S / 16) * B;
    if (S == 128) return total_ctas <= max_ctas_128;
    if (S == 256) return total_ctas <= max_ctas_256;
    return total_ctas <= max_ctas_2p;
}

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
    float* d_out_amax,
    int B,
    int S,
    float scale,
    float eps,
    cudaStream_t s)
{
    dim3 grid(8, S / 16, B);
    dim3 block(160);
    const auto* q_ptr  = reinterpret_cast<const __nv_bfloat16*>(q_raw);
    const auto* k_ptr  = reinterpret_cast<const __nv_bfloat16*>(k_rope);
    const auto* v_ptr  = reinterpret_cast<const __nv_bfloat16*>(v);
    const auto* m_ptr  = reinterpret_cast<const __nv_bfloat16*>(attn_mask);
    const auto* qw_ptr = reinterpret_cast<const __nv_bfloat16*>(q_norm_w);
    const auto* c_ptr  = reinterpret_cast<const __nv_bfloat16*>(cos);
    const auto* s_ptr  = reinterpret_cast<const __nv_bfloat16*>(sin);
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out);

    if (S == 128) {
        launch_pdl(flash_attn_gqa5_1pass_exact_smallS_kernel<128, 2, false>, grid, block, 0, s,
            q_ptr, k_ptr, v_ptr, m_ptr, qw_ptr, c_ptr, s_ptr, d_alpha_q,
            o_ptr, d_out_amax,
            static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
            static_cast<float*>(nullptr), static_cast<uint32_t*>(nullptr), 0.0f,
            scale, eps);
    } else if (S == 256) {
        launch_pdl(flash_attn_gqa5_1pass_exact_smallS_kernel<256, 2, false>, grid, block, 0, s,
            q_ptr, k_ptr, v_ptr, m_ptr, qw_ptr, c_ptr, s_ptr, d_alpha_q,
            o_ptr, d_out_amax,
            static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
            static_cast<float*>(nullptr), static_cast<uint32_t*>(nullptr), 0.0f,
            scale, eps);
    } else {
        launch_pdl(flash_attn_gqa5_2pass_exact_kernel<2, false>, grid, block, 0, s,
            q_ptr, k_ptr, v_ptr, m_ptr, qw_ptr, c_ptr, s_ptr, d_alpha_q,
            o_ptr, d_out_amax,
            static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
            static_cast<float*>(nullptr), static_cast<uint32_t*>(nullptr), 0.0f,
            S, scale, eps);
    }
}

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
    cudaStream_t s)
{
    dim3 grid(8, S / 16, B);
    dim3 block(160);
    const auto* q_ptr  = reinterpret_cast<const __nv_bfloat16*>(q_raw);
    const auto* k_ptr  = reinterpret_cast<const __nv_bfloat16*>(k_rope);
    const auto* v_ptr  = reinterpret_cast<const __nv_bfloat16*>(v);
    const auto* m_ptr  = reinterpret_cast<const __nv_bfloat16*>(attn_mask);
    const auto* qw_ptr = reinterpret_cast<const __nv_bfloat16*>(q_norm_w);
    const auto* c_ptr  = reinterpret_cast<const __nv_bfloat16*>(cos);
    const auto* s_ptr  = reinterpret_cast<const __nv_bfloat16*>(sin);
    auto* fp4_ptr = reinterpret_cast<uint8_t*>(out_fp4);
    auto* sf_ptr  = reinterpret_cast<uint8_t*>(out_sf_blocked);

    if (S == 128) {
        launch_pdl(flash_attn_gqa5_1pass_exact_smallS_kernel<128, 3, true>, grid, block, 0, s,
            q_ptr, k_ptr, v_ptr, m_ptr, qw_ptr, c_ptr, s_ptr, d_alpha_q,
            static_cast<__nv_bfloat16*>(nullptr), static_cast<float*>(nullptr),
            fp4_ptr, sf_ptr, d_alpha_o, d_sync_o, o_gs,
            scale, eps);
    } else if (S == 256) {
        launch_pdl(flash_attn_gqa5_1pass_exact_smallS_kernel<256, 3, true>, grid, block, 0, s,
            q_ptr, k_ptr, v_ptr, m_ptr, qw_ptr, c_ptr, s_ptr, d_alpha_q,
            static_cast<__nv_bfloat16*>(nullptr), static_cast<float*>(nullptr),
            fp4_ptr, sf_ptr, d_alpha_o, d_sync_o, o_gs,
            scale, eps);
    } else {
        launch_pdl(flash_attn_gqa5_2pass_exact_kernel<3, true>, grid, block, 0, s,
            q_ptr, k_ptr, v_ptr, m_ptr, qw_ptr, c_ptr, s_ptr, d_alpha_q,
            static_cast<__nv_bfloat16*>(nullptr), static_cast<float*>(nullptr),
            fp4_ptr, sf_ptr, d_alpha_o, d_sync_o, o_gs,
            S, scale, eps);
    }
}

// =========================================================================
// CUTLASS 4.4.1 SM120 Native NVFP4 Block-Scaled GEMM (Multi-Tile Adaptive, ElementC=void)
// =========================================================================

#define DEFINE_SM120_NVFP4_GEMM(NS_NAME, TILE_M, TILE_N, TILE_K) \
namespace NS_NAME { \
    using ElementA           = cutlass::nv_float4_t<cutlass::float_e2m1_t>; \
    using LayoutATag         = cutlass::layout::RowMajor; \
    constexpr int AlignmentA = 32; \
    using ElementB           = cutlass::nv_float4_t<cutlass::float_e2m1_t>; \
    using LayoutBTag         = cutlass::layout::ColumnMajor; \
    constexpr int AlignmentB = 32; \
    using ElementD           = cutlass::bfloat16_t; \
    using ElementC           = void; \
    using LayoutCTag         = cutlass::layout::RowMajor; \
    using LayoutDTag         = cutlass::layout::RowMajor; \
    constexpr int AlignmentD = 8; \
    constexpr int AlignmentC = 8; \
    using ElementAccumulator = float; \
    using ArchTag            = cutlass::arch::Sm120; \
    using OperatorClass      = cutlass::arch::OpClassBlockScaledTensorOp; \
    using ThreadBlockShape   = Shape<TILE_M, TILE_N, TILE_K>; \
    using ClusterShape       = Shape<_1, _1, _1>; \
    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder< \
        ArchTag, cutlass::arch::OpClassTensorOp, \
        ThreadBlockShape, ClusterShape, \
        cutlass::epilogue::collective::EpilogueTileAuto, \
        ElementAccumulator, ElementAccumulator, \
        ElementC, LayoutCTag, AlignmentC, \
        ElementD, LayoutDTag, AlignmentD, \
        cutlass::epilogue::collective::EpilogueScheduleAuto \
      >::CollectiveOp; \
    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder< \
        ArchTag, OperatorClass, \
        ElementA, LayoutATag, AlignmentA, \
        ElementB, LayoutBTag, AlignmentB, \
        ElementAccumulator, \
        ThreadBlockShape, ClusterShape, \
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>, \
        cutlass::gemm::KernelTmaWarpSpecializedCooperative \
      >::CollectiveOp; \
    using GemmKernel = cutlass::gemm::kernel::GemmUniversal< \
        Shape<int, int, int, int>, \
        CollectiveMainloop, \
        CollectiveEpilogue, \
        void>; \
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>; \
    static typename Gemm::Arguments make_args( \
        const void* A_fp4, const void* B_fp4, \
        const void* SFA_blocked, const void* SFB_blocked, \
        void* D_bf16, const float* d_alpha_ptr, \
        int M, int N, int K, int sm_count, int swizzle, bool along_m) \
    { \
        using StrideA = typename Gemm::GemmKernel::StrideA; \
        using StrideB = typename Gemm::GemmKernel::StrideB; \
        using StrideC = typename Gemm::GemmKernel::StrideC; \
        using StrideD = typename Gemm::GemmKernel::StrideD; \
        using Sm1xxBlkScaledConfig = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig; \
        auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, {M, K, 1}); \
        auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, {N, K, 1}); \
        auto stride_C = cutlass::make_cute_packed_stride(StrideC{}, {M, N, 1}); \
        auto stride_D = cutlass::make_cute_packed_stride(StrideD{}, {M, N, 1}); \
        auto layout_SFA = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(cute::make_shape(M, N, K, 1)); \
        auto layout_SFB = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(cute::make_shape(M, N, K, 1)); \
        typename Gemm::Arguments args{ \
            cutlass::gemm::GemmUniversalMode::kGemm, \
            {M, N, K, 1}, \
            { \
                reinterpret_cast<const typename ElementA::DataType*>(A_fp4), stride_A, \
                reinterpret_cast<const typename ElementB::DataType*>(B_fp4), stride_B, \
                reinterpret_cast<const typename ElementA::ScaleFactorType*>(SFA_blocked), layout_SFA, \
                reinterpret_cast<const typename ElementB::ScaleFactorType*>(SFB_blocked), layout_SFB \
            }, \
            { \
                {1.0f, 0.0f}, \
                nullptr, stride_C, \
                reinterpret_cast<ElementD*>(D_bf16), stride_D \
            } \
        }; \
        args.hw_info.device_id = 0; \
        args.hw_info.sm_count = sm_count; \
        args.hw_info.max_active_clusters = sm_count; \
        if (d_alpha_ptr != nullptr) { \
            args.epilogue.thread.alpha_ptr = d_alpha_ptr; \
        } \
        args.epilogue.thread.beta = 0.0f; \
        args.scheduler.max_swizzle_size = swizzle; \
        using RO = typename Gemm::GemmKernel::TileScheduler::RasterOrderOptions; \
        args.scheduler.raster_order = along_m ? RO::AlongM : RO::AlongN; \
        return args; \
    } \
    static size_t get_ws(int M, int N, int K, int sm_count) { \
        auto args = make_args(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, M, N, K, sm_count, 4, false); \
        return Gemm::get_workspace_size(args); \
    } \
    static void run( \
        const void* A_fp4, const void* B_fp4, \
        const void* SFA_blocked, const void* SFB_blocked, \
        void* D_bf16, const float* d_alpha_ptr, void* ws_ptr, \
        int M, int N, int K, int sm_count, int swizzle, bool along_m, cudaStream_t s) \
    { \
        auto args = make_args(A_fp4, B_fp4, SFA_blocked, SFB_blocked, D_bf16, d_alpha_ptr, M, N, K, sm_count, swizzle, along_m); \
        Gemm gemm_op; \
        cutlass::Status status = gemm_op.initialize(args, ws_ptr, s); \
        if (status != cutlass::Status::kSuccess) { \
            throw std::runtime_error(std::string("CUTLASS NVFP4 GEMM init failed: ") + cutlassGetStatusString(status)); \
        } \
        status = gemm_op.run(s, nullptr, /*launch_with_pdl=*/true); \
        if (status != cutlass::Status::kSuccess) { \
            throw std::runtime_error(std::string("CUTLASS NVFP4 GEMM run failed: ") + cutlassGetStatusString(status)); \
        } \
    } \
}

DEFINE_SM120_NVFP4_GEMM(CutlassNvfp4_128x128x128, _128, _128, _128)
DEFINE_SM120_NVFP4_GEMM(CutlassNvfp4_256x128x128, _256, _128, _128)

static int get_sm_count_cached() {
    static int sm_count = 0;
    if (sm_count == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    }
    return sm_count;
}

static inline bool use_tile_256x128(int M, int N) {
    if ((M & 255) != 0) return false;
    if (N >= 5120) {
        return (M == 1024 || M == 2048 || M >= 8192);
    } else {
        return (M == 4096 || M >= 16384);
    }
}

size_t get_cutlass_nvfp4_gemm_workspace_size(int M, int N, int K) {
    int sm = get_sm_count_cached();
    return std::max(
        CutlassNvfp4_128x128x128::get_ws(M, N, K, sm),
        CutlassNvfp4_256x128x128::get_ws(M, N, K, sm));
}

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
    cudaStream_t s)
{
    int sm = get_sm_count_cached();
    if (use_tile_256x128(M, N)) {
        int swizzle = (N >= 5120 && M >= 16384) ? 8 : 1;
        bool along_m = (N < 5120) || (M != 8192);
        CutlassNvfp4_256x128x128::run(A_fp4, B_fp4, SFA_blocked, SFB_blocked, D_bf16, d_alpha_ptr, ws_ptr, M, N, K, sm, swizzle, along_m, s);
    } else {
        int swizzle = (N >= 5120) ? 8 : 1;
        bool along_m = (M <= 1024);
        CutlassNvfp4_128x128x128::run(A_fp4, B_fp4, SFA_blocked, SFB_blocked, D_bf16, d_alpha_ptr, ws_ptr, M, N, K, sm, swizzle, along_m, s);
    }
}
