import hashlib
import importlib.util
import os
import subprocess
import sysconfig
import tempfile
import torch

_CUDA_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <memory>
#include <unordered_map>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

// ============================================================================
// Wave 8 EXPLOIT_GRAFT (w08_a073):
// 1. Deterministic 16-Shape Baked Void-C CUTLASS 4.4 / cuBLASLt GEMM Matrix
//    (including C256m_Coop raster=1,swiz=1 and C128_Coop raster=2,swiz=1 winners)
// 2. Zero-Recapture Parameter-Updated Dual-Branch CUDA Graphs (24B async copy)
// 3. Fused Q-RMSNorm+RoPE Prologue + 100% Zero-Touch-V in 3-Tier Pure-CUDA FlashGQA
//    (eliminating 100% of Q-Norm+RoPE and V-Scale GDDR7 round-trips!)
// ============================================================================
using CutElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using CutElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using CutElementD = cutlass::bfloat16_t;
using CutClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;

struct LayerScalars {
    float q_g_scale;
    float k_g_scale;
    float v_g_scale;
    float o_g_scale;
    float eps;
    float pad;
};

struct CutGemmKey {
    int M, N, K, raster_opt, swizzle;
    const void *dA, *dB, *dSFA, *dSFB, *dAlpha;
    void *dD;
    void *ws;
    bool operator==(const CutGemmKey& o) const {
        return M == o.M && N == o.N && K == o.K &&
               raster_opt == o.raster_opt && swizzle == o.swizzle &&
               dA == o.dA && dB == o.dB && dSFA == o.dSFA &&
               dSFB == o.dSFB && dAlpha == o.dAlpha && dD == o.dD && ws == o.ws;
    }
};
struct CutGemmKeyHash {
    size_t operator()(const CutGemmKey& k) const {
        size_t h = (static_cast<size_t>(k.M) * 1315423911ULL) ^ (static_cast<size_t>(k.N) << 16) ^ static_cast<size_t>(k.K);
        h ^= (static_cast<size_t>(k.raster_opt) << 8) ^ static_cast<size_t>(k.swizzle);
        h ^= reinterpret_cast<uintptr_t>(k.dA) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.dB) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.dD) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= reinterpret_cast<uintptr_t>(k.ws) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

using EpiAuto = cutlass::epilogue::collective::EpilogueTileAuto;
using Epi12832 = cute::Shape<cute::_128, cute::_32>;
using Epi12864 = cute::Shape<cute::_128, cute::_64>;
using Epi64128 = cute::Shape<cute::_64, cute::_128>;

#define DEFINE_SM120_NVFP4_VOID_C_GEMM(NAME, TM, TN, TK, EPI_TILE, SCHED) \
namespace cut_ns_##NAME { \
using TileShape = cute::Shape<cute::_##TM, cute::_##TN, cute::_##TK>; \
using Epi = typename cutlass::epilogue::collective::CollectiveBuilder< \
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, TileShape, CutClusterShape, \
    EPI_TILE, float, float, \
    void, cutlass::layout::RowMajor, 8, CutElementD, cutlass::layout::RowMajor, 8, \
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp; \
using Main = typename cutlass::gemm::collective::CollectiveBuilder< \
    cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, \
    CutElementA, cutlass::layout::RowMajor, 32, CutElementB, cutlass::layout::ColumnMajor, 32, \
    float, TileShape, CutClusterShape, \
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>, \
    SCHED>::CollectiveOp; \
using Gemm = cutlass::gemm::device::GemmUniversalAdapter< \
    cutlass::gemm::kernel::GemmUniversal<cute::Shape<int,int,int,int>, Main, Epi, void>>; \
static std::unordered_map<CutGemmKey, std::unique_ptr<Gemm>, CutGemmKeyHash> g_cache; \
static inline bool run( \
    const void* dA, const void* dB, const void* dSFA, const void* dSFB, \
    const float* dAlpha, void* dD, int M, int N, int K, void* ws, \
    int raster_opt, int swizzle, cudaStream_t s \
) { \
    CutGemmKey key{M, N, K, raster_opt, swizzle, dA, dB, dSFA, dSFB, dAlpha, dD, ws}; \
    auto it = g_cache.find(key); \
    if (it != g_cache.end()) { \
        return it->second->run(s) == cutlass::Status::kSuccess; \
    } \
    auto sA = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, {M, K, 1}); \
    auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, {N, K, 1}); \
    auto sD = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideD{}, {M, N, 1}); \
    using Cfg = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig; \
    auto lSFA = Cfg::tile_atom_to_shape_SFA(cute::make_shape(M, N, K, 1)); \
    auto lSFB = Cfg::tile_atom_to_shape_SFB(cute::make_shape(M, N, K, 1)); \
    typename Gemm::Arguments args{ \
        cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1}, \
        {(const typename CutElementA::DataType*)dA, sA, (const typename CutElementB::DataType*)dB, sB, \
         (const typename CutElementA::ScaleFactorType*)dSFA, lSFA, (const typename CutElementB::ScaleFactorType*)dSFB, lSFB}, \
        {{}, nullptr, sD, (CutElementD*)dD, sD} \
    }; \
    args.epilogue.thread.alpha_ptr = dAlpha; \
    args.hw_info.device_id = 0; \
    args.hw_info.sm_count = 188; \
    args.scheduler.max_swizzle_size = swizzle; \
    if (raster_opt == 1) args.scheduler.raster_order = cutlass::gemm::kernel::detail::RasterOrderOptions::AlongM; \
    else if (raster_opt == 2) args.scheduler.raster_order = cutlass::gemm::kernel::detail::RasterOrderOptions::AlongN; \
    else args.scheduler.raster_order = cutlass::gemm::kernel::detail::RasterOrderOptions::Heuristic; \
    if (g_cache.size() >= 4096) g_cache.clear(); \
    auto gemm = std::make_unique<Gemm>(); \
    if (gemm->can_implement(args) != cutlass::Status::kSuccess) return false; \
    if (gemm->initialize(args, ws, s) != cutlass::Status::kSuccess) return false; \
    bool ok = (gemm->run(s) == cutlass::Status::kSuccess); \
    if (ok) g_cache.emplace(key, std::move(gemm)); \
    return ok; \
} \
}

DEFINE_SM120_NVFP4_VOID_C_GEMM(C128_Coop,       128, 128, 128, EpiAuto,  cutlass::gemm::KernelTmaWarpSpecializedCooperative)
DEFINE_SM120_NVFP4_VOID_C_GEMM(C256m_Coop,      256, 128, 128, EpiAuto,  cutlass::gemm::KernelTmaWarpSpecializedCooperative)
DEFINE_SM120_NVFP4_VOID_C_GEMM(C128_E12832_C,   128, 128, 128, Epi12832, cutlass::gemm::KernelTmaWarpSpecializedCooperative)
DEFINE_SM120_NVFP4_VOID_C_GEMM(C256m_E12832_C,  256, 128, 128, Epi12832, cutlass::gemm::KernelTmaWarpSpecializedCooperative)
DEFINE_SM120_NVFP4_VOID_C_GEMM(C256m_E12864_C,  256, 128, 128, Epi12864, cutlass::gemm::KernelTmaWarpSpecializedCooperative)
DEFINE_SM120_NVFP4_VOID_C_GEMM(C256m_E64128_C,  256, 128, 128, Epi64128, cutlass::gemm::KernelTmaWarpSpecializedCooperative)

namespace {

static cublasLtHandle_t g_lt1 = nullptr;
static cublasLtHandle_t g_lt2 = nullptr;
static cublasLtHandle_t g_lt3 = nullptr;
static void* g_ws1 = nullptr;
static void* g_ws2 = nullptr;
static void* g_ws3 = nullptr;
static constexpr size_t g_ws_size = 64 * 1024 * 1024;
static float* g_beta0 = nullptr;
static float* g_alpha1 = nullptr;
static LayerScalars* g_d_params = nullptr;
static LayerScalars* g_h_params = nullptr; // pinned host staging for zero-overhead async copy
static cudaStream_t g_s0 = nullptr;
static cudaStream_t g_s1 = nullptr;
static cudaStream_t g_s2 = nullptr;
static cudaStream_t g_s3 = nullptr;
static cudaStream_t g_s4 = nullptr;
static cudaEvent_t g_ev_zero = nullptr;
static cudaEvent_t g_ev_mask = nullptr;
static cudaEvent_t g_ev_prep = nullptr;
static cudaEvent_t g_ev_q = nullptr;
static cudaEvent_t g_ev_kv = nullptr;
static cudaEvent_t g_ev_v = nullptr;
static cudaEvent_t g_ev_swiz = nullptr;
static LayerScalars g_last_params = {};
static bool g_params_valid = false;
static uint32_t g_h_slot = 0;

struct GemmKey {
    int m, n, k, dev_alpha, slot;
    bool operator==(const GemmKey& o) const {
        return m == o.m && n == o.n && k == o.k && dev_alpha == o.dev_alpha && slot == o.slot;
    }
};
struct GemmKeyHash {
    size_t operator()(const GemmKey& x) const {
        return ((size_t)x.m << 32) ^ ((size_t)x.n << 16) ^ ((size_t)x.k << 2) ^ ((size_t)x.dev_alpha << 1) ^ (size_t)x.slot;
    }
};
struct GemmPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t adesc = nullptr;
    cublasLtMatrixLayout_t bdesc = nullptr;
    cublasLtMatrixLayout_t cdesc = nullptr;
    cublasLtMatmulAlgo_t algo;
    int backend = 0;
    int raster = 0;
    int swizzle = 1;
    bool tuned = false;
    int num_algos = 0;
    cublasLtMatmulHeuristicResult_t heur[16];
};
static std::unordered_map<GemmKey, GemmPlan, GemmKeyHash> g_plans;

struct GraphKey {
    int B, S;
    const void *hs, *lnw, *cos, *sin, *msk, *qw, *qs, *kw, *ks, *vw, *vs, *ow, *os, *qnw, *knw;
    void *out;
    bool operator==(const GraphKey& o) const {
        return B == o.B && S == o.S &&
               hs == o.hs && lnw == o.lnw && cos == o.cos && sin == o.sin &&
               msk == o.msk && qw == o.qw && qs == o.qs && kw == o.kw && ks == o.ks && vw == o.vw &&
               vs == o.vs && ow == o.ow && os == o.os && qnw == o.qnw && knw == o.knw && out == o.out;
    }
};
struct GraphKeyHash {
    size_t operator()(const GraphKey& k) const {
        size_t h = (static_cast<size_t>(k.B) * 1315423911ULL) ^ (static_cast<size_t>(k.S) << 16);
        auto mix = [&](const void* p) {
            h ^= reinterpret_cast<uintptr_t>(p) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(k.hs); mix(k.msk); mix(k.qw); mix(k.kw); mix(k.vw); mix(k.ow); mix(k.out);
        return h;
    }
};
struct GraphSlot {
    GraphKey key;
    cudaGraphExec_t exec = nullptr;
    bool used = false;
};
static constexpr int GRAPH_CAP = 128;
static GraphSlot g_graph_tbl[GRAPH_CAP];
static int g_graph_count = 0;
static bool g_mru_valid = false;
static GraphKey g_mru_key{};
static cudaGraphExec_t g_mru_exec = nullptr;

static inline cudaGraphExec_t graph_tbl_find(const GraphKey& k) {
    size_t idx = GraphKeyHash{}(k) & (GRAPH_CAP - 1);
    for (int i = 0; i < GRAPH_CAP; ++i) {
        const GraphSlot& sl = g_graph_tbl[(idx + i) & (GRAPH_CAP - 1)];
        if (!sl.used) return nullptr;
        if (sl.key == k) return sl.exec;
    }
    return nullptr;
}
static inline void graph_tbl_clear() {
    for (int i = 0; i < GRAPH_CAP; ++i) {
        if (g_graph_tbl[i].used && g_graph_tbl[i].exec) {
            cudaGraphExecDestroy(g_graph_tbl[i].exec);
        }
        g_graph_tbl[i].used = false;
        g_graph_tbl[i].exec = nullptr;
    }
    g_graph_count = 0;
    g_mru_valid = false;
    g_mru_exec = nullptr;
}
static inline void graph_tbl_insert(const GraphKey& k, cudaGraphExec_t exec) {
    if (g_graph_count >= 64) graph_tbl_clear();
    size_t idx = GraphKeyHash{}(k) & (GRAPH_CAP - 1);
    for (int i = 0; i < GRAPH_CAP; ++i) {
        GraphSlot& sl = g_graph_tbl[(idx + i) & (GRAPH_CAP - 1)];
        if (!sl.used || sl.key == k) {
            if (!sl.used) g_graph_count++;
            sl.key = k;
            sl.exec = exec;
            sl.used = true;
            return;
        }
    }
}

struct StaticArena {
    void* base = nullptr;
    size_t capacity = 0;
    int max_M_padded = 0;
    size_t max_sc_bytes = 0;
    void *inv_rms = nullptr, *amax_flag_3 = nullptr, *g_scalars_3 = nullptr;
    void *x_fp4 = nullptr, *x_sf = nullptr;
    void *q_s_blk = nullptr, *k_s_blk = nullptr, *v_s_blk = nullptr, *o_s_blk = nullptr;
    void *kv_w_buf = nullptr, *kv_buf = nullptr;
    void *q_buf = nullptr, *k_buf = nullptr, *v_buf = nullptr, *o_buf = nullptr, *s_cache = nullptr;
};
static StaticArena g_arena;

static inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

static inline void ensure_arena(int M_padded, int S) {
    size_t slots = (S <= 1024) ? 376ULL : ((S == 2048) ? 188ULL : 1ULL);
    size_t need_sc = (S >= 256 && S <= 2048) ? (slots * 8ULL * (S / 8ULL) * 32ULL * 2ULL * 4ULL) : 256ULL;
    if (g_arena.base && M_padded <= g_arena.max_M_padded && need_sc <= g_arena.max_sc_bytes) {
        return;
    }
    if (g_arena.base) {
        cudaDeviceSynchronize();
        graph_tbl_clear();
        cudaFree(g_arena.base);
        g_arena.base = nullptr;
    }
    int cap_M = M_padded > 16384 ? M_padded : 16384;
    size_t cap_sc = need_sc > (100ULL * 1024ULL * 1024ULL) ? need_sc : (100ULL * 1024ULL * 1024ULL);
    size_t off = 0;
    size_t o_inv_rms   = off; off += align256((size_t)cap_M * 4ULL);
    size_t o_amax      = off; off += align256(512ULL);
    size_t o_gscalars  = off; off += align256(256ULL);
    size_t o_x_fp4     = off; off += align256((size_t)cap_M * 2560ULL);
    size_t o_x_sf      = off; off += align256((size_t)cap_M * 320ULL);
    size_t o_q_s_blk   = off; off += align256(5120ULL * 320ULL);
    // Keep k_s_blk and v_s_blk strictly contiguous (2048 * 320) for Fused-KV-N2048!
    size_t o_kv_s_blk  = off; off += align256(2048ULL * 320ULL);
    size_t o_o_s_blk   = off; off += align256(5120ULL * 320ULL);
    size_t o_kv_w_buf  = off; off += align256(2048ULL * 2560ULL);
    size_t o_kv_buf    = off; off += align256((size_t)cap_M * 2048ULL * 2ULL);
    size_t o_q_buf     = off; off += align256((size_t)cap_M * 5120ULL * 2ULL);
    size_t o_k_buf     = off; off += align256((size_t)cap_M * 1024ULL * 2ULL);
    size_t o_v_buf     = off; off += align256((size_t)cap_M * 1024ULL * 2ULL);
    size_t o_o_buf     = off; off += align256((size_t)cap_M * 5120ULL * 2ULL);
    size_t o_s_cache   = off; off += align256(cap_sc);

    cudaMalloc(&g_arena.base, off);
    g_arena.capacity = off;
    g_arena.max_M_padded = cap_M;
    g_arena.max_sc_bytes = cap_sc;
    char* p = static_cast<char*>(g_arena.base);
    g_arena.inv_rms     = p + o_inv_rms;
    g_arena.amax_flag_3 = p + o_amax;
    g_arena.g_scalars_3 = p + o_gscalars;
    g_arena.x_fp4       = p + o_x_fp4;
    g_arena.x_sf        = p + o_x_sf;
    g_arena.q_s_blk     = p + o_q_s_blk;
    g_arena.k_s_blk     = p + o_kv_s_blk;
    g_arena.v_s_blk     = p + o_kv_s_blk + 1024ULL * 320ULL;
    g_arena.o_s_blk     = p + o_o_s_blk;
    g_arena.kv_w_buf    = p + o_kv_w_buf;
    g_arena.kv_buf      = p + o_kv_buf;
    g_arena.q_buf       = p + o_q_buf;
    g_arena.k_buf       = p + o_k_buf;
    g_arena.v_buf       = p + o_v_buf;
    g_arena.o_buf       = p + o_o_buf;
    g_arena.s_cache     = p + o_s_cache;
    cudaMemset(g_arena.amax_flag_3, 0, 512);
}

static cudaStream_t g_s2_lo = nullptr, g_s3_lo = nullptr, g_s4_lo = nullptr;

static inline void ensure_ctx() {
    if (!g_lt1) {
        cublasLtCreate(&g_lt1);
        cublasLtCreate(&g_lt2);
        cublasLtCreate(&g_lt3);
        cudaMalloc(&g_ws1, g_ws_size);
        cudaMalloc(&g_ws2, g_ws_size);
        cudaMalloc(&g_ws3, g_ws_size);
        cudaMalloc(&g_beta0, sizeof(float));
        cudaMemset(g_beta0, 0, sizeof(float));
        float one = 1.0f;
        cudaMalloc(&g_alpha1, sizeof(float));
        cudaMemcpy(g_alpha1, &one, sizeof(float), cudaMemcpyHostToDevice);
        cudaMalloc(&g_d_params, sizeof(LayerScalars));
        cudaMallocHost(&g_h_params, 16 * sizeof(LayerScalars));
        int low_prio = 0, high_prio = 0;
        cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio);
        cudaStreamCreateWithFlags(&g_s0, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&g_s1, cudaStreamNonBlocking);
        cudaStreamCreateWithPriority(&g_s2, cudaStreamNonBlocking, high_prio);
        cudaStreamCreateWithPriority(&g_s3, cudaStreamNonBlocking, high_prio);
        cudaStreamCreateWithPriority(&g_s4, cudaStreamNonBlocking, high_prio);
        cudaStreamCreateWithFlags(&g_s2_lo, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&g_s3_lo, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&g_s4_lo, cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&g_ev_zero, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&g_ev_mask, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&g_ev_prep, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&g_ev_q, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&g_ev_kv, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&g_ev_v, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&g_ev_swiz, cudaEventDisableTiming);
    }
}

struct ShapeConfig {
    int gemm_q;       // 0 = a129-hybrid, 1 = a129-hybrid
    int gemm_kv;      // 0 = a129-hybrid, 1 = a129-hybrid
    int qkv_fork;     // 0 = 2-way Q || (K->KRoPE->V), 1 = 3-way Q || (K->KRoPE) || V, 2 = Fused-KV-N2048 || Q
    int mask_mode;    // 0 = async on s4
    int attn_48k;     // 0 = 8w-32KB, 1 = 8w-48KB+128bO, 2 = 4w-32KB-3CTA, 3 = 8w-32KB-2CTA-2pass (S>=4k)
    int postq_rev;    // 0 or 1
    int prescaled_v;  // 0 = ZTV in FlashGQA PV loop, 1 = prescaled V
    int fused_nvfp4;  // 0 = separate Stage 5A, 1 = fused FlashGQA-to-NVFP4 epilogue (M<=1024 resident)
    int async_oscale; // 1 = async swizzle_oscale_320t_kernel
    int hiprio_kv;    // 0 = normal-prio KV/mask, 1 = high-prio KV/mask
};

static inline ShapeConfig lookup_shape_config(int B, int S, int M) {
    // v1 Super-Graft per-shape dispatch (a133 foundation + a127 S1/S5A + a129/a135 GEMM+FusedKV + a124 0-mul & all-M 4w-3CTA fused NVFP4):
    //   qkv_fork == 3: Single-queue CUDA Graph Fused-KV-N2048 + 1-launch swizzle+pack+mask
    //   qkv_fork == 2: 2-way concurrent Q || Fused-KV-N2048 (hides pack_kv + swizzle_oscale + mask_scan)
    //   qkv_fork == 1: 3-way concurrent Q || K || V
    if (B == 2  && S == 256)  return {1, 1, 3, 0, 0, 0, 1, 1, 1, 0};
    if (B == 4  && S == 256)  return {1, 1, 3, 0, 0, 0, 1, 1, 1, 0};
    if (B == 2  && S == 512)  return {1, 1, 3, 0, 0, 0, 1, 1, 1, 0};
    if (B == 1  && S == 1024) return {1, 1, 3, 0, 0, 0, 1, 1, 1, 0};
    if (B == 8  && S == 256)  return {1, 1, 1, 1, 2, 0, 1, 3, 1, 0};
    if (B == 1  && S == 2048) return {1, 1, 1, 1, 2, 1, 1, 0, 1, 0};
    if (B == 8  && S == 512)  return {1, 1, 2, 0, 2, 1, 1, 3, 1, 1};
    if (B == 2  && S == 2048) return {1, 1, 2, 0, 2, 1, 1, 3, 1, 1};
    if (B == 64 && S == 128)  return {1, 1, 2, 1, 1, 0, 1, 0, 1, 0};
    if (B == 32 && S == 256)  return {1, 1, 2, 1, 2, 1, 1, 3, 1, 1};
    if (B == 16 && S == 512)  return {1, 1, 2, 1, 2, 1, 1, 3, 1, 1};
    if (B == 2  && S == 4096) return {1, 1, 2, 1, 2, 0, 1, 0, 1, 1};
    if (B == 1  && S == 8192) return {1, 1, 2, 1, 2, 1, 1, 0, 1, 1};
    if (B == 64 && S == 256)  return {1, 1, 2, 0, 2, 1, 1, 3, 1, 0};
    if (B == 32 && S == 512)  return {1, 1, 2, 0, 2, 1, 1, 3, 1, 0};
    if (B == 16 && S == 1024) return {1, 1, 2, 1, 2, 1, 1, 3, 1, 1};
    ShapeConfig c;
    c.gemm_q       = 1;
    c.gemm_kv      = 1;
    c.qkv_fork     = (M == 1024) ? 3 : ((M <= 8192) ? 1 : 0);
    c.mask_mode    = 0;
    c.attn_48k     = (M >= 2048 && S >= 256) ? 2 : ((S >= 256) ? 1 : 0);
    c.postq_rev    = (M >= 4096) ? 1 : 0;
    c.prescaled_v  = (c.qkv_fork == 3 || c.attn_48k == 2 || S >= 1024) ? 1 : 0;
    c.fused_nvfp4  = (M <= 1024 && S >= 256 && S <= 1024) ? 1 : 0;
    c.async_oscale = 1;
    c.hiprio_kv    = (M != 1024 && M <= 8192) ? 1 : 0;
    return c;
}

// Empirically tuned hybrid CUTLASS 4.4 Void-C table (mode 1 = w13_a129 Epi64128/12864/12832, mode 0 = w13_a127 Coop/E12832)
// bk: 1=C128_Coop, 2=C256m_Coop, 3=C128_E12832_C, 4=C256m_E12832_C, 5=C256m_E12864_C, 6=C256m_E64128_C
static inline bool lookup_baked_cutlass(int gemm_mode, int M, int N, int K, int& bk, int& r, int& sw) {
    if (K != 5120) return false;
    if (N == 5120) {
        if (gemm_mode == 0) {
            if (M == 512)   { bk = 3; r = 0; sw = 2; return true; }
            if (M == 1024)  { bk = 2; r = 1; sw = 1; return true; }
            if (M == 2048)  { bk = 4; r = 0; sw = 1; return true; }
            if (M == 4096)  { bk = 3; r = 1; sw = 8; return true; }
            if (M == 8192)  { bk = 2; r = 0; sw = 1; return true; }
            if (M == 16384) { bk = 2; r = 1; sw = 8; return true; }
        }
        if (M == 512)   { bk = 3; r = 0; sw = 1; return true; } // C128_E12832_C (22.82 us)
        if (M == 1024)  { bk = 4; r = 0; sw = 1; return true; } // C256m_E12832_C (41.20 us)
        if (M == 2048)  { bk = 6; r = 1; sw = 1; return true; } // C256m_E64128_C (78.38 us)
        if (M == 4096)  { bk = 3; r = 0; sw = 1; return true; } // C128_E12832_C (138.51 us)
        if (M == 8192)  { bk = 4; r = 1; sw = 1; return true; } // C256m_E12832_C (264.80 us)
        if (M == 16384) { bk = 4; r = 1; sw = 8; return true; } // C256m_E12832_C (523.61 us)
    } else if (N == 2048) {
        if (M == 512)   { bk = 3; r = 1; sw = 1; return true; } // C128_E12832_C (21.50 us)
        if (M == 1024)  { bk = 3; r = 1; sw = 1; return true; } // C128_E12832_C (21.96 us)
        if (M == 2048)  { bk = 6; r = 1; sw = 1; return true; } // C256m_E64128_C (39.88 us)
        if (M == 4096)  { bk = 3; r = 0; sw = 1; return true; } // C128_E12832_C (61.69 us)
        if (M == 8192)  { bk = 4; r = 1; sw = 8; return true; } // C256m_E12832_C (116.50 us)
        if (M == 16384) { bk = 3; r = 1; sw = 4; return true; } // C128_E12832_C (216.47 us)
    } else if (N == 1024) {
        if (gemm_mode == 0) {
            if (M == 512)  { bk = 1; r = 0; sw = 1; return true; }
            if (M == 2048) { bk = 3; r = 1; sw = 1; return true; }
            if (M == 4096) { bk = 2; r = 2; sw = 1; return true; }
            if (M == 8192) { bk = 3; r = 0; sw = 1; return true; }
        }
        if (M == 512)   { return false; }                       // cuBLASLt (20.57 us)
        if (M == 1024)  { bk = 3; r = 1; sw = 1; return true; } // C128_E12832_C (22.38 us)
        if (M == 2048)  { bk = 1; r = 2; sw = 4; return true; } // C128_Coop (22.90 us)
        if (M == 4096)  { bk = 6; r = 1; sw = 4; return true; } // C256m_E64128_C (41.59 us)
        if (M == 8192)  { bk = 3; r = 2; sw = 1; return true; } // C128_E12832_C (64.72 us)
        if (M == 16384) { bk = 6; r = 2; sw = 1; return true; } // C256m_E64128_C (117.02 us)
    }
    return false;
}

static GemmPlan& get_plan(int M, int N, int K, int dev_alpha, int slot, cublasLtHandle_t lt, void* ws) {
    GemmKey key{M, N, K, dev_alpha, slot};
    auto it = g_plans.find(key);
    if (it != g_plans.end()) return it->second;

    GemmPlan plan;
    cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
    const void* dummy_sf = ws;
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_sf, sizeof(dummy_sf));
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_sf, sizeof(dummy_sf));

    if (dev_alpha) {
        cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_DEVICE;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode));
    }

    cublasLtMatrixLayoutCreate(&plan.adesc, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutCreate(&plan.bdesc, CUDA_R_4F_E2M1, K, M, K);
    cublasLtMatrixLayoutCreate(&plan.cdesc, CUDA_R_16BF, N, M, N);

    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_ws_size, sizeof(g_ws_size));

    cublasLtMatmulAlgoGetHeuristic(
        lt, plan.desc, plan.adesc, plan.bdesc, plan.cdesc, plan.cdesc,
        pref, 16, plan.heur, &plan.num_algos);
    cublasLtMatmulPreferenceDestroy(pref);

    if (plan.num_algos > 0) plan.algo = plan.heur[0].algo;
    auto [ins, _] = g_plans.emplace(key, plan);
    return ins->second;
}

static inline bool dispatch_cutlass(
    int backend, int raster, int swizzle,
    const void* x_fp4, const void* w_fp4,
    const void* x_sf, const void* w_sf,
    const float* cut_alpha, void* out_bf16,
    int M, int N, int K, void* ws, cudaStream_t s
) {
    if (backend == 1) return cut_ns_C128_Coop::run(x_fp4, w_fp4, x_sf, w_sf, cut_alpha, out_bf16, M, N, K, ws, raster, swizzle, s);
    if (backend == 2) return cut_ns_C256m_Coop::run(x_fp4, w_fp4, x_sf, w_sf, cut_alpha, out_bf16, M, N, K, ws, raster, swizzle, s);
    if (backend == 3) return cut_ns_C128_E12832_C::run(x_fp4, w_fp4, x_sf, w_sf, cut_alpha, out_bf16, M, N, K, ws, raster, swizzle, s);
    if (backend == 4) return cut_ns_C256m_E12832_C::run(x_fp4, w_fp4, x_sf, w_sf, cut_alpha, out_bf16, M, N, K, ws, raster, swizzle, s);
    if (backend == 5) return cut_ns_C256m_E12864_C::run(x_fp4, w_fp4, x_sf, w_sf, cut_alpha, out_bf16, M, N, K, ws, raster, swizzle, s);
    if (backend == 6) return cut_ns_C256m_E64128_C::run(x_fp4, w_fp4, x_sf, w_sf, cut_alpha, out_bf16, M, N, K, ws, raster, swizzle, s);
    return false;
}

static inline void run_hybrid_gemm(
    const void* x_fp4, const void* w_fp4,
    const void* x_sf, const void* w_sf,
    void* out_bf16,
    const float* alpha_dev,
    int M, int N, int K,
    int gemm_mode,
    int slot, cublasLtHandle_t lt, void* ws, cudaStream_t s
) {
    int dev_alpha = (alpha_dev != nullptr) ? 1 : 0;
    const float* cut_alpha = dev_alpha ? alpha_dev : g_alpha1;

    // Fast path: zero-overhead baked lookup table for known benchmark shapes
    int bk, r, sw;
    if (lookup_baked_cutlass(gemm_mode, M, N, K, bk, r, sw)) {
        if (dispatch_cutlass(bk, r, sw, x_fp4, w_fp4, x_sf, w_sf, cut_alpha, out_bf16, M, N, K, ws, s)) {
            return;
        }
    }

    // General fallback: hybrid autotuner (cuBLASLt top-16 + CUTLASS 4.4)
    GemmPlan& p = get_plan(M, N, K, dev_alpha, slot, lt, ws);
    if (!p.tuned) {
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sf, sizeof(w_sf));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sf, sizeof(x_sf));
        float h_alpha = 1.0f, h_beta = 0.0f;
        const void* a_ptr = dev_alpha ? (const void*)alpha_dev : (const void*)&h_alpha;
        const void* b_ptr = dev_alpha ? (const void*)g_beta0 : (const void*)&h_beta;

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        float best_ms = 1e30f;
        int best_backend = 0, best_raster = 0, best_swizzle = 1, best_i = 0;

        int lim = p.num_algos < 16 ? p.num_algos : 16;
        for (int i = 0; i < lim; ++i) {
            cublasStatus_t st = cublasLtMatmul(
                lt, p.desc, a_ptr, w_fp4, p.adesc, x_fp4, p.bdesc,
                b_ptr, out_bf16, p.cdesc, out_bf16, p.cdesc,
                &p.heur[i].algo, ws, g_ws_size, s);
            if (st != CUBLAS_STATUS_SUCCESS) continue;
            cudaEventRecord(e0, s);
            for (int rep = 0; rep < 5; ++rep) {
                cublasLtMatmul(
                    lt, p.desc, a_ptr, w_fp4, p.adesc, x_fp4, p.bdesc,
                    b_ptr, out_bf16, p.cdesc, out_bf16, p.cdesc,
                    &p.heur[i].algo, ws, g_ws_size, s);
            }
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 1e30f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms < best_ms) { best_ms = ms; best_backend = 0; best_i = i; }
        }

        struct CutCand { int bk, r, sw; };
        const CutCand cands[] = {
            {1, 0, 1}, {1, 1, 1}, {1, 1, 8}, {1, 2, 1}, {1, 2, 8},
            {2, 0, 1}, {2, 1, 1}, {2, 1, 8}, {2, 2, 1}, {2, 2, 8},
        };
        for (const auto& c : cands) {
            if (!dispatch_cutlass(c.bk, c.r, c.sw, x_fp4, w_fp4, x_sf, w_sf, cut_alpha, out_bf16, M, N, K, ws, s)) continue;
            cudaEventRecord(e0, s);
            for (int rep = 0; rep < 5; ++rep) {
                dispatch_cutlass(c.bk, c.r, c.sw, x_fp4, w_fp4, x_sf, w_sf, cut_alpha, out_bf16, M, N, K, ws, s);
            }
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 1e30f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms < best_ms) { best_ms = ms; best_backend = c.bk; best_raster = c.r; best_swizzle = c.sw; }
        }

        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        p.backend = best_backend;
        p.raster = best_raster;
        p.swizzle = best_swizzle;
        if (p.num_algos > 0) p.algo = p.heur[best_i].algo;
        p.tuned = true;
    }

    if (p.backend > 0) {
        dispatch_cutlass(p.backend, p.raster, p.swizzle, x_fp4, w_fp4, x_sf, w_sf, cut_alpha, out_bf16, M, N, K, ws, s);
    } else {
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sf, sizeof(w_sf));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sf, sizeof(x_sf));
        float h_alpha = 1.0f, h_beta = 0.0f;
        const void* a_ptr = dev_alpha ? (const void*)alpha_dev : (const void*)&h_alpha;
        const void* b_ptr = dev_alpha ? (const void*)g_beta0 : (const void*)&h_beta;
        cublasLtMatmul(
            lt, p.desc, a_ptr, w_fp4, p.adesc, x_fp4, p.bdesc,
            b_ptr, out_bf16, p.cdesc, out_bf16, p.cdesc,
            &p.algo, ws, g_ws_size, s);
    }
}

// ============================================================================
// sm_120a PTX Primitives
// ============================================================================
__device__ __forceinline__ void atomicMaxFloatPos(uint32_t* addr, float val) {
    atomicMax(addr, __float_as_uint(val));
}
__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float lg2_approx(float x) {
    float y;
    asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_rtne(float lo, float hi) {
    uint16_t packed;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(hi), "f"(lo));
    return packed;
}
__device__ __forceinline__ float e4m3fn_to_f32(uint8_t v) {
    __nv_fp8_e4m3 f8;
    f8.__x = v;
    return static_cast<float>(f8);
}
__device__ __forceinline__ uint32_t f32x2_to_e2m1x2_u32(float lo, float hi) {
    if (lo == 0.0f) lo = 0.0f;
    if (hi == 0.0f) hi = 0.0f;
    uint32_t packed;
    asm volatile(
        "{\n"
        ".reg .b8 b0;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %1, %2;\n"
        "cvt.u32.u8 %0, b0;\n"
        "}\n"
        : "=r"(packed) : "f"(hi), "f"(lo));
    return packed & 0xFFu;
}
__device__ __forceinline__ uint32_t bf16x2_add_rn(__nv_bfloat162 a, __nv_bfloat162 b) {
    uint32_t out;
    asm volatile("add.rn.bf16x2 %0, %1, %2;"
        : "=r"(out)
        : "r"(*reinterpret_cast<const uint32_t*>(&a)),
          "r"(*reinterpret_cast<const uint32_t*>(&b)));
    return out;
}
__device__ __forceinline__ uint4 ld_global_nc_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}
__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}
__device__ __forceinline__ void st_global_cs_u4(uint4* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.b32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ uint32_t cvta_smem(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = cvta_smem(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template<int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16x2_f32(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}

// ============================================================================
// Fast Blackwell sm_120a PTX 8xFP4 Packing (eliminates 32 fminf/fmaxf + shifts)
// ============================================================================
__device__ __forceinline__ uint32_t pack8_f32_to_e2m1x8(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7,
    float enc
) {
    float s0 = __fmul_rn(f0, enc); if (s0 == 0.0f) s0 = 0.0f;
    float s1 = __fmul_rn(f1, enc); if (s1 == 0.0f) s1 = 0.0f;
    float s2 = __fmul_rn(f2, enc); if (s2 == 0.0f) s2 = 0.0f;
    float s3 = __fmul_rn(f3, enc); if (s3 == 0.0f) s3 = 0.0f;
    float s4 = __fmul_rn(f4, enc); if (s4 == 0.0f) s4 = 0.0f;
    float s5 = __fmul_rn(f5, enc); if (s5 == 0.0f) s5 = 0.0f;
    float s6 = __fmul_rn(f6, enc); if (s6 == 0.0f) s6 = 0.0f;
    float s7 = __fmul_rn(f7, enc); if (s7 == 0.0f) s7 = 0.0f;
    uint32_t out;
    asm volatile(
        "{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(s0), "f"(s1), "f"(s2), "f"(s3), "f"(s4), "f"(s5), "f"(s6), "f"(s7));
    return out;
}

__device__ __forceinline__ uint2 quantize_16_f32_to_fp4(
    const float vf[16], float sf_f32, float global_decode_scale
) {
    float enc = fminf(__fdiv_rn(1.0f, __fmul_rn(sf_f32, global_decode_scale)), FLT_MAX);
    uint32_t w0 = pack8_f32_to_e2m1x8(vf[0], vf[1], vf[2], vf[3], vf[4], vf[5], vf[6], vf[7], enc);
    uint32_t w1 = pack8_f32_to_e2m1x8(vf[8], vf[9], vf[10], vf[11], vf[12], vf[13], vf[14], vf[15], enc);
    return make_uint2(w0, w1);
}

// ============================================================================
// Concurrent 0-Spill 320-Thread Weight Scale Swizzle Kernels
// ============================================================================
__global__ __launch_bounds__(320, 4) void swizzle_qkv_320t_kernel(
    const uint32_t* __restrict__ qs,
    const uint32_t* __restrict__ ks,
    const uint32_t* __restrict__ vs,
    uint4* __restrict__ q_s_out,
    uint4* __restrict__ k_s_out,
    uint4* __restrict__ v_s_out
) {
    int tid = threadIdx.x;
    int sub = tid / 80;
    int cb = tid - sub * 80;
    int tile = blockIdx.x * 4 + sub; // 0..1791 exact (448 CTAs)
    int rb_global = tile >> 5;
    int r_lo = tile & 31;
    const uint32_t* src;
    uint4* dst;
    int rb_local;
    if (rb_global < 40) { src = qs; dst = q_s_out; rb_local = rb_global; }
    else if (rb_global < 48) { src = ks; dst = k_s_out; rb_local = rb_global - 40; }
    else { src = vs; dst = v_s_out; rb_local = rb_global - 48; }
    int m0 = rb_local * 128 + r_lo;
    uint32_t v0 = __ldg(src + static_cast<int64_t>(m0) * 80 + cb);
    uint32_t v1 = __ldg(src + static_cast<int64_t>(m0 + 32) * 80 + cb);
    uint32_t v2 = __ldg(src + static_cast<int64_t>(m0 + 64) * 80 + cb);
    uint32_t v3 = __ldg(src + static_cast<int64_t>(m0 + 96) * 80 + cb);
    st_global_cs_u4(dst + (static_cast<int64_t>(rb_local) * 80 + cb) * 32 + r_lo, make_uint4(v0, v1, v2, v3));
}

__global__ __launch_bounds__(320, 4) void swizzle_oscale_320t_kernel(
    const uint32_t* __restrict__ os,
    uint4* __restrict__ o_s_out
) {
    int tid = threadIdx.x;
    int sub = tid / 80;
    int cb = tid - sub * 80;
    int tile = blockIdx.x * 4 + sub; // 0..1279 exact (320 CTAs)
    int rb_local = tile >> 5;
    int r_lo = tile & 31;
    int m0 = rb_local * 128 + r_lo;
    uint32_t v0 = __ldg(os + static_cast<int64_t>(m0) * 80 + cb);
    uint32_t v1 = __ldg(os + static_cast<int64_t>(m0 + 32) * 80 + cb);
    uint32_t v2 = __ldg(os + static_cast<int64_t>(m0 + 64) * 80 + cb);
    uint32_t v3 = __ldg(os + static_cast<int64_t>(m0 + 96) * 80 + cb);
    st_global_cs_u4(o_s_out + (static_cast<int64_t>(rb_local) * 80 + cb) * 32 + r_lo, make_uint4(v0, v1, v2, v3));
}

__global__ __launch_bounds__(256, 2) void pack_kv_weights_kernel(
    const uint4* __restrict__ kw_u4,
    const uint4* __restrict__ vw_u4,
    uint4* __restrict__ kv_w_u4
) {
    int pbid = blockIdx.x; // 0..159
    int tid = threadIdx.x;
    const uint4* src_w = (pbid < 80) ? kw_u4 : vw_u4;
    int64_t src_base = static_cast<int64_t>((pbid < 80) ? pbid : (pbid - 80)) * 2048 + tid;
    int64_t dst_base = static_cast<int64_t>(pbid) * 2048 + tid;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        st_global_cs_u4(kv_w_u4 + dst_base + k * 256, ld_global_nc_u4(src_w + src_base + k * 256));
    }
}

// 1-launch fused Q/K/V/O scale swizzle + KV weight pack + mask scan for single-queue M<=1024 CUDA Graph!
__global__ __launch_bounds__(320, 4) void swizzle_all_pack_mask_kernel(
    const uint32_t* __restrict__ qs,
    const uint32_t* __restrict__ ks,
    const uint32_t* __restrict__ vs,
    const uint32_t* __restrict__ os,
    uint4* __restrict__ q_s_out,
    uint4* __restrict__ k_s_out,
    uint4* __restrict__ v_s_out,
    uint4* __restrict__ o_s_out,
    const uint4* __restrict__ kw_u4,
    const uint4* __restrict__ vw_u4,
    uint4* __restrict__ kv_w_u4,
    const uint4* __restrict__ mask_u4,
    int64_t mask_n_u4,
    uint32_t* __restrict__ mask_nz_flag,
    int G_mask
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    if (bid < 768) {
        int sub = tid / 80;
        int cb = tid - sub * 80;
        int tile = bid * 4 + sub; // 0..3071 (Q:0..1279, K:1280..1535, V:1536..1791, O:1792..3071)
        int rb_global = tile >> 5;
        int r_lo = tile & 31;
        const uint32_t* src;
        uint4* dst;
        int rb_local;
        if (rb_global < 40) { src = qs; dst = q_s_out; rb_local = rb_global; }
        else if (rb_global < 48) { src = ks; dst = k_s_out; rb_local = rb_global - 40; }
        else if (rb_global < 56) { src = vs; dst = v_s_out; rb_local = rb_global - 48; }
        else { src = os; dst = o_s_out; rb_local = rb_global - 56; }
        int m0 = rb_local * 128 + r_lo;
        uint32_t v0 = __ldg(src + static_cast<int64_t>(m0) * 80 + cb);
        uint32_t v1 = __ldg(src + static_cast<int64_t>(m0 + 32) * 80 + cb);
        uint32_t v2 = __ldg(src + static_cast<int64_t>(m0 + 64) * 80 + cb);
        uint32_t v3 = __ldg(src + static_cast<int64_t>(m0 + 96) * 80 + cb);
        st_global_cs_u4(dst + (static_cast<int64_t>(rb_local) * 80 + cb) * 32 + r_lo, make_uint4(v0, v1, v2, v3));
    } else if (bid < 928) {
        if (tid < 256) {
            int pbid = bid - 768;
            const uint4* src_w = (pbid < 80) ? kw_u4 : vw_u4;
            int64_t src_base = static_cast<int64_t>((pbid < 80) ? pbid : (pbid - 80)) * 2048 + tid;
            int64_t dst_base = static_cast<int64_t>(pbid) * 2048 + tid;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                st_global_cs_u4(kv_w_u4 + dst_base + k * 256, ld_global_nc_u4(src_w + src_base + k * 256));
            }
        }
    } else {
        if (tid < 256) {
            int mbid = bid - 928;
            int64_t i = static_cast<int64_t>(mbid) * 256 + tid;
            int64_t stride = static_cast<int64_t>(G_mask) * 256;
            uint32_t acc = 0u;
            for (; i < mask_n_u4; i += stride) {
                uint4 v = ld_global_cs_u4(mask_u4 + i);
                acc |= (v.x & 0x7FFF7FFFu) | (v.y & 0x7FFF7FFFu) | (v.z & 0x7FFF7FFFu) | (v.w & 0x7FFF7FFFu);
            }
            if (__any_sync(0xffffffffu, acc != 0u)) {
                if ((tid & 31) == 0) *mask_nz_flag = 1u;
            }
        }
    }
}

// ============================================================================
// Stage 1 (M <= 1024): Single-Pass 0-ULP 0-Spill SMEM Fused RMSNorm + NVFP4 + Direct 128x4 Swizzle
// ROWS_PER_CTA=2 (64t, 20KB SMEM -> 256 CTAs @ M=512, all 188 SMs busy!)
// ROWS_PER_CTA=4 (128t, 40KB SMEM -> 256 CTAs @ M=1024, all 188 SMs busy!)
// ============================================================================
template<int ROWS_PER_CTA>
__global__ __launch_bounds__(ROWS_PER_CTA * 32, ROWS_PER_CTA == 2 ? 4 : 2)
void stage1_single_pass_0ulp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    uint32_t* __restrict__ amax_flag_5,
    uint4* __restrict__ out_fp4_u4,
    uint8_t* __restrict__ out_scale_swizzled,
    float* __restrict__ out_gds,
    float* __restrict__ out_v_alpha,
    const LayerScalars* __restrict__ d_params,
    int M, int M_padded
) {
    __shared__ uint4 s_x[ROWS_PER_CTA][640];
    __shared__ float s_max[ROWS_PER_CTA];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_CTA + warp;
    float eps = d_params->eps;

    uint4* sx4 = s_x[warp];
    float warp_amax = 0.0f;

    if (row < M) {
        const uint4* r4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * 5120);
        #pragma unroll 4
        for (int k = 0; k < 20; ++k) {
            sx4[lane + k * 32] = ld_global_nc_u4(r4 + lane + k * 32);
        }
        __syncwarp();
        const uint2* sx2 = reinterpret_cast<const uint2*>(sx4);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 40; ++k) {
            uint2 raw = sx2[lane + k * 32];
            const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
            float f0 = __bfloat162float(b[0]), f1 = __bfloat162float(b[1]);
            float f2 = __bfloat162float(b[2]), f3 = __bfloat162float(b[3]);
            v0 = __fadd_rn(v0, __fmul_rn(f0, f0));
            v1 = __fadd_rn(v1, __fmul_rn(f1, f1));
            v2 = __fadd_rn(v2, __fmul_rn(f2, f2));
            v3 = __fadd_rn(v3, __fmul_rn(f3, f3));
        }
        float acc = __fadd_rn(__fadd_rn(__fadd_rn(v0, v1), v2), v3);
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, off));
        float inv_rms = 0.0f;
        if (lane == 0) inv_rms = rsqrtf(__fadd_rn(__fmul_rn(acc, 1.0f / 5120.0f), eps));
        inv_rms = __shfl_sync(0xffffffffu, inv_rms, 0);

        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        #pragma unroll 4
        for (int k = 0; k < 20; ++k) {
            int idx = lane + k * 32;
            uint4 raw = sx4[idx];
            uint4 wraw = ld_global_nc_u4(w4 + idx);
            __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&raw);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 p = __bfloat1622float2(b2[i]);
                __nv_bfloat162 n = __hmul2(w2[i], __floats2bfloat162_rn(__fmul_rn(p.x, inv_rms), __fmul_rn(p.y, inv_rms)));
                b2[i] = n;
                float2 o = __bfloat1622float2(n);
                warp_amax = fmaxf(warp_amax, fmaxf(fabsf(o.x), fabsf(o.y)));
            }
            sx4[idx] = raw;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) warp_amax = fmaxf(warp_amax, __shfl_down_sync(0xffffffffu, warp_amax, off));
    }

    if (lane == 0) s_max[warp] = warp_amax;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < ROWS_PER_CTA) ? s_max[lane] : 0.0f;
        if constexpr (ROWS_PER_CTA >= 4) val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, 2));
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, 1));
        if (lane == 0) {
            atomicMaxFloatPos(amax_flag_5 + 0, val);
            __threadfence();
            uint32_t arrived = atomicAdd(amax_flag_5 + 4, 1u) + 1u;
            uint32_t target = static_cast<uint32_t>(gridDim.x);
            if (arrived < target) {
                uint32_t cur;
                do {
                    asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(cur) : "l"(amax_flag_5 + 4));
                } while (cur < target);
            }
        }
    }
    __syncthreads();

    float global_amax = __uint_as_float(*reinterpret_cast<volatile uint32_t*>(amax_flag_5 + 0));
    float global_encode_scale = fminf(__fdiv_rn(2688.0f, global_amax), FLT_MAX);
    if (global_encode_scale == 0.0f) global_encode_scale = 1.0f;
    float global_decode_scale = __fdiv_rn(1.0f, global_encode_scale);

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *out_gds = global_decode_scale;
        *out_v_alpha = __bfloat162float(__float2bfloat16_rn(__fmul_rn(global_decode_scale, d_params->v_g_scale)));
        amax_flag_5[1] = 0u;
        amax_flag_5[3] = 0u;
    }

    if (row < M_padded) {
        uint4* out_row = out_fp4_u4 + static_cast<int64_t>(row) * 160;
        #pragma unroll
        for (int iter = 0; iter < 5; ++iter) {
            int blk_pair = iter * 32 + lane;
            uint16_t sf2_u16 = 0;
            if (row < M) {
                uint4 x0 = sx4[blk_pair * 4 + 0];
                uint4 x1 = sx4[blk_pair * 4 + 1];
                uint4 x2 = sx4[blk_pair * 4 + 2];
                uint4 x3 = sx4[blk_pair * 4 + 3];
                auto load8 = [&](uint4 xv, float* dst, float& bmax) {
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 of = __bfloat1622float2(xb[i]);
                        dst[2 * i] = of.x; dst[2 * i + 1] = of.y;
                        bmax = fmaxf(bmax, fmaxf(fabsf(of.x), fabsf(of.y)));
                    }
                };
                float vf0[16], vf1[16];
                float bmax0 = 0.0f, bmax1 = 0.0f;
                load8(x0, vf0, bmax0); load8(x1, vf0 + 8, bmax0);
                load8(x2, vf1, bmax1); load8(x3, vf1 + 8, bmax1);
                float ds0 = __fmul_rn(__fmul_rn(bmax0, 1.0f / 6.0f), global_encode_scale);
                float ds1 = __fmul_rn(__fmul_rn(bmax1, 1.0f / 6.0f), global_encode_scale);
                sf2_u16 = f32x2_to_e4m3x2_rtne(ds0, ds1);
                uint2 p0 = quantize_16_f32_to_fp4(vf0, e4m3fn_to_f32(static_cast<uint8_t>(sf2_u16 & 0xFFu)), global_decode_scale);
                uint2 p1 = quantize_16_f32_to_fp4(vf1, e4m3fn_to_f32(static_cast<uint8_t>(sf2_u16 >> 8)), global_decode_scale);
                out_row[blk_pair] = make_uint4(p0.x, p0.y, p1.x, p1.y);
            } else {
                out_row[blk_pair] = make_uint4(0, 0, 0, 0);
            }
            uint32_t s_lo = static_cast<uint32_t>(sf2_u16);
            uint32_t s_hi = __shfl_down_sync(0xffffffffu, s_lo, 1);
            if ((lane & 1) == 0) {
                uint32_t packed_sf = s_lo | (s_hi << 16);
                int cb = blk_pair >> 1;
                int64_t swizzle_byte_idx =
                    (static_cast<int64_t>(row >> 7) * 80 + cb) * 512 +
                    (row & 31) * 16 +
                    ((row >> 5) & 3) * 4;
                *reinterpret_cast<uint32_t*>(out_scale_swizzled + swizzle_byte_idx) = packed_sf;
            }
        }
    }
}

// ============================================================================

// ============================================================================
// Stage 1 (M >= 2048): 1-Launch 0-Spill Persistent 320-Thread RMSNorm + NVFP4 + Direct 128x4 Swizzle
// 46 regs, 84B SMEM, 4 CTAs/SM (752 resident CTAs on 188 SMs), w0/w1 held in registers across Phase 1+2!
// ============================================================================
template<bool USE_CS>
__global__ __launch_bounds__(320, 4) void stage1_persistent_320t_kernel(
    const __nv_bfloat16* __restrict__ hidden_states,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ inv_rms_buf,
    uint32_t* __restrict__ amax_flag_5,
    uint2* __restrict__ out_fp4_u2,
    uint8_t* __restrict__ out_scale_swizzled,
    float* __restrict__ out_gds,
    float* __restrict__ out_v_alpha,
    const LayerScalars* __restrict__ d_params,
    int M, int M_padded, int reverse_rb
) {
    __shared__ float s_wsum[10];
    __shared__ float s_inv_rms;
    __shared__ float s_wmax[10];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    float eps = d_params->eps;

    const uint4* w_ptr = reinterpret_cast<const uint4*>(weight);
    uint4 w0 = ld_global_nc_u4(w_ptr + tid * 2 + 0);
    uint4 w1 = ld_global_nc_u4(w_ptr + tid * 2 + 1);

    float thread_amax = 0.0f;
    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        const uint4* row_ptr = reinterpret_cast<const uint4*>(hidden_states + static_cast<int64_t>(row) * 5120);
        uint4 x0 = ld_global_nc_u4(row_ptr + tid * 2 + 0);
        uint4 x1 = ld_global_nc_u4(row_ptr + tid * 2 + 1);
        float sq = 0.0f;
        auto add_sq = [&](uint4 xv) {
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(xb[i]);
                sq = __fadd_rn(sq, __fadd_rn(__fmul_rn(f.x, f.x), __fmul_rn(f.y, f.y)));
            }
        };
        add_sq(x0); add_sq(x1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq = __fadd_rn(sq, __shfl_down_sync(0xffffffffu, sq, off));
        if (lane == 0) s_wsum[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 10) ? s_wsum[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, off));
            if (lane == 0) {
                float ir = rsqrtf(__fadd_rn(__fmul_rn(s, 1.0f / 5120.0f), eps));
                s_inv_rms = ir;
                inv_rms_buf[row] = ir;
            }
        }
        __syncthreads();
        float inv_rms = s_inv_rms;
        auto max8 = [&](uint4 xv, uint4 wv) {
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 xf = __bfloat1622float2(xb[i]);
                __nv_bfloat162 n = __hmul2(wb[i], __floats2bfloat162_rn(__fmul_rn(xf.x, inv_rms), __fmul_rn(xf.y, inv_rms)));
                float2 of = __bfloat1622float2(n);
                thread_amax = fmaxf(thread_amax, fmaxf(fabsf(of.x), fabsf(of.y)));
            }
        };
        max8(x0, w0); max8(x1, w1);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) thread_amax = fmaxf(thread_amax, __shfl_down_sync(0xffffffffu, thread_amax, off));
    if (lane == 0) s_wmax[warp] = thread_amax;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 10) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, off));
        if (lane == 0) {
            atomicMaxFloatPos(amax_flag_5 + 0, val);
            __threadfence();
            uint32_t arrived = atomicAdd(amax_flag_5 + 4, 1u) + 1u;
            uint32_t target = static_cast<uint32_t>(gridDim.x);
            if (arrived < target) {
                uint32_t cur;
                do {
                    asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(cur) : "l"(amax_flag_5 + 4));
                } while (cur < target);
            }
        }
    }
    __syncthreads();

    float global_amax = __uint_as_float(*reinterpret_cast<volatile uint32_t*>(amax_flag_5 + 0));
    float global_encode_scale = fminf(__fdiv_rn(2688.0f, global_amax), FLT_MAX);
    if (global_encode_scale == 0.0f) global_encode_scale = 1.0f;
    float global_decode_scale = __fdiv_rn(1.0f, global_encode_scale);
    if (blockIdx.x == 0 && tid == 0) {
        *out_gds = global_decode_scale;
        *out_v_alpha = __bfloat162float(__float2bfloat16_rn(__fmul_rn(global_decode_scale, d_params->v_g_scale)));
        amax_flag_5[1] = 0u;
        amax_flag_5[3] = 0u;
    }

    int num_tiles = M_padded >> 2;
    int num_rb = M_padded >> 7;
    for (int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        int raw_rb = tile >> 5;
        int rb = reverse_rb ? (num_rb - 1 - raw_rb) : raw_rb;
        int r_lo = tile & 31;
        int m0 = rb * 128 + r_lo;
        uint32_t sf4_all[4];
        #pragma unroll
        for (int r_grp = 0; r_grp < 4; ++r_grp) {
            int m = m0 + r_grp * 32;
            uint2* out_row = out_fp4_u2 + static_cast<int64_t>(m) * 320;
            uint32_t sf0 = 0;
            if (m < M) {
                float inv_rms = inv_rms_buf[m];
                const uint4* row_ptr = reinterpret_cast<const uint4*>(hidden_states + static_cast<int64_t>(m) * 5120);
                uint4 x0 = USE_CS ? ld_global_cs_u4(row_ptr + tid * 2 + 0) : ld_global_nc_u4(row_ptr + tid * 2 + 0);
                uint4 x1 = USE_CS ? ld_global_cs_u4(row_ptr + tid * 2 + 1) : ld_global_nc_u4(row_ptr + tid * 2 + 1);
                float vf[16];
                float bmax = 0.0f;
                auto proc8 = [&](uint4 xv, uint4 wv, float* dst) {
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 xf = __bfloat1622float2(xb[i]);
                        __nv_bfloat162 n = __hmul2(wb[i], __floats2bfloat162_rn(__fmul_rn(xf.x, inv_rms), __fmul_rn(xf.y, inv_rms)));
                        float2 of = __bfloat1622float2(n);
                        dst[2 * i] = of.x; dst[2 * i + 1] = of.y;
                        bmax = fmaxf(bmax, fmaxf(fabsf(of.x), fabsf(of.y)));
                    }
                };
                proc8(x0, w0, vf); proc8(x1, w1, vf + 8);
                float ds0 = __fmul_rn(__fmul_rn(bmax, 1.0f / 6.0f), global_encode_scale);
                sf0 = static_cast<uint32_t>(f32x2_to_e4m3x2_rtne(ds0, 0.0f) & 0xFFu);
                out_row[tid] = quantize_16_f32_to_fp4(vf, e4m3fn_to_f32(static_cast<uint8_t>(sf0)), global_decode_scale);
            } else {
                out_row[tid] = make_uint2(0, 0);
            }
            uint32_t s1 = __shfl_down_sync(0xffffffffu, sf0, 1);
            uint32_t s2 = __shfl_down_sync(0xffffffffu, sf0, 2);
            uint32_t s3 = __shfl_down_sync(0xffffffffu, sf0, 3);
            sf4_all[r_grp] = sf0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        if ((tid & 3) == 0) {
            int cb = tid >> 2;
            int64_t swizzle_byte_idx = (static_cast<int64_t>(rb) * 80 + cb) * 512 + r_lo * 16;
            *reinterpret_cast<uint4*>(out_scale_swizzled + swizzle_byte_idx) = make_uint4(sf4_all[0], sf4_all[1], sf4_all[2], sf4_all[3]);
        }
    }
}

// Stage 1A (M >= 2048): 0-ULP 0-Spill 128-bit u4 SMEM RMSNorm + global_amax
// Uses ld_global_nc_u4 to keep tail ~90MB hot in L2 for reverse-order Stage 1B!
// ============================================================================
__global__ __launch_bounds__(128, 2) void stage1a_u4_smem_0ulp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ inv_rms_out,
    uint32_t* __restrict__ global_amax_bits,
    const LayerScalars* __restrict__ d_params,
    int M
) {
    __shared__ uint4 s_x[4][640];
    __shared__ float s_max[4];

    float eps = d_params->eps;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    uint4* sx4 = s_x[warp];
    float block_amax = 0.0f;

    for (int row = blockIdx.x * 4 + warp; row < M; row += gridDim.x * 4) {
        const uint4* r4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * 5120);
        #pragma unroll 4
        for (int k = 0; k < 20; ++k) sx4[lane + k * 32] = ld_global_nc_u4(r4 + lane + k * 32);
        __syncwarp();
        const uint2* sx2 = reinterpret_cast<const uint2*>(sx4);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 40; ++k) {
            uint2 raw = sx2[lane + k * 32];
            const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
            float f0 = __bfloat162float(b[0]), f1 = __bfloat162float(b[1]);
            float f2 = __bfloat162float(b[2]), f3 = __bfloat162float(b[3]);
            v0 = __fadd_rn(v0, __fmul_rn(f0, f0));
            v1 = __fadd_rn(v1, __fmul_rn(f1, f1));
            v2 = __fadd_rn(v2, __fmul_rn(f2, f2));
            v3 = __fadd_rn(v3, __fmul_rn(f3, f3));
        }
        float acc = __fadd_rn(__fadd_rn(__fadd_rn(v0, v1), v2), v3);
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, off));
        float inv_rms = 0.0f;
        if (lane == 0) {
            inv_rms = rsqrtf(__fadd_rn(__fmul_rn(acc, 1.0f / 5120.0f), eps));
            inv_rms_out[row] = inv_rms;
        }
        inv_rms = __shfl_sync(0xffffffffu, inv_rms, 0);

        #pragma unroll 4
        for (int k = 0; k < 20; ++k) {
            int idx = lane + k * 32;
            uint4 raw = sx4[idx];
            uint4 wraw = ld_global_nc_u4(w4 + idx);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 p = __bfloat1622float2(b2[i]);
                __nv_bfloat162 n = __hmul2(w2[i], __floats2bfloat162_rn(__fmul_rn(p.x, inv_rms), __fmul_rn(p.y, inv_rms)));
                float2 o = __bfloat1622float2(n);
                block_amax = fmaxf(block_amax, fmaxf(fabsf(o.x), fabsf(o.y)));
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) block_amax = fmaxf(block_amax, __shfl_down_sync(0xffffffffu, block_amax, off));
    if (lane == 0) s_max[warp] = block_amax;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 4) ? s_max[lane] : 0.0f;
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, 2));
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, 1));
        if (lane == 0) atomicMaxFloatPos(global_amax_bits, val);
    }
}

// ============================================================================
// Stage 1B (M >= 2048): 0-Spill 320-Thread RMSNorm + NVFP4 Quant + Direct 128x4 Swizzle (4-row)
// USE_CS=true evicts consumed hidden_states from L2, keeping x_fp4 hot for Q/K/V GEMMs!
// ============================================================================
template<bool USE_CS>
__global__ __launch_bounds__(320, 4) void rmsnorm_quant_swizzle_320t_4row_kernel(
    const __nv_bfloat16* __restrict__ hidden_states,
    const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ inv_rms_in,
    uint32_t* __restrict__ amax_flag_5,
    uint2* __restrict__ out_fp4_u2,
    uint8_t* __restrict__ out_scale_swizzled,
    float* __restrict__ out_gds,
    float* __restrict__ out_v_alpha,
    const LayerScalars* __restrict__ d_params,
    int M, int M_padded, int reverse_rb
) {
    int num_rb = M_padded >> 7;
    int raw_rb = blockIdx.x >> 5;
    int rb = reverse_rb ? (num_rb - 1 - raw_rb) : raw_rb;
    int r_lo = blockIdx.x & 31;
    int m0 = rb * 128 + r_lo;
    int tid = threadIdx.x;

    float global_amax = __uint_as_float(amax_flag_5[0]);
    float global_encode_scale = fminf(__fdiv_rn(2688.0f, global_amax), FLT_MAX);
    if (global_encode_scale == 0.0f) global_encode_scale = 1.0f;
    float global_decode_scale = __fdiv_rn(1.0f, global_encode_scale);

    if (blockIdx.x == 0 && tid == 0) {
        *out_gds = global_decode_scale;
        *out_v_alpha = __bfloat162float(__float2bfloat16_rn(__fmul_rn(global_decode_scale, d_params->v_g_scale)));
        amax_flag_5[1] = 0u;
        amax_flag_5[3] = 0u;
    }

    const uint4* w_ptr = reinterpret_cast<const uint4*>(weight);
    uint4 w0 = ld_global_nc_u4(w_ptr + tid * 2 + 0);
    uint4 w1 = ld_global_nc_u4(w_ptr + tid * 2 + 1);

    uint32_t sf4_all[4];
    #pragma unroll
    for (int r_grp = 0; r_grp < 4; ++r_grp) {
        int m = m0 + r_grp * 32;
        uint2* out_row = out_fp4_u2 + static_cast<int64_t>(m) * 320;
        uint32_t sf0 = 0;
        if (m < M) {
            float inv_rms = inv_rms_in[m];
            const uint4* row_ptr = reinterpret_cast<const uint4*>(hidden_states + static_cast<int64_t>(m) * 5120);
            uint4 x0 = USE_CS ? ld_global_cs_u4(row_ptr + tid * 2 + 0) : ld_global_nc_u4(row_ptr + tid * 2 + 0);
            uint4 x1 = USE_CS ? ld_global_cs_u4(row_ptr + tid * 2 + 1) : ld_global_nc_u4(row_ptr + tid * 2 + 1);
            float vf[16];
            float bmax = 0.0f;
            auto proc8 = [&](uint4 xv, uint4 wv, float* dst) {
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 xf = __bfloat1622float2(xb[i]);
                    __nv_bfloat162 n = __hmul2(wb[i], __floats2bfloat162_rn(__fmul_rn(xf.x, inv_rms), __fmul_rn(xf.y, inv_rms)));
                    float2 of = __bfloat1622float2(n);
                    dst[2 * i] = of.x; dst[2 * i + 1] = of.y;
                    bmax = fmaxf(bmax, fmaxf(fabsf(of.x), fabsf(of.y)));
                }
            };
            proc8(x0, w0, vf);
            proc8(x1, w1, vf + 8);
            float ds0 = __fmul_rn(__fmul_rn(bmax, 1.0f / 6.0f), global_encode_scale);
            sf0 = static_cast<uint32_t>(f32x2_to_e4m3x2_rtne(ds0, 0.0f) & 0xFFu);
            out_row[tid] = quantize_16_f32_to_fp4(vf, e4m3fn_to_f32(static_cast<uint8_t>(sf0)), global_decode_scale);
        } else {
            out_row[tid] = make_uint2(0, 0);
        }
        uint32_t s1 = __shfl_down_sync(0xffffffffu, sf0, 1);
        uint32_t s2 = __shfl_down_sync(0xffffffffu, sf0, 2);
        uint32_t s3 = __shfl_down_sync(0xffffffffu, sf0, 3);
        sf4_all[r_grp] = sf0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    if ((tid & 3) == 0) {
        int cb = tid >> 2;
        int64_t swizzle_byte_idx = (static_cast<int64_t>(rb) * 80 + cb) * 512 + r_lo * 16;
        *reinterpret_cast<uint4*>(out_scale_swizzled + swizzle_byte_idx) = make_uint4(sf4_all[0], sf4_all[1], sf4_all[2], sf4_all[3]);
    }
}

// ============================================================================
// Stage 3: K-ONLY 128-bit Half-Warp Norm+RoPE (Q-Norm+RoPE & V-Scale fused into FlashGQA!)
// ============================================================================
__device__ __forceinline__ uint4 compute_head_norm_rope_u4(
    uint4 raw, __nv_bfloat162 alpha2,
    const __nv_bfloat162* wb2, const __nv_bfloat162* cb2, const __nv_bfloat162* sb2,
    int sublane, float eps
) {
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&raw);
    float2 f[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        b2[i] = __hmul2(b2[i], alpha2);
        f[i] = __bfloat1622float2(b2[i]);
        sum_sq = __fadd_rn(sum_sq, __fadd_rn(__fmul_rn(f[i].x, f[i].x), __fmul_rn(f[i].y, f[i].y)));
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sum_sq = __fadd_rn(sum_sq, __shfl_xor_sync(0xffffffffu, sum_sq, off));
    }
    float inv_rms = rsqrtf(__fadd_rn(__fmul_rn(sum_sq, 1.0f / 128.0f), eps));

    uint32_t out_u[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 qn = __hmul2(wb2[i], __floats2bfloat162_rn(__fmul_rn(f[i].x, inv_rms), __fmul_rn(f[i].y, inv_rms)));
        uint32_t qn_u = *reinterpret_cast<const uint32_t*>(&qn);
        uint32_t p_u = __shfl_xor_sync(0xffffffffu, qn_u, 8);
        __nv_bfloat162 rot = *reinterpret_cast<const __nv_bfloat162*>(&p_u);
        if (sublane < 8) rot = __hneg2(rot);
        out_u[i] = bf16x2_add_rn(__hmul2(qn, cb2[i]), __hmul2(rot, sb2[i]));
    }
    return make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
}

__global__ void k_norm_rope_u4_inplace_kernel(
    __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    const float* __restrict__ x_gds_ptr,
    const LayerScalars* __restrict__ d_params,
    uint32_t* __restrict__ amax_flag_5
) {
    int m = blockIdx.x;
    if (m == 0 && threadIdx.x == 0) {
        amax_flag_5[0] = 0u;
        amax_flag_5[4] = 0u;
    }
    int hw = threadIdx.x >> 4;
    int sublane = threadIdx.x & 15;

    uint4 craw = ld_global_nc_u4(reinterpret_cast<const uint4*>(cos_ptr + static_cast<int64_t>(m) * 128) + sublane);
    uint4 sraw = ld_global_nc_u4(reinterpret_cast<const uint4*>(sin_ptr + static_cast<int64_t>(m) * 128) + sublane);
    uint4 wraw = ld_global_nc_u4(reinterpret_cast<const uint4*>(k_norm_w) + sublane);
    const __nv_bfloat162* cb2 = reinterpret_cast<const __nv_bfloat162*>(&craw);
    const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sraw);
    const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    __nv_bfloat162 alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(__fmul_rn(*x_gds_ptr, d_params->k_g_scale)));

    uint4* h_u4 = reinterpret_cast<uint4*>(k_ptr + static_cast<int64_t>(m) * 1024 + hw * 128);
    h_u4[sublane] = compute_head_norm_rope_u4(h_u4[sublane], alpha2, wb2, cb2, sb2, sublane, d_params->eps);
}

__global__ void v_scale_u4_inplace_kernel(
    __nv_bfloat16* __restrict__ v_ptr,
    const float* __restrict__ x_gds_ptr,
    const LayerScalars* __restrict__ d_params
) {
    int m = blockIdx.x;
    int hw = threadIdx.x >> 4;
    int sublane = threadIdx.x & 15;
    __nv_bfloat162 alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(__fmul_rn(*x_gds_ptr, d_params->v_g_scale)));
    uint4* v_u4 = reinterpret_cast<uint4*>(v_ptr + static_cast<int64_t>(m) * 1024 + hw * 128);
    uint4 raw = v_u4[sublane];
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) b2[i] = __hmul2(b2[i], alpha2);
    v_u4[sublane] = raw;
}

template<bool PRESCALE_V>
__global__ void kv_post_split_u4_kernel(
    const __nv_bfloat16* __restrict__ kv_ptr,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    const float* __restrict__ x_gds_ptr,
    const LayerScalars* __restrict__ d_params,
    uint32_t* __restrict__ amax_flag_5
) {
    int m = blockIdx.x;
    if (m == 0 && threadIdx.x == 0) {
        amax_flag_5[0] = 0u;
        amax_flag_5[4] = 0u;
    }
    int hw = threadIdx.x >> 4;
    int sublane = threadIdx.x & 15;

    uint4 craw = ld_global_nc_u4(reinterpret_cast<const uint4*>(cos_ptr + static_cast<int64_t>(m) * 128) + sublane);
    uint4 sraw = ld_global_nc_u4(reinterpret_cast<const uint4*>(sin_ptr + static_cast<int64_t>(m) * 128) + sublane);
    uint4 wraw = ld_global_nc_u4(reinterpret_cast<const uint4*>(k_norm_w) + sublane);
    const __nv_bfloat162* cb2 = reinterpret_cast<const __nv_bfloat162*>(&craw);
    const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sraw);
    const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    float x_gds = *x_gds_ptr;
    __nv_bfloat162 k_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(__fmul_rn(x_gds, d_params->k_g_scale)));

    const uint4* k_src = reinterpret_cast<const uint4*>(kv_ptr + static_cast<int64_t>(m) * 2048 + hw * 128);
    uint4* k_dst = reinterpret_cast<uint4*>(k_out + static_cast<int64_t>(m) * 1024 + hw * 128);
    k_dst[sublane] = compute_head_norm_rope_u4(k_src[sublane], k_alpha2, wb2, cb2, sb2, sublane, d_params->eps);

    const uint4* v_src = reinterpret_cast<const uint4*>(kv_ptr + static_cast<int64_t>(m) * 2048 + 1024 + hw * 128);
    uint4* v_dst = reinterpret_cast<uint4*>(v_out + static_cast<int64_t>(m) * 1024 + hw * 128);
    uint4 vraw = v_src[sublane];
    if constexpr (PRESCALE_V) {
        __nv_bfloat162 v_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(__fmul_rn(x_gds, d_params->v_g_scale)));
        __nv_bfloat162* vb2 = reinterpret_cast<__nv_bfloat162*>(&vraw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) vb2[i] = __hmul2(vb2[i], v_alpha2);
    }
    v_dst[sublane] = vraw;
}

// ============================================================================
// Stage 4: Pure-CUDA sm_120a Tensor Core Exact-BF16 FlashGQA
//   + Fused Q-RMSNorm+RoPE Prologue (ZERO extra SMEM, reuses s_KV!)
//   + 100% Zero-Touch-V Epilogue (v_alpha fused right after ldmatrix_x4_trans)
// ============================================================================
__device__ __forceinline__ int swz_chunk(int row, int chunk) {
    return chunk ^ (row & 7);
}
__device__ __forceinline__ void load_kv_tile_256(
    __nv_bfloat16* smem_kv,
    const __nv_bfloat16* gmem_kv_base,
    int kv_start, int tid
) {
    #pragma unroll
    for (int idx = tid; idx < 1024; idx += 256) {
        int r = idx >> 4;
        int c = idx & 15;
        int cs = swz_chunk(r, c);
        cp_async_cg_16(smem_kv + r * 128 + cs * 8,
                       gmem_kv_base + static_cast<int64_t>(kv_start + r) * 1024 + c * 8);
    }
    cp_async_commit();
}

// Fused Q-RMSNorm+RoPE Prologue for 8-warp FlashGQA:
// Each warp processes 16 rows x 128 BF16 into its own 4KB slice of s_KV (total 32KB = sizeof(s_KV))
__device__ __forceinline__ void load_q_norm_rope_regs_8w(
    uint32_t q_reg[8][4],
    uint4* smem_q_warp,
    const __nv_bfloat16* gmem_q_base,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* cos_q_base,
    const __nv_bfloat16* sin_q_base,
    __nv_bfloat162 q_alpha2,
    float eps,
    int lane
) {
    int half = lane >> 4;      // 0 or 1
    int sublane = lane & 15;   // 0..15

    uint4 wraw = ld_global_nc_u4(reinterpret_cast<const uint4*>(q_norm_w) + sublane);
    const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);

    #pragma unroll
    for (int rp = 0; rp < 8; ++rp) {
        int r_local = rp * 2 + half;
        uint4 raw  = ld_global_nc_u4(reinterpret_cast<const uint4*>(gmem_q_base + static_cast<int64_t>(r_local) * 5120) + sublane);
        uint4 craw = ld_global_nc_u4(reinterpret_cast<const uint4*>(cos_q_base  + static_cast<int64_t>(r_local) * 128)  + sublane);
        uint4 sraw = ld_global_nc_u4(reinterpret_cast<const uint4*>(sin_q_base  + static_cast<int64_t>(r_local) * 128)  + sublane);
        const __nv_bfloat162* cb2 = reinterpret_cast<const __nv_bfloat162*>(&craw);
        const __nv_bfloat162* sb2 = reinterpret_cast<const __nv_bfloat162*>(&sraw);
        uint4 q_out = compute_head_norm_rope_u4(raw, q_alpha2, wb2, cb2, sb2, sublane, eps);
        smem_q_warp[r_local * 16 + swz_chunk(r_local, sublane)] = q_out;
    }
    __syncwarp();

    int r_ld = lane & 15;
    int c_hi = lane >> 4;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        ldmatrix_x4(q_reg[k][0], q_reg[k][1], q_reg[k][2], q_reg[k][3],
                    cvta_smem(smem_q_warp + r_ld * 16 + swz_chunk(r_ld, k * 2 + c_hi)));
    }
}

__device__ __forceinline__ void scale_v_regs_bf16x2(
    uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3, __nv_bfloat162 v_alpha2
) {
    __nv_bfloat162 v0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b0), v_alpha2);
    __nv_bfloat162 v1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b1), v_alpha2);
    __nv_bfloat162 v2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b2), v_alpha2);
    __nv_bfloat162 v3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b3), v_alpha2);
    b0 = *reinterpret_cast<const uint32_t*>(&v0);
    b1 = *reinterpret_cast<const uint32_t*>(&v1);
    b2 = *reinterpret_cast<const uint32_t*>(&v2);
    b3 = *reinterpret_cast<const uint32_t*>(&v3);
}

// Stage O (16x128 BF16 per warp) into 32KB SMEM with swz_chunk and return warp local amax (from w09_a082)
__device__ __forceinline__ float stage_o_to_smem_and_amax_8w(
    float o_acc[16][4], uint4* smem_o_warp, int lane
) {
    int g = lane >> 2;
    int t = lane & 3;
    uint32_t* s_u32 = reinterpret_cast<uint32_t*>(smem_o_warp);
    float local_max = 0.0f;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        __nv_bfloat162 v0 = __floats2bfloat162_rn(o_acc[d][0], o_acc[d][1]);
        __nv_bfloat162 v1 = __floats2bfloat162_rn(o_acc[d][2], o_acc[d][3]);
        s_u32[(g * 16 + swz_chunk(g, d)) * 4 + t] = *reinterpret_cast<uint32_t*>(&v0);
        s_u32[((g + 8) * 16 + swz_chunk(g + 8, d)) * 4 + t] = *reinterpret_cast<uint32_t*>(&v1);
        float2 f0 = __bfloat1622float2(v0), f1 = __bfloat1622float2(v1);
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    return local_max;
}

// Coalesced 128-bit (uint4) SMEM-staged O epilogue (from w08_a076)
__device__ __forceinline__ float store_o_coalesced_and_amax_8w(
    float o_acc[16][4], uint4* smem_o_warp, __nv_bfloat16* O_base, int lane
) {
    float local_max = stage_o_to_smem_and_amax_8w(o_acc, smem_o_warp, lane);
    __syncwarp();
    int half = lane >> 4;
    int sublane = lane & 15;
    #pragma unroll
    for (int rp = 0; rp < 8; ++rp) {
        int r_local = rp * 2 + half;
        uint4* dst = reinterpret_cast<uint4*>(O_base + static_cast<int64_t>(r_local) * 5120);
        dst[sublane] = smem_o_warp[r_local * 16 + swz_chunk(r_local, sublane)];
    }
    return local_max;
}

// Tier A: S == 128 Register-Resident 1-Pass + Fused Q-RoPE + ZTV/PreScaledV (32KB or 48KB-overlap+coalesced-O)
template<bool USE_48K, bool PRESCALED_V>
__global__ __launch_bounds__(256, 2) void flash_gqa_8w_s128_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    const float* __restrict__ g_scalars_3,
    const LayerScalars* __restrict__ d_params,
    const __nv_bfloat16* __restrict__ mask,
    const uint32_t* __restrict__ mask_nz_flag,
    __nv_bfloat16* __restrict__ O,
    uint32_t* __restrict__ o_amax_bits,
    int B
) {
    __shared__ __nv_bfloat16 s_KV[USE_48K ? 3 : 2][64 * 128];

    int bh_q = blockIdx.x;
    int b = bh_q / 40;
    int h_q = bh_q - b * 40;
    int h_kv = h_q / 5;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int q_start = warp * 16;
    bool has_mask = (mask_nz_flag != nullptr) && (*mask_nz_flag != 0u);

    constexpr int S = 128;
    constexpr float SCALE_F32 = 0.08838834764831845f;
    constexpr float LOG2E = 1.4426950408889634f;

    __nv_bfloat162 q_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(__fmul_rn(g_scalars_3[0], d_params->q_g_scale)));
    __nv_bfloat162 v_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(g_scalars_3[1]));
    float eps = d_params->eps;

    int64_t tok_base = static_cast<int64_t>(b) * S + q_start;
    const __nv_bfloat16* Q_base = Q + tok_base * 5120 + h_q * 128;
    const __nv_bfloat16* K_base = K + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
    const __nv_bfloat16* V_base = V + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
    const __nv_bfloat16* M_base = has_mask ? (mask + tok_base * S) : nullptr;

    if constexpr (USE_48K) {
        load_kv_tile_256(s_KV[0], K_base, 0, threadIdx.x);
    }

    uint32_t q_reg[8][4];
    load_q_norm_rope_regs_8w(
        q_reg, reinterpret_cast<uint4*>(USE_48K ? s_KV[1] : s_KV[0]) + warp * 256,
        Q_base, q_norm_w, cos_ptr + tok_base * 128, sin_ptr + tok_base * 128,
        q_alpha2, eps, lane);
    __syncthreads();

    if constexpr (!USE_48K) {
        load_kv_tile_256(s_KV[0], K_base, 0, threadIdx.x);
    }
    load_kv_tile_256(s_KV[1], K_base, 64, threadIdx.x);

    uint2 s_reg[16];
    float m0 = -FLT_MAX, m1 = -FLT_MAX;

    #pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        if (blk == 0) cp_async_wait<1>();
        else          cp_async_wait<0>();
        __syncthreads();
        __nv_bfloat16* cur_K = s_KV[blk];

        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { acc[j][0]=0; acc[j][1]=0; acc[j][2]=0; acc[j][3]=0; }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                int kr = np * 16 + (lane & 15);
                int kc = ks * 2 + (lane >> 4);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, cvta_smem(cur_K + kr * 128 + swz_chunk(kr, kc) * 8));
                mma_m16n8k16_bf16(acc[np*2+0][0], acc[np*2+0][1], acc[np*2+0][2], acc[np*2+0][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b2);
                mma_m16n8k16_bf16(acc[np*2+1][0], acc[np*2+1][1], acc[np*2+1][2], acc[np*2+1][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b1, b3);
            }
        }
        __syncthreads();
        load_kv_tile_256(s_KV[blk], V_base, blk * 64, threadIdx.x);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][0], acc[j][1]));
            float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][2], acc[j][3]));
            __nv_bfloat162 s0 = __floats2bfloat162_rn(b0.x * SCALE_F32, b0.y * SCALE_F32);
            __nv_bfloat162 s1 = __floats2bfloat162_rn(b1.x * SCALE_F32, b1.y * SCALE_F32);
            if (has_mask) {
                int col = blk * 64 + j * 8 + t * 2;
                s0 = __hadd2(s0, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col));
                s1 = __hadd2(s1, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col));
            }
            s_reg[blk * 8 + j] = make_uint2(*reinterpret_cast<uint32_t*>(&s0), *reinterpret_cast<uint32_t*>(&s1));
            float2 sf0 = __bfloat1622float2(s0);
            float2 sf1 = __bfloat1622float2(s1);
            m0 = fmaxf(m0, fmaxf(sf0.x, sf0.y));
            m1 = fmaxf(m1, fmaxf(sf1.x, sf1.y));
        }
    }

    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
    float nm0 = -m0 * LOG2E, nm1 = -m1 * LOG2E;

    float l0 = 0.0f, l1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float2 sf0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&s_reg[j].x));
        float2 sf1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&s_reg[j].y));
        l0 += ex2_approx(fmaf(sf0.x, LOG2E, nm0)) + ex2_approx(fmaf(sf0.y, LOG2E, nm0));
        l1 += ex2_approx(fmaf(sf1.x, LOG2E, nm1)) + ex2_approx(fmaf(sf1.y, LOG2E, nm1));
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    nm0 -= lg2_approx(l0); nm1 -= lg2_approx(l1);

    float o_acc[16][4];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o_acc[d][0]=0; o_acc[d][1]=0; o_acc[d][2]=0; o_acc[d][3]=0; }

    #pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        if (blk == 0) cp_async_wait<1>();
        else          cp_async_wait<0>();
        __syncthreads();
        __nv_bfloat16* cur_V = s_KV[blk];

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint2 uL = s_reg[blk * 8 + ks * 2 + 0];
            uint2 uR = s_reg[blk * 8 + ks * 2 + 1];
            float2 fa = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uL.x));
            float2 fb = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uL.y));
            float2 fc = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uR.x));
            float2 fd = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uR.y));
            uint32_t a0 = pack_bf16x2_f32(ex2_approx(fmaf(fa.x, LOG2E, nm0)), ex2_approx(fmaf(fa.y, LOG2E, nm0)));
            uint32_t a1 = pack_bf16x2_f32(ex2_approx(fmaf(fb.x, LOG2E, nm1)), ex2_approx(fmaf(fb.y, LOG2E, nm1)));
            uint32_t a2 = pack_bf16x2_f32(ex2_approx(fmaf(fc.x, LOG2E, nm0)), ex2_approx(fmaf(fc.y, LOG2E, nm0)));
            uint32_t a3 = pack_bf16x2_f32(ex2_approx(fmaf(fd.x, LOG2E, nm1)), ex2_approx(fmaf(fd.y, LOG2E, nm1)));

            #pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int vr = ks * 16 + (lane & 15);
                int vc = dp * 2 + (lane >> 4);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4_trans(b0, b1, b2, b3, cvta_smem(cur_V + vr * 128 + swz_chunk(vr, vc) * 8));
                if constexpr (!PRESCALED_V) scale_v_regs_bf16x2(b0, b1, b2, b3, v_alpha2);
                mma_m16n8k16_bf16(o_acc[dp*2+0][0], o_acc[dp*2+0][1], o_acc[dp*2+0][2], o_acc[dp*2+0][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16(o_acc[dp*2+1][0], o_acc[dp*2+1][1], o_acc[dp*2+1][2], o_acc[dp*2+1][3], a0, a1, a2, a3, b2, b3);
            }
        }
    }

    __nv_bfloat16* O_base = O + tok_base * 5120 + h_q * 128;
    float local_max = 0.0f;
    if constexpr (USE_48K) {
        __syncthreads();
        local_max = store_o_coalesced_and_amax_8w(o_acc, reinterpret_cast<uint4*>(s_KV[0]) + warp * 256, O_base, lane);
    } else {
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            int col = d * 8 + t * 2;
            __nv_bfloat162 v0 = __floats2bfloat162_rn(o_acc[d][0], o_acc[d][1]);
            __nv_bfloat162 v1 = __floats2bfloat162_rn(o_acc[d][2], o_acc[d][3]);
            *reinterpret_cast<__nv_bfloat162*>(O_base + g * 5120 + col) = v0;
            *reinterpret_cast<__nv_bfloat162*>(O_base + (g + 8) * 5120 + col) = v1;
            float2 f0 = __bfloat1622float2(v0), f1 = __bfloat1622float2(v1);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    __shared__ float s_wmax[8];
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float cmax = s_wmax[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) cmax = fmaxf(cmax, s_wmax[i]);
        atomicMaxFloatPos(o_amax_bits, cmax);
    }
}

// Tier B: Persistent L2 s_cache FlashGQA (S in {256, 512, 1024, 2048}) + Fused Q-RoPE + ZTV/PreScaledV
template<bool USE_48K, bool PRESCALED_V>
__global__ __launch_bounds__(256, 2) void flash_gqa_8w_scache_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    const float* __restrict__ g_scalars_3,
    const LayerScalars* __restrict__ d_params,
    const __nv_bfloat16* __restrict__ mask,
    const uint32_t* __restrict__ mask_nz_flag,
    __nv_bfloat16* __restrict__ O,
    uint32_t* __restrict__ o_amax_bits,
    uint2* __restrict__ s_cache_u2,
    int B, int S
) {
    __shared__ __nv_bfloat16 s_KV[USE_48K ? 3 : 2][64 * 128];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    bool has_mask = (mask_nz_flag != nullptr) && (*mask_nz_flag != 0u);

    __nv_bfloat162 q_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(__fmul_rn(g_scalars_3[0], d_params->q_g_scale)));
    __nv_bfloat162 v_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(g_scalars_3[1]));
    float eps = d_params->eps;

    int num_q_blks = S >> 7;
    int total_tiles = B * 40 * num_q_blks;
    int num_kv_blks = S >> 6;

    int64_t warp_s_stride = static_cast<int64_t>(S >> 3) * 32;
    uint2* my_S = s_cache_u2 + (static_cast<int64_t>(blockIdx.x) * 8 + warp) * warp_s_stride;

    constexpr float SCALE_F32 = 0.08838834764831845f;
    constexpr float LOG2E = 1.4426950408889634f;
    float cta_max_all = 0.0f;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bh_q = tile_id / num_q_blks;
        int q_blk = tile_id - bh_q * num_q_blks;
        int b = bh_q / 40;
        int h_q = bh_q - b * 40;
        int h_kv = h_q / 5;
        int q_start = q_blk * 128 + warp * 16;

        int64_t tok_base = static_cast<int64_t>(b) * S + q_start;
        const __nv_bfloat16* Q_base = Q + tok_base * 5120 + h_q * 128;
        const __nv_bfloat16* K_base = K + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
        const __nv_bfloat16* V_base = V + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
        const __nv_bfloat16* M_base = has_mask ? (mask + tok_base * S) : nullptr;

        float m0 = -FLT_MAX, m1 = -FLT_MAX;
        float l0 = 0.0f, l1 = 0.0f;

        {
            if constexpr (USE_48K) {
                load_kv_tile_256(s_KV[0], K_base, 0, threadIdx.x);
            }
            uint32_t q_reg[8][4];
            load_q_norm_rope_regs_8w(
                q_reg, reinterpret_cast<uint4*>(USE_48K ? s_KV[1] : s_KV[0]) + warp * 256,
                Q_base, q_norm_w, cos_ptr + tok_base * 128, sin_ptr + tok_base * 128,
                q_alpha2, eps, lane);
            __syncthreads();

            if constexpr (!USE_48K) {
                load_kv_tile_256(s_KV[0], K_base, 0, threadIdx.x);
            }
            if (num_kv_blks > 1) load_kv_tile_256(s_KV[1], K_base, 64, threadIdx.x);

            for (int blk = 0; blk < num_kv_blks; ++blk) {
                if (blk + 1 < num_kv_blks) cp_async_wait<1>();
                else                       cp_async_wait<0>();
                __syncthreads();

                __nv_bfloat16* cur_K = s_KV[blk & 1];
                float acc[8][4];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
                }
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    #pragma unroll
                    for (int np = 0; np < 4; ++np) {
                        int kr = np * 16 + (lane & 15);
                        int kc = ks * 2 + (lane >> 4);
                        int kcs = swz_chunk(kr, kc);
                        uint32_t saddr = cvta_smem(cur_K + kr * 128 + kcs * 8);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, saddr);
                        mma_m16n8k16_bf16(acc[np*2+0][0], acc[np*2+0][1], acc[np*2+0][2], acc[np*2+0][3],
                                          q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b2);
                        mma_m16n8k16_bf16(acc[np*2+1][0], acc[np*2+1][1], acc[np*2+1][2], acc[np*2+1][3],
                                          q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b1, b3);
                    }
                }
                __syncthreads();
                if (blk + 2 < num_kv_blks) {
                    load_kv_tile_256(s_KV[blk & 1], K_base, (blk + 2) * 64, threadIdx.x);
                } else if (blk == num_kv_blks - 2) {
                    load_kv_tile_256(s_KV[blk & 1], V_base, 0, threadIdx.x);
                }

                float tm0 = m0, tm1 = m1;
                float2 sf0[8], sf1[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][0], acc[j][1]));
                    float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][2], acc[j][3]));
                    __nv_bfloat162 s0 = __floats2bfloat162_rn(b0.x * SCALE_F32, b0.y * SCALE_F32);
                    __nv_bfloat162 s1 = __floats2bfloat162_rn(b1.x * SCALE_F32, b1.y * SCALE_F32);
                    if (has_mask) {
                        int col = blk * 64 + j * 8 + t * 2;
                        s0 = __hadd2(s0, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col));
                        s1 = __hadd2(s1, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col));
                    }
                    my_S[static_cast<int64_t>(blk * 8 + j) * 32 + lane] =
                        make_uint2(*reinterpret_cast<uint32_t*>(&s0), *reinterpret_cast<uint32_t*>(&s1));
                    sf0[j] = __bfloat1622float2(s0);
                    sf1[j] = __bfloat1622float2(s1);
                    tm0 = fmaxf(tm0, fmaxf(sf0[j].x, sf0[j].y));
                    tm1 = fmaxf(tm1, fmaxf(sf1[j].x, sf1[j].y));
                }
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

                if (blk > 0) {
                    l0 *= ex2_approx((m0 - tm0) * LOG2E);
                    l1 *= ex2_approx((m1 - tm1) * LOG2E);
                }
                m0 = tm0; m1 = tm1;
                float nm0 = -m0 * LOG2E, nm1 = -m1 * LOG2E;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    l0 += ex2_approx(fmaf(sf0[j].x, LOG2E, nm0)) + ex2_approx(fmaf(sf0[j].y, LOG2E, nm0));
                    l1 += ex2_approx(fmaf(sf1[j].x, LOG2E, nm1)) + ex2_approx(fmaf(sf1[j].y, LOG2E, nm1));
                }
            }
        }

        int v0_buf = (num_kv_blks >= 2) ? ((num_kv_blks - 2) & 1) : 0;
        int v1_buf = v0_buf ^ 1;
        if (num_kv_blks == 1) load_kv_tile_256(s_KV[v0_buf], V_base, 0, threadIdx.x);
        else                  load_kv_tile_256(s_KV[v1_buf], V_base, 64, threadIdx.x);

        l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        float nm0 = -fmaf(m0, LOG2E, lg2_approx(l0)), nm1 = -fmaf(m1, LOG2E, lg2_approx(l1));

        {
            float o_acc[16][4];
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                o_acc[d][0] = 0.0f; o_acc[d][1] = 0.0f; o_acc[d][2] = 0.0f; o_acc[d][3] = 0.0f;
            }
            for (int blk = 0; blk < num_kv_blks; ++blk) {
                if (blk + 1 < num_kv_blks) cp_async_wait<1>();
                else                       cp_async_wait<0>();
                __syncthreads();

                int cur_buf = (v0_buf + blk) & 1;
                __nv_bfloat16* cur_V = s_KV[cur_buf];

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint2 uL = my_S[static_cast<int64_t>(blk * 8 + ks * 2 + 0) * 32 + lane];
                    uint2 uR = my_S[static_cast<int64_t>(blk * 8 + ks * 2 + 1) * 32 + lane];
                    float2 fa = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uL.x));
                    float2 fb = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uL.y));
                    float2 fc = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uR.x));
                    float2 fd = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uR.y));
                    uint32_t a0 = pack_bf16x2_f32(ex2_approx(fmaf(fa.x, LOG2E, nm0)),
                                                  ex2_approx(fmaf(fa.y, LOG2E, nm0)));
                    uint32_t a1 = pack_bf16x2_f32(ex2_approx(fmaf(fb.x, LOG2E, nm1)),
                                                  ex2_approx(fmaf(fb.y, LOG2E, nm1)));
                    uint32_t a2 = pack_bf16x2_f32(ex2_approx(fmaf(fc.x, LOG2E, nm0)),
                                                  ex2_approx(fmaf(fc.y, LOG2E, nm0)));
                    uint32_t a3 = pack_bf16x2_f32(ex2_approx(fmaf(fd.x, LOG2E, nm1)),
                                                  ex2_approx(fmaf(fd.y, LOG2E, nm1)));

                    #pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        int vr = ks * 16 + (lane & 15);
                        int vc = dp * 2 + (lane >> 4);
                        int vcs = swz_chunk(vr, vc);
                        uint32_t saddr = cvta_smem(cur_V + vr * 128 + vcs * 8);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4_trans(b0, b1, b2, b3, saddr);
                        if constexpr (!PRESCALED_V) scale_v_regs_bf16x2(b0, b1, b2, b3, v_alpha2);
                        mma_m16n8k16_bf16(o_acc[dp*2+0][0], o_acc[dp*2+0][1], o_acc[dp*2+0][2], o_acc[dp*2+0][3],
                                          a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_bf16(o_acc[dp*2+1][0], o_acc[dp*2+1][1], o_acc[dp*2+1][2], o_acc[dp*2+1][3],
                                          a0, a1, a2, a3, b2, b3);
                    }
                }
                __syncthreads();
                if (blk + 2 < num_kv_blks) {
                    load_kv_tile_256(s_KV[cur_buf], V_base, (blk + 2) * 64, threadIdx.x);
                }
            }

            __nv_bfloat16* O_base = O + tok_base * 5120 + h_q * 128;
            if constexpr (USE_48K) {
                float wmax = store_o_coalesced_and_amax_8w(o_acc, reinterpret_cast<uint4*>(s_KV[0]) + warp * 256, O_base, lane);
                cta_max_all = fmaxf(cta_max_all, wmax);
                __syncthreads();
            } else {
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    int col = d * 8 + t * 2;
                    __nv_bfloat162 v0 = __floats2bfloat162_rn(o_acc[d][0], o_acc[d][1]);
                    __nv_bfloat162 v1 = __floats2bfloat162_rn(o_acc[d][2], o_acc[d][3]);
                    *reinterpret_cast<__nv_bfloat162*>(O_base + g * 5120 + col) = v0;
                    *reinterpret_cast<__nv_bfloat162*>(O_base + (g + 8) * 5120 + col) = v1;
                    float2 f0 = __bfloat1622float2(v0), f1 = __bfloat1622float2(v1);
                    cta_max_all = fmaxf(cta_max_all, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                }
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        cta_max_all = fmaxf(cta_max_all, __shfl_down_sync(0xffffffffu, cta_max_all, off));
    }
    __shared__ float s_wmax[8];
    if (lane == 0) s_wmax[warp] = cta_max_all;
    __syncthreads();
    if (threadIdx.x == 0) {
        float cmax = s_wmax[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) cmax = fmaxf(cmax, s_wmax[i]);
        atomicMaxFloatPos(o_amax_bits, cmax);
    }
}

// Tier B-Fused: Resident-Grid FlashGQA + Exact In-SMEM NVFP4 E2M1 + Swizzled E4M3 Epilogue (from w09_a082, templated USE_48K & PRESCALED_V)
template<bool USE_48K, bool PRESCALED_V>
__global__ __launch_bounds__(256, 2) void flash_gqa_8w_scache_fused_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    const float* __restrict__ g_scalars_3,
    const LayerScalars* __restrict__ d_params,
    const __nv_bfloat16* __restrict__ mask,
    const uint32_t* __restrict__ mask_nz_flag,
    uint4* __restrict__ out_fp4_u4,
    uint8_t* __restrict__ out_scale_swizzled,
    float* __restrict__ out_o_alpha,
    uint32_t* __restrict__ o_amax_bits,
    uint32_t* __restrict__ grid_barrier_cnt,
    uint2* __restrict__ s_cache_u2,
    int B, int S
) {
    __shared__ __nv_bfloat16 s_KV[USE_48K ? 3 : 2][64 * 128];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    bool has_mask = (mask_nz_flag != nullptr) && (*mask_nz_flag != 0u);

    __nv_bfloat162 q_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(__fmul_rn(g_scalars_3[0], d_params->q_g_scale)));
    __nv_bfloat162 v_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(g_scalars_3[1]));
    float eps = d_params->eps;

    int num_q_blks = S >> 7;
    int num_kv_blks = S >> 6;
    int tile_id = blockIdx.x;
    int bh_q = tile_id / num_q_blks;
    int q_blk = tile_id - bh_q * num_q_blks;
    int b = bh_q / 40;
    int h_q = bh_q - b * 40;
    int h_kv = h_q / 5;
    int q_start = q_blk * 128 + warp * 16;

    int64_t warp_s_stride = static_cast<int64_t>(S >> 3) * 32;
    uint2* my_S = s_cache_u2 + (static_cast<int64_t>(blockIdx.x) * 8 + warp) * warp_s_stride;

    int64_t tok_base = static_cast<int64_t>(b) * S + q_start;
    const __nv_bfloat16* Q_base = Q + tok_base * 5120 + h_q * 128;
    const __nv_bfloat16* K_base = K + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
    const __nv_bfloat16* V_base = V + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
    const __nv_bfloat16* M_base = has_mask ? (mask + tok_base * S) : nullptr;

    constexpr float SCALE_F32 = 0.08838834764831845f;
    constexpr float LOG2E = 1.4426950408889634f;

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    {
        if constexpr (USE_48K) {
            load_kv_tile_256(s_KV[0], K_base, 0, threadIdx.x);
        }
        uint32_t q_reg[8][4];
        load_q_norm_rope_regs_8w(
            q_reg, reinterpret_cast<uint4*>(USE_48K ? s_KV[1] : s_KV[0]) + warp * 256,
            Q_base, q_norm_w, cos_ptr + tok_base * 128, sin_ptr + tok_base * 128,
            q_alpha2, eps, lane);
        __syncthreads();

        if constexpr (!USE_48K) {
            load_kv_tile_256(s_KV[0], K_base, 0, threadIdx.x);
        }
        if (num_kv_blks > 1) load_kv_tile_256(s_KV[1], K_base, 64, threadIdx.x);

        for (int blk = 0; blk < num_kv_blks; ++blk) {
            if (blk + 1 < num_kv_blks) cp_async_wait<1>();
            else                       cp_async_wait<0>();
            __syncthreads();

            __nv_bfloat16* cur_K = s_KV[blk & 1];
            float acc[8][4];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    int kr = np * 16 + (lane & 15);
                    int kc = ks * 2 + (lane >> 4);
                    int kcs = swz_chunk(kr, kc);
                    uint32_t saddr = cvta_smem(cur_K + kr * 128 + kcs * 8);
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, saddr);
                    mma_m16n8k16_bf16(acc[np*2+0][0], acc[np*2+0][1], acc[np*2+0][2], acc[np*2+0][3],
                                      q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b2);
                    mma_m16n8k16_bf16(acc[np*2+1][0], acc[np*2+1][1], acc[np*2+1][2], acc[np*2+1][3],
                                      q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b1, b3);
                }
            }
            __syncthreads();
            if (blk + 2 < num_kv_blks) {
                load_kv_tile_256(s_KV[blk & 1], K_base, (blk + 2) * 64, threadIdx.x);
            } else if (blk == num_kv_blks - 2) {
                load_kv_tile_256(s_KV[blk & 1], V_base, 0, threadIdx.x);
            }

            float tm0 = m0, tm1 = m1;
            float2 sf0[8], sf1[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][0], acc[j][1]));
                float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][2], acc[j][3]));
                __nv_bfloat162 s0 = __floats2bfloat162_rn(b0.x * SCALE_F32, b0.y * SCALE_F32);
                __nv_bfloat162 s1 = __floats2bfloat162_rn(b1.x * SCALE_F32, b1.y * SCALE_F32);
                if (has_mask) {
                    int col = blk * 64 + j * 8 + t * 2;
                    s0 = __hadd2(s0, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col));
                    s1 = __hadd2(s1, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col));
                }
                my_S[static_cast<int64_t>(blk * 8 + j) * 32 + lane] =
                    make_uint2(*reinterpret_cast<uint32_t*>(&s0), *reinterpret_cast<uint32_t*>(&s1));
                sf0[j] = __bfloat1622float2(s0);
                sf1[j] = __bfloat1622float2(s1);
                tm0 = fmaxf(tm0, fmaxf(sf0[j].x, sf0[j].y));
                tm1 = fmaxf(tm1, fmaxf(sf1[j].x, sf1[j].y));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            if (blk > 0) {
                l0 *= ex2_approx((m0 - tm0) * LOG2E);
                l1 *= ex2_approx((m1 - tm1) * LOG2E);
            }
            m0 = tm0; m1 = tm1;
            float nm0 = -m0 * LOG2E, nm1 = -m1 * LOG2E;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                l0 += ex2_approx(fmaf(sf0[j].x, LOG2E, nm0)) + ex2_approx(fmaf(sf0[j].y, LOG2E, nm0));
                l1 += ex2_approx(fmaf(sf1[j].x, LOG2E, nm1)) + ex2_approx(fmaf(sf1[j].y, LOG2E, nm1));
            }
        }
    }

    int v0_buf = (num_kv_blks >= 2) ? ((num_kv_blks - 2) & 1) : 0;
    int v1_buf = v0_buf ^ 1;
    if (num_kv_blks == 1) load_kv_tile_256(s_KV[v0_buf], V_base, 0, threadIdx.x);
    else                  load_kv_tile_256(s_KV[v1_buf], V_base, 64, threadIdx.x);

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float nm0 = -fmaf(m0, LOG2E, lg2_approx(l0)), nm1 = -fmaf(m1, LOG2E, lg2_approx(l1));

    float local_max = 0.0f;
    {
        float o_acc[16][4];
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            o_acc[d][0] = 0.0f; o_acc[d][1] = 0.0f; o_acc[d][2] = 0.0f; o_acc[d][3] = 0.0f;
        }
        for (int blk = 0; blk < num_kv_blks; ++blk) {
            if (blk + 1 < num_kv_blks) cp_async_wait<1>();
            else                       cp_async_wait<0>();
            __syncthreads();

            int cur_buf = (v0_buf + blk) & 1;
            __nv_bfloat16* cur_V = s_KV[cur_buf];

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint2 uL = my_S[static_cast<int64_t>(blk * 8 + ks * 2 + 0) * 32 + lane];
                uint2 uR = my_S[static_cast<int64_t>(blk * 8 + ks * 2 + 1) * 32 + lane];
                float2 fa = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uL.x));
                float2 fb = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uL.y));
                float2 fc = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uR.x));
                float2 fd = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uR.y));
                uint32_t a0 = pack_bf16x2_f32(ex2_approx(fmaf(fa.x, LOG2E, nm0)),
                                              ex2_approx(fmaf(fa.y, LOG2E, nm0)));
                uint32_t a1 = pack_bf16x2_f32(ex2_approx(fmaf(fb.x, LOG2E, nm1)),
                                              ex2_approx(fmaf(fb.y, LOG2E, nm1)));
                uint32_t a2 = pack_bf16x2_f32(ex2_approx(fmaf(fc.x, LOG2E, nm0)),
                                              ex2_approx(fmaf(fc.y, LOG2E, nm0)));
                uint32_t a3 = pack_bf16x2_f32(ex2_approx(fmaf(fd.x, LOG2E, nm1)),
                                              ex2_approx(fmaf(fd.y, LOG2E, nm1)));

                #pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    int vr = ks * 16 + (lane & 15);
                    int vc = dp * 2 + (lane >> 4);
                    int vcs = swz_chunk(vr, vc);
                    uint32_t saddr = cvta_smem(cur_V + vr * 128 + vcs * 8);
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4_trans(b0, b1, b2, b3, saddr);
                    if constexpr (!PRESCALED_V) {
                        scale_v_regs_bf16x2(b0, b1, b2, b3, v_alpha2);
                    }
                    mma_m16n8k16_bf16(o_acc[dp*2+0][0], o_acc[dp*2+0][1], o_acc[dp*2+0][2], o_acc[dp*2+0][3],
                                      a0, a1, a2, a3, b0, b1);
                    mma_m16n8k16_bf16(o_acc[dp*2+1][0], o_acc[dp*2+1][1], o_acc[dp*2+1][2], o_acc[dp*2+1][3],
                                      a0, a1, a2, a3, b2, b3);
                }
            }
            __syncthreads();
            if (blk + 2 < num_kv_blks) {
                load_kv_tile_256(s_KV[cur_buf], V_base, (blk + 2) * 64, threadIdx.x);
            }
        }
        // Stage 128x128 BF16 O tile into s_KV[0..1] (32KB, zero extra SMEM, o_acc dies after this scope!)
        local_max = stage_o_to_smem_and_amax_8w(o_acc, reinterpret_cast<uint4*>(s_KV[0]) + warp * 256, lane);
    }

    // Reduce CTA amax and synchronize across all resident CTAs to obtain exact global_amax
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    }
    __shared__ float s_wmax[8];
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    if (threadIdx.x == 0) {
        float cmax = s_wmax[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) cmax = fmaxf(cmax, s_wmax[i]);
        atomicMaxFloatPos(o_amax_bits, cmax);
        __threadfence();
        uint32_t arrived = atomicAdd(grid_barrier_cnt, 1u) + 1u;
        uint32_t target = static_cast<uint32_t>(gridDim.x);
        if (arrived < target) {
            uint32_t cur;
            do {
                asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(cur) : "l"(grid_barrier_cnt));
            } while (cur < target);
        }
    }
    __syncthreads();

    // Exact NVFP4 E2M1 + Swizzled 128x4 E4M3 quantization directly from s_KV[0..1] SMEM!
    float global_amax = __uint_as_float(*o_amax_bits);
    float global_encode_scale = fminf(__fdiv_rn(2688.0f, global_amax), FLT_MAX);
    if (global_encode_scale == 0.0f) global_encode_scale = 1.0f;
    float global_decode_scale = __fdiv_rn(1.0f, global_encode_scale);

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *out_o_alpha = __bfloat162float(__float2bfloat16_rn(__fmul_rn(global_decode_scale, d_params->o_g_scale)));
        if (mask_nz_flag != nullptr) const_cast<uint32_t*>(mask_nz_flag)[0] = 0u;
    }

    const uint4* s_o_u4 = reinterpret_cast<const uint4*>(s_KV[0]);
    int r_lo = threadIdx.x >> 3;   // 0..31
    int b_col = threadIdx.x & 7;   // 0..7 (8 NVFP4 blocks across head_dim=128)
    int m_base = b * S + q_blk * 128;
    int rb = m_base >> 7;

    uint32_t sf4_all[4];
    #pragma unroll
    for (int r_grp = 0; r_grp < 4; ++r_grp) {
        int r_local = r_lo + r_grp * 32;
        uint4 x0 = s_o_u4[r_local * 16 + swz_chunk(r_local, b_col * 2 + 0)];
        uint4 x1 = s_o_u4[r_local * 16 + swz_chunk(r_local, b_col * 2 + 1)];

        float vf[16];
        float bmax = 0.0f;
        const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(xb0[i]);
            vf[2 * i] = f0.x;
            vf[2 * i + 1] = f0.y;
            bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f1 = __bfloat1622float2(xb1[i]);
            vf[8 + 2 * i] = f1.x;
            vf[8 + 2 * i + 1] = f1.y;
            bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        }

        float ds = __fmul_rn(__fmul_rn(bmax, 1.0f / 6.0f), global_encode_scale);
        uint8_t sf = static_cast<uint8_t>(f32x2_to_e4m3x2_rtne(ds, 0.0f) & 0xFFu);
        uint2 p = quantize_16_f32_to_fp4(vf, e4m3fn_to_f32(sf), global_decode_scale);

        uint32_t px_hi = __shfl_down_sync(0xffffffffu, p.x, 1);
        uint32_t py_hi = __shfl_down_sync(0xffffffffu, p.y, 1);
        if ((b_col & 1) == 0) {
            int m = m_base + r_local;
            out_fp4_u4[static_cast<int64_t>(m) * 160 + h_q * 4 + (b_col >> 1)] =
                make_uint4(p.x, p.y, px_hi, py_hi);
        }

        uint32_t s0 = static_cast<uint32_t>(sf);
        uint32_t s1 = __shfl_down_sync(0xffffffffu, s0, 1);
        uint32_t s2 = __shfl_down_sync(0xffffffffu, s0, 2);
        uint32_t s3 = __shfl_down_sync(0xffffffffu, s0, 3);
        sf4_all[r_grp] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }

    if ((b_col & 3) == 0) {
        int cb = h_q * 2 + (b_col >> 2);
        int64_t swizzle_byte_idx = (static_cast<int64_t>(rb) * 80 + cb) * 512 + r_lo * 16;
        *reinterpret_cast<uint4*>(out_scale_swizzled + swizzle_byte_idx) =
            make_uint4(sf4_all[0], sf4_all[1], sf4_all[2], sf4_all[3]);
    }
}

__device__ __forceinline__ void load_kv_tile_32_256(
    __nv_bfloat16* smem_kv,
    const __nv_bfloat16* gmem_kv_base,
    int kv_start,
    int tid
) {
    #pragma unroll
    for (int idx = tid; idx < 512; idx += 256) {
        int r = idx >> 4;
        int c = idx & 15;
        int cs = swz_chunk(r, c);
        cp_async_cg_16(smem_kv + r * 128 + cs * 8,
                       gmem_kv_base + static_cast<int64_t>(kv_start + r) * 1024 + c * 8);
    }
    cp_async_commit();
}

// Tier C-2CTA: Zero-Spill 2-CTA/SM (32KB SMEM!) 8-warp 2-Pass Recompute FlashGQA (S >= 4096, from w09_a089)
template<bool PRESCALED_V>
__global__ __launch_bounds__(256, 2) void flash_gqa_8w_2pass_32kb_2cta_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    const float* __restrict__ g_scalars_3,
    const LayerScalars* __restrict__ d_params,
    const __nv_bfloat16* __restrict__ mask,
    const uint32_t* __restrict__ mask_nz_flag,
    __nv_bfloat16* __restrict__ O,
    uint32_t* __restrict__ o_amax_bits,
    int B, int S
) {
    __shared__ __nv_bfloat16 s_buf[2][64 * 128];

    int q_blk = blockIdx.x;
    int bh_q = blockIdx.y;
    int b = bh_q / 40;
    int h_q = bh_q - b * 40;
    int h_kv = h_q / 5;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int q_start = q_blk * 128 + warp * 16;
    bool has_mask = (mask_nz_flag != nullptr) && (*mask_nz_flag != 0u);

    __nv_bfloat162 q_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(__fmul_rn(g_scalars_3[0], d_params->q_g_scale)));
    __nv_bfloat162 v_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(g_scalars_3[1]));
    float eps = d_params->eps;

    int64_t tok_base = static_cast<int64_t>(b) * S + q_start;
    const __nv_bfloat16* Q_base = Q + tok_base * 5120 + h_q * 128;
    const __nv_bfloat16* K_base = K + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
    const __nv_bfloat16* V_base = V + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
    const __nv_bfloat16* M_base = has_mask ? (mask + tok_base * S) : nullptr;

    uint32_t q_reg[8][4];
    load_q_norm_rope_regs_8w(
        q_reg, reinterpret_cast<uint4*>(s_buf[0]) + warp * 256,
        Q_base, q_norm_w, cos_ptr + tok_base * 128, sin_ptr + tok_base * 128,
        q_alpha2, eps, lane);
    __syncthreads();
    load_kv_tile_256(s_buf[0], K_base, 0, threadIdx.x);
    load_kv_tile_256(s_buf[1], K_base, 64, threadIdx.x);

    int num_kv_blks = S >> 6;
    constexpr float SCALE_F32 = 0.08838834764831845f;
    constexpr float LOG2E = 1.4426950408889634f;

    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;

    for (int blk = 0; blk < num_kv_blks; ++blk) {
        if (blk + 1 < num_kv_blks) cp_async_wait<1>();
        else                       cp_async_wait<0>();
        __syncthreads();
        __nv_bfloat16* cur_K = s_buf[blk & 1];

        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { acc[j][0]=0; acc[j][1]=0; acc[j][2]=0; acc[j][3]=0; }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                int kr = np * 16 + (lane & 15);
                int kc = ks * 2 + (lane >> 4);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, cvta_smem(cur_K + kr * 128 + swz_chunk(kr, kc) * 8));
                mma_m16n8k16_bf16(acc[np*2+0][0], acc[np*2+0][1], acc[np*2+0][2], acc[np*2+0][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b2);
                mma_m16n8k16_bf16(acc[np*2+1][0], acc[np*2+1][1], acc[np*2+1][2], acc[np*2+1][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b1, b3);
            }
        }
        __syncthreads();
        if (blk + 2 < num_kv_blks) load_kv_tile_256(s_buf[blk & 1], K_base, (blk + 2) * 64, threadIdx.x);

        float tm0 = m0, tm1 = m1;
        float2 sf0[8], sf1[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][0], acc[j][1]));
            float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][2], acc[j][3]));
            __nv_bfloat162 s0 = __floats2bfloat162_rn(b0.x * SCALE_F32, b0.y * SCALE_F32);
            __nv_bfloat162 s1 = __floats2bfloat162_rn(b1.x * SCALE_F32, b1.y * SCALE_F32);
            if (has_mask) {
                int col = blk * 64 + j * 8 + t * 2;
                s0 = __hadd2(s0, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col));
                s1 = __hadd2(s1, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col));
            }
            sf0[j] = __bfloat1622float2(s0);
            sf1[j] = __bfloat1622float2(s1);
            tm0 = fmaxf(tm0, fmaxf(sf0[j].x, sf0[j].y));
            tm1 = fmaxf(tm1, fmaxf(sf1[j].x, sf1[j].y));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        if (blk > 0) { l0 *= ex2_approx((m0 - tm0) * LOG2E); l1 *= ex2_approx((m1 - tm1) * LOG2E); }
        m0 = tm0; m1 = tm1;
        float nm0 = -m0 * LOG2E, nm1 = -m1 * LOG2E;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            l0 += ex2_approx(fmaf(sf0[j].x, LOG2E, nm0)) + ex2_approx(fmaf(sf0[j].y, LOG2E, nm0));
            l1 += ex2_approx(fmaf(sf1[j].x, LOG2E, nm1)) + ex2_approx(fmaf(sf1[j].y, LOG2E, nm1));
        }
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float nm0 = -fmaf(m0, LOG2E, lg2_approx(l0)), nm1 = -fmaf(m1, LOG2E, lg2_approx(l1));

    float o_acc[16][4];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o_acc[d][0]=0; o_acc[d][1]=0; o_acc[d][2]=0; o_acc[d][3]=0; }

    __nv_bfloat16* s_K2[2] = { s_buf[0], s_buf[0] + 32 * 128 };
    __nv_bfloat16* s_V2[2] = { s_buf[1], s_buf[1] + 32 * 128 };
    int num_kv_blks2 = S >> 5;
    load_kv_tile_32_256(s_K2[0], K_base, 0, threadIdx.x);
    load_kv_tile_32_256(s_V2[0], V_base, 0, threadIdx.x);

    for (int blk = 0; blk < num_kv_blks2; ++blk) {
        if (blk + 1 < num_kv_blks2) {
            load_kv_tile_32_256(s_K2[(blk + 1) & 1], K_base, (blk + 1) * 32, threadIdx.x);
            load_kv_tile_32_256(s_V2[(blk + 1) & 1], V_base, (blk + 1) * 32, threadIdx.x);
            cp_async_wait<2>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        __nv_bfloat16* cur_K = s_K2[blk & 1];
        __nv_bfloat16* cur_V = s_V2[blk & 1];

        float acc[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) { acc[j][0]=0; acc[j][1]=0; acc[j][2]=0; acc[j][3]=0; }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                int kr = np * 16 + (lane & 15);
                int kc = ks * 2 + (lane >> 4);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, cvta_smem(cur_K + kr * 128 + swz_chunk(kr, kc) * 8));
                mma_m16n8k16_bf16(acc[np*2+0][0], acc[np*2+0][1], acc[np*2+0][2], acc[np*2+0][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b2);
                mma_m16n8k16_bf16(acc[np*2+1][0], acc[np*2+1][1], acc[np*2+1][2], acc[np*2+1][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b1, b3);
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            float2 b00 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+0][0], acc[ks*2+0][1]));
            float2 b10 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+0][2], acc[ks*2+0][3]));
            float2 b08 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+1][0], acc[ks*2+1][1]));
            float2 b18 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+1][2], acc[ks*2+1][3]));
            __nv_bfloat162 s00 = __floats2bfloat162_rn(b00.x * SCALE_F32, b00.y * SCALE_F32);
            __nv_bfloat162 s10 = __floats2bfloat162_rn(b10.x * SCALE_F32, b10.y * SCALE_F32);
            __nv_bfloat162 s08 = __floats2bfloat162_rn(b08.x * SCALE_F32, b08.y * SCALE_F32);
            __nv_bfloat162 s18 = __floats2bfloat162_rn(b18.x * SCALE_F32, b18.y * SCALE_F32);
            if (has_mask) {
                int col0 = blk * 32 + ks * 16 + t * 2;
                int col8 = col0 + 8;
                s00 = __hadd2(s00, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col0));
                s10 = __hadd2(s10, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col0));
                s08 = __hadd2(s08, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col8));
                s18 = __hadd2(s18, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col8));
            }
            float2 fa = __bfloat1622float2(s00), fb = __bfloat1622float2(s10);
            float2 fc = __bfloat1622float2(s08), fd = __bfloat1622float2(s18);
            uint32_t a0 = pack_bf16x2_f32(ex2_approx(fmaf(fa.x, LOG2E, nm0)), ex2_approx(fmaf(fa.y, LOG2E, nm0)));
            uint32_t a1 = pack_bf16x2_f32(ex2_approx(fmaf(fb.x, LOG2E, nm1)), ex2_approx(fmaf(fb.y, LOG2E, nm1)));
            uint32_t a2 = pack_bf16x2_f32(ex2_approx(fmaf(fc.x, LOG2E, nm0)), ex2_approx(fmaf(fc.y, LOG2E, nm0)));
            uint32_t a3 = pack_bf16x2_f32(ex2_approx(fmaf(fd.x, LOG2E, nm1)), ex2_approx(fmaf(fd.y, LOG2E, nm1)));
            #pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int vr = ks * 16 + (lane & 15);
                int vc = dp * 2 + (lane >> 4);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4_trans(b0, b1, b2, b3, cvta_smem(cur_V + vr * 128 + swz_chunk(vr, vc) * 8));
                if constexpr (!PRESCALED_V) {
                    scale_v_regs_bf16x2(b0, b1, b2, b3, v_alpha2);
                }
                mma_m16n8k16_bf16(o_acc[dp*2+0][0], o_acc[dp*2+0][1], o_acc[dp*2+0][2], o_acc[dp*2+0][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16(o_acc[dp*2+1][0], o_acc[dp*2+1][1], o_acc[dp*2+1][2], o_acc[dp*2+1][3], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }

    __nv_bfloat16* O_base = O + tok_base * 5120 + h_q * 128;
    float local_max = store_o_coalesced_and_amax_8w(o_acc, reinterpret_cast<uint4*>(s_buf[0]) + warp * 256, O_base, lane);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    __shared__ float s_wmax[8];
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float cmax = s_wmax[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) cmax = fmaxf(cmax, s_wmax[i]);
        atomicMaxFloatPos(o_amax_bits, cmax);
    }
}

// Tier C: Zero-Spill 8-warp 2-Pass Recompute FlashGQA (S >= 4096) + Fused Q-RoPE + ZTV/PreScaledV
template<bool USE_COALESCED_O, bool PRESCALED_V>
__global__ __launch_bounds__(256, 1) void flash_gqa_8w_2pass_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    const float* __restrict__ g_scalars_3,
    const LayerScalars* __restrict__ d_params,
    const __nv_bfloat16* __restrict__ mask,
    const uint32_t* __restrict__ mask_nz_flag,
    __nv_bfloat16* __restrict__ O,
    uint32_t* __restrict__ o_amax_bits,
    int B, int S
) {
    __shared__ __nv_bfloat16 s_K[2][64 * 128];
    __shared__ __nv_bfloat16 s_V[2][64 * 128];

    int q_blk = blockIdx.x;
    int bh_q = blockIdx.y;
    int b = bh_q / 40;
    int h_q = bh_q - b * 40;
    int h_kv = h_q / 5;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int q_start = q_blk * 128 + warp * 16;
    bool has_mask = (mask_nz_flag != nullptr) && (*mask_nz_flag != 0u);

    __nv_bfloat162 q_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(__fmul_rn(g_scalars_3[0], d_params->q_g_scale)));
    __nv_bfloat162 v_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(g_scalars_3[1]));
    float eps = d_params->eps;

    int64_t tok_base = static_cast<int64_t>(b) * S + q_start;
    const __nv_bfloat16* Q_base = Q + tok_base * 5120 + h_q * 128;
    const __nv_bfloat16* K_base = K + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
    const __nv_bfloat16* V_base = V + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
    const __nv_bfloat16* M_base = has_mask ? (mask + tok_base * S) : nullptr;

    // Overlap K[0] and K[1] cp.async into s_K with Q-Norm+RoPE staging into s_V!
    load_kv_tile_256(s_K[0], K_base, 0, threadIdx.x);
    load_kv_tile_256(s_K[1], K_base, 64, threadIdx.x);

    uint32_t q_reg[8][4];
    load_q_norm_rope_regs_8w(
        q_reg, reinterpret_cast<uint4*>(s_V) + warp * 256,
        Q_base, q_norm_w, cos_ptr + tok_base * 128, sin_ptr + tok_base * 128,
        q_alpha2, eps, lane);

    int num_kv_blks = S >> 6;
    constexpr float SCALE_F32 = 0.08838834764831845f;
    constexpr float LOG2E = 1.4426950408889634f;

    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;

    for (int blk = 0; blk < num_kv_blks; ++blk) {
        if (blk + 1 < num_kv_blks) cp_async_wait<1>();
        else                       cp_async_wait<0>();
        __syncthreads();
        __nv_bfloat16* cur_K = s_K[blk & 1];

        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { acc[j][0]=0; acc[j][1]=0; acc[j][2]=0; acc[j][3]=0; }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                int kr = np * 16 + (lane & 15);
                int kc = ks * 2 + (lane >> 4);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, cvta_smem(cur_K + kr * 128 + swz_chunk(kr, kc) * 8));
                mma_m16n8k16_bf16(acc[np*2+0][0], acc[np*2+0][1], acc[np*2+0][2], acc[np*2+0][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b2);
                mma_m16n8k16_bf16(acc[np*2+1][0], acc[np*2+1][1], acc[np*2+1][2], acc[np*2+1][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b1, b3);
            }
        }
        __syncthreads();
        if (blk + 2 < num_kv_blks) load_kv_tile_256(s_K[blk & 1], K_base, (blk + 2) * 64, threadIdx.x);

        float tm0 = m0, tm1 = m1;
        float2 sf0[8], sf1[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][0], acc[j][1]));
            float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][2], acc[j][3]));
            __nv_bfloat162 s0 = __floats2bfloat162_rn(b0.x * SCALE_F32, b0.y * SCALE_F32);
            __nv_bfloat162 s1 = __floats2bfloat162_rn(b1.x * SCALE_F32, b1.y * SCALE_F32);
            if (has_mask) {
                int col = blk * 64 + j * 8 + t * 2;
                s0 = __hadd2(s0, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col));
                s1 = __hadd2(s1, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col));
            }
            sf0[j] = __bfloat1622float2(s0);
            sf1[j] = __bfloat1622float2(s1);
            tm0 = fmaxf(tm0, fmaxf(sf0[j].x, sf0[j].y));
            tm1 = fmaxf(tm1, fmaxf(sf1[j].x, sf1[j].y));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        if (blk > 0) { l0 *= ex2_approx((m0 - tm0) * LOG2E); l1 *= ex2_approx((m1 - tm1) * LOG2E); }
        m0 = tm0; m1 = tm1;
        float nm0 = -m0 * LOG2E, nm1 = -m1 * LOG2E;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            l0 += ex2_approx(fmaf(sf0[j].x, LOG2E, nm0)) + ex2_approx(fmaf(sf0[j].y, LOG2E, nm0));
            l1 += ex2_approx(fmaf(sf1[j].x, LOG2E, nm1)) + ex2_approx(fmaf(sf1[j].y, LOG2E, nm1));
        }
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float nm0 = -fmaf(m0, LOG2E, lg2_approx(l0)), nm1 = -fmaf(m1, LOG2E, lg2_approx(l1));

    float o_acc[16][4];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o_acc[d][0]=0; o_acc[d][1]=0; o_acc[d][2]=0; o_acc[d][3]=0; }

    load_kv_tile_256(s_K[0], K_base, 0, threadIdx.x);
    load_kv_tile_256(s_V[0], V_base, 0, threadIdx.x);

    for (int blk = 0; blk < num_kv_blks; ++blk) {
        if (blk + 1 < num_kv_blks) {
            load_kv_tile_256(s_K[(blk + 1) & 1], K_base, (blk + 1) * 64, threadIdx.x);
            load_kv_tile_256(s_V[(blk + 1) & 1], V_base, (blk + 1) * 64, threadIdx.x);
            cp_async_wait<2>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        __nv_bfloat16* cur_K = s_K[blk & 1];
        __nv_bfloat16* cur_V = s_V[blk & 1];

        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { acc[j][0]=0; acc[j][1]=0; acc[j][2]=0; acc[j][3]=0; }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                int kr = np * 16 + (lane & 15);
                int kc = ks * 2 + (lane >> 4);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, cvta_smem(cur_K + kr * 128 + swz_chunk(kr, kc) * 8));
                mma_m16n8k16_bf16(acc[np*2+0][0], acc[np*2+0][1], acc[np*2+0][2], acc[np*2+0][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b2);
                mma_m16n8k16_bf16(acc[np*2+1][0], acc[np*2+1][1], acc[np*2+1][2], acc[np*2+1][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b1, b3);
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float2 b00 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+0][0], acc[ks*2+0][1]));
            float2 b10 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+0][2], acc[ks*2+0][3]));
            float2 b08 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+1][0], acc[ks*2+1][1]));
            float2 b18 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+1][2], acc[ks*2+1][3]));
            __nv_bfloat162 s00 = __floats2bfloat162_rn(b00.x * SCALE_F32, b00.y * SCALE_F32);
            __nv_bfloat162 s10 = __floats2bfloat162_rn(b10.x * SCALE_F32, b10.y * SCALE_F32);
            __nv_bfloat162 s08 = __floats2bfloat162_rn(b08.x * SCALE_F32, b08.y * SCALE_F32);
            __nv_bfloat162 s18 = __floats2bfloat162_rn(b18.x * SCALE_F32, b18.y * SCALE_F32);
            if (has_mask) {
                int col0 = blk * 64 + ks * 16 + t * 2;
                int col8 = col0 + 8;
                s00 = __hadd2(s00, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col0));
                s10 = __hadd2(s10, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col0));
                s08 = __hadd2(s08, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col8));
                s18 = __hadd2(s18, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col8));
            }
            float2 fa = __bfloat1622float2(s00), fb = __bfloat1622float2(s10);
            float2 fc = __bfloat1622float2(s08), fd = __bfloat1622float2(s18);
            uint32_t a0 = pack_bf16x2_f32(ex2_approx(fmaf(fa.x, LOG2E, nm0)), ex2_approx(fmaf(fa.y, LOG2E, nm0)));
            uint32_t a1 = pack_bf16x2_f32(ex2_approx(fmaf(fb.x, LOG2E, nm1)), ex2_approx(fmaf(fb.y, LOG2E, nm1)));
            uint32_t a2 = pack_bf16x2_f32(ex2_approx(fmaf(fc.x, LOG2E, nm0)), ex2_approx(fmaf(fc.y, LOG2E, nm0)));
            uint32_t a3 = pack_bf16x2_f32(ex2_approx(fmaf(fd.x, LOG2E, nm1)), ex2_approx(fmaf(fd.y, LOG2E, nm1)));
            #pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int vr = ks * 16 + (lane & 15);
                int vc = dp * 2 + (lane >> 4);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4_trans(b0, b1, b2, b3, cvta_smem(cur_V + vr * 128 + swz_chunk(vr, vc) * 8));
                if constexpr (!PRESCALED_V) scale_v_regs_bf16x2(b0, b1, b2, b3, v_alpha2);
                mma_m16n8k16_bf16(o_acc[dp*2+0][0], o_acc[dp*2+0][1], o_acc[dp*2+0][2], o_acc[dp*2+0][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16(o_acc[dp*2+1][0], o_acc[dp*2+1][1], o_acc[dp*2+1][2], o_acc[dp*2+1][3], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }

    __nv_bfloat16* O_base = O + tok_base * 5120 + h_q * 128;
    float local_max = 0.0f;
    if constexpr (USE_COALESCED_O) {
        local_max = store_o_coalesced_and_amax_8w(o_acc, reinterpret_cast<uint4*>(s_V) + warp * 256, O_base, lane);
    } else {
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            int col = d * 8 + t * 2;
            __nv_bfloat162 v0 = __floats2bfloat162_rn(o_acc[d][0], o_acc[d][1]);
            __nv_bfloat162 v1 = __floats2bfloat162_rn(o_acc[d][2], o_acc[d][3]);
            *reinterpret_cast<__nv_bfloat162*>(O_base + g * 5120 + col) = v0;
            *reinterpret_cast<__nv_bfloat162*>(O_base + (g + 8) * 5120 + col) = v1;
            float2 f0 = __bfloat1622float2(v0), f1 = __bfloat1622float2(v1);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    __shared__ float s_wmax[8];
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float cmax = s_wmax[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) cmax = fmaxf(cmax, s_wmax[i]);
        atomicMaxFloatPos(o_amax_bits, cmax);
    }
}

__device__ __forceinline__ void load_kv_tile_128(
    __nv_bfloat16* smem_kv,
    const __nv_bfloat16* gmem_kv_base,
    int kv_start, int tid
) {
    #pragma unroll
    for (int idx = tid; idx < 1024; idx += 128) {
        int r = idx >> 4;
        int c = idx & 15;
        int cs = swz_chunk(r, c);
        cp_async_cg_16(smem_kv + r * 128 + cs * 8,
                       gmem_kv_base + static_cast<int64_t>(kv_start + r) * 1024 + c * 8);
    }
    cp_async_commit();
}

__device__ __forceinline__ float store_o_coalesced_and_amax_4w(
    float o_acc[16][4], uint4* smem_o_warp, __nv_bfloat16* O_base, int lane
) {
    int g = lane >> 2, t = lane & 3;
    uint32_t* s_u32 = reinterpret_cast<uint32_t*>(smem_o_warp);
    float local_max = 0.0f;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        __nv_bfloat162 v0 = __floats2bfloat162_rn(o_acc[d][0], o_acc[d][1]);
        __nv_bfloat162 v1 = __floats2bfloat162_rn(o_acc[d][2], o_acc[d][3]);
        s_u32[(g * 16 + swz_chunk(g, d)) * 4 + t] = *reinterpret_cast<uint32_t*>(&v0);
        s_u32[((g + 8) * 16 + swz_chunk(g + 8, d)) * 4 + t] = *reinterpret_cast<uint32_t*>(&v1);
        float2 f0 = __bfloat1622float2(v0), f1 = __bfloat1622float2(v1);
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    __syncwarp();
    int half = lane >> 4, sublane = lane & 15;
    #pragma unroll
    for (int rp = 0; rp < 8; ++rp) {
        int r_local = rp * 2 + half;
        uint4* dst = reinterpret_cast<uint4*>(O_base + static_cast<int64_t>(r_local) * 5120);
        dst[sublane] = smem_o_warp[r_local * 16 + swz_chunk(r_local, sublane)];
    }
    return local_max;
}

// Tier A: S == 128 4-Warp 32KB (3 CTAs/SM = 12w/SM, 0 spills, ZERO scale_v_regs!)
__global__ __launch_bounds__(128, 3) void flash_gqa_4w_s128_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    const float* __restrict__ g_scalars_3,
    const LayerScalars* __restrict__ d_params,
    const __nv_bfloat16* __restrict__ mask,
    const uint32_t* __restrict__ mask_nz_flag,
    __nv_bfloat16* __restrict__ O,
    uint32_t* __restrict__ o_amax_bits,
    int B
) {
    __shared__ __nv_bfloat16 s_KV[2][64 * 128];

    int q_blk = blockIdx.x;
    int bh_q = blockIdx.y;
    int b = bh_q / 40;
    int h_q = bh_q - b * 40;
    int h_kv = h_q / 5;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2, t = lane & 3;
    int q_start = q_blk * 64 + warp * 16;
    bool has_mask = (mask_nz_flag != nullptr) && (*mask_nz_flag != 0u);

    constexpr int S = 128;
    constexpr float SCALE_F32 = 0.08838834764831845f;
    constexpr float LOG2E = 1.4426950408889634f;

    __nv_bfloat162 q_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(__fmul_rn(g_scalars_3[0], d_params->q_g_scale)));
    float eps = d_params->eps;

    int64_t tok_base = static_cast<int64_t>(b) * S + q_start;
    const __nv_bfloat16* Q_base = Q + tok_base * 5120 + h_q * 128;
    const __nv_bfloat16* K_base = K + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
    const __nv_bfloat16* V_base = V + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
    const __nv_bfloat16* M_base = has_mask ? (mask + tok_base * S) : nullptr;

    load_kv_tile_128(s_KV[0], K_base, 0, threadIdx.x);

    uint2 s_reg[16];
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    {
        uint32_t q_reg[8][4];
        load_q_norm_rope_regs_8w(
            q_reg, reinterpret_cast<uint4*>(s_KV[1]) + warp * 256,
            Q_base, q_norm_w, cos_ptr + tok_base * 128, sin_ptr + tok_base * 128,
            q_alpha2, eps, lane);
        __syncthreads();
        load_kv_tile_128(s_KV[1], K_base, 64, threadIdx.x);

        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            if (blk == 0) cp_async_wait<1>();
            else          cp_async_wait<0>();
            __syncthreads();
            __nv_bfloat16* cur_K = s_KV[blk];

            float acc[8][4];
            #pragma unroll
            for (int j = 0; j < 8; ++j) { acc[j][0]=0; acc[j][1]=0; acc[j][2]=0; acc[j][3]=0; }
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    int kr = np * 16 + (lane & 15);
                    int kc = ks * 2 + (lane >> 4);
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, cvta_smem(cur_K + kr * 128 + swz_chunk(kr, kc) * 8));
                    mma_m16n8k16_bf16(acc[np*2+0][0], acc[np*2+0][1], acc[np*2+0][2], acc[np*2+0][3],
                                      q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b2);
                    mma_m16n8k16_bf16(acc[np*2+1][0], acc[np*2+1][1], acc[np*2+1][2], acc[np*2+1][3],
                                      q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b1, b3);
                }
            }
            __syncthreads();
            load_kv_tile_128(s_KV[blk], V_base, blk * 64, threadIdx.x);

            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][0], acc[j][1]));
                float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][2], acc[j][3]));
                __nv_bfloat162 s0 = __floats2bfloat162_rn(b0.x * SCALE_F32, b0.y * SCALE_F32);
                __nv_bfloat162 s1 = __floats2bfloat162_rn(b1.x * SCALE_F32, b1.y * SCALE_F32);
                if (has_mask) {
                    int col = blk * 64 + j * 8 + t * 2;
                    s0 = __hadd2(s0, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col));
                    s1 = __hadd2(s1, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col));
                }
                s_reg[blk * 8 + j] = make_uint2(*reinterpret_cast<uint32_t*>(&s0), *reinterpret_cast<uint32_t*>(&s1));
                float2 sf0 = __bfloat1622float2(s0), sf1 = __bfloat1622float2(s1);
                m0 = fmaxf(m0, fmaxf(sf0.x, sf0.y));
                m1 = fmaxf(m1, fmaxf(sf1.x, sf1.y));
            }
        }
    }

    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
    float nm0 = -m0 * LOG2E, nm1 = -m1 * LOG2E;

    float l0 = 0.0f, l1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float2 sf0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&s_reg[j].x));
        float2 sf1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&s_reg[j].y));
        l0 += ex2_approx(fmaf(sf0.x, LOG2E, nm0)) + ex2_approx(fmaf(sf0.y, LOG2E, nm0));
        l1 += ex2_approx(fmaf(sf1.x, LOG2E, nm1)) + ex2_approx(fmaf(sf1.y, LOG2E, nm1));
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    nm0 -= lg2_approx(l0); nm1 -= lg2_approx(l1);

    float o_acc[16][4];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o_acc[d][0]=0; o_acc[d][1]=0; o_acc[d][2]=0; o_acc[d][3]=0; }

    #pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        if (blk == 0) cp_async_wait<1>();
        else          cp_async_wait<0>();
        __syncthreads();
        __nv_bfloat16* cur_V = s_KV[blk];

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint2 uL = s_reg[blk * 8 + ks * 2 + 0];
            uint2 uR = s_reg[blk * 8 + ks * 2 + 1];
            float2 fa = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uL.x));
            float2 fb = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uL.y));
            float2 fc = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uR.x));
            float2 fd = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uR.y));
            uint32_t a0 = pack_bf16x2_f32(ex2_approx(fmaf(fa.x, LOG2E, nm0)), ex2_approx(fmaf(fa.y, LOG2E, nm0)));
            uint32_t a1 = pack_bf16x2_f32(ex2_approx(fmaf(fb.x, LOG2E, nm1)), ex2_approx(fmaf(fb.y, LOG2E, nm1)));
            uint32_t a2 = pack_bf16x2_f32(ex2_approx(fmaf(fc.x, LOG2E, nm0)), ex2_approx(fmaf(fc.y, LOG2E, nm0)));
            uint32_t a3 = pack_bf16x2_f32(ex2_approx(fmaf(fd.x, LOG2E, nm1)), ex2_approx(fmaf(fd.y, LOG2E, nm1)));

            #pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int vr = ks * 16 + (lane & 15);
                int vc = dp * 2 + (lane >> 4);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4_trans(b0, b1, b2, b3, cvta_smem(cur_V + vr * 128 + swz_chunk(vr, vc) * 8));
                mma_m16n8k16_bf16(o_acc[dp*2+0][0], o_acc[dp*2+0][1], o_acc[dp*2+0][2], o_acc[dp*2+0][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16(o_acc[dp*2+1][0], o_acc[dp*2+1][1], o_acc[dp*2+1][2], o_acc[dp*2+1][3], a0, a1, a2, a3, b2, b3);
            }
        }
    }

    __syncthreads();
    __nv_bfloat16* O_base = O + tok_base * 5120 + h_q * 128;
    float local_max = store_o_coalesced_and_amax_4w(o_acc, reinterpret_cast<uint4*>(s_KV[0]) + warp * 256, O_base, lane);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    __shared__ float s_wmax[4];
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float cmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        atomicMaxFloatPos(o_amax_bits, cmax);
    }
}

// Tier B: 4-Warp Persistent L2 s_cache (S in {256, 512, 1024, 2048})
// 32KB SMEM -> 3 CTAs/SM = 12 warps/SM, 0 spills, ZERO scale_v_regs, coalesced 128b O!
__global__ __launch_bounds__(128, 3) void flash_gqa_4w_scache_32kb_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    const float* __restrict__ g_scalars_3,
    const LayerScalars* __restrict__ d_params,
    const __nv_bfloat16* __restrict__ mask,
    const uint32_t* __restrict__ mask_nz_flag,
    __nv_bfloat16* __restrict__ O,
    uint32_t* __restrict__ o_amax_bits,
    uint2* __restrict__ s_cache_u2,
    int B, int S
) {
    __shared__ __nv_bfloat16 s_KV[2][64 * 128];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2, t = lane & 3;
    bool has_mask = (mask_nz_flag != nullptr) && (*mask_nz_flag != 0u);

    __nv_bfloat162 q_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(__fmul_rn(g_scalars_3[0], d_params->q_g_scale)));
    float eps = d_params->eps;

    int num_q_blks = S >> 6;
    int total_tiles = B * 40 * num_q_blks;
    int num_kv_blks = S >> 6;

    int64_t warp_s_stride = static_cast<int64_t>(S >> 3) * 32;
    uint2* my_S = s_cache_u2 + (static_cast<int64_t>(blockIdx.x) * 4 + warp) * warp_s_stride;

    constexpr float SCALE_F32 = 0.08838834764831845f;
    constexpr float LOG2E = 1.4426950408889634f;
    float cta_max_all = 0.0f;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bh_q = tile_id / num_q_blks;
        int q_blk = tile_id - bh_q * num_q_blks;
        int b = bh_q / 40;
        int h_q = bh_q - b * 40;
        int h_kv = h_q / 5;
        int q_start = q_blk * 64 + warp * 16;

        int64_t tok_base = static_cast<int64_t>(b) * S + q_start;
        const __nv_bfloat16* Q_base = Q + tok_base * 5120 + h_q * 128;
        const __nv_bfloat16* K_base = K + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
        const __nv_bfloat16* V_base = V + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
        const __nv_bfloat16* M_base = has_mask ? (mask + tok_base * S) : nullptr;

        float m0 = -FLT_MAX, m1 = -FLT_MAX;
        float l0 = 0.0f, l1 = 0.0f;

        {
            load_kv_tile_128(s_KV[0], K_base, 0, threadIdx.x);
            uint32_t q_reg[8][4];
            load_q_norm_rope_regs_8w(
                q_reg, reinterpret_cast<uint4*>(s_KV[1]) + warp * 256,
                Q_base, q_norm_w, cos_ptr + tok_base * 128, sin_ptr + tok_base * 128,
                q_alpha2, eps, lane);
            __syncthreads();
            if (num_kv_blks > 1) load_kv_tile_128(s_KV[1], K_base, 64, threadIdx.x);

            for (int blk = 0; blk < num_kv_blks; ++blk) {
                if (blk + 1 < num_kv_blks) cp_async_wait<1>();
                else                       cp_async_wait<0>();
                __syncthreads();

                __nv_bfloat16* cur_K = s_KV[blk & 1];
                float acc[8][4];
                #pragma unroll
                for (int j = 0; j < 8; ++j) { acc[j][0]=0; acc[j][1]=0; acc[j][2]=0; acc[j][3]=0; }
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    #pragma unroll
                    for (int np = 0; np < 4; ++np) {
                        int kr = np * 16 + (lane & 15);
                        int kc = ks * 2 + (lane >> 4);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, cvta_smem(cur_K + kr * 128 + swz_chunk(kr, kc) * 8));
                        mma_m16n8k16_bf16(acc[np*2+0][0], acc[np*2+0][1], acc[np*2+0][2], acc[np*2+0][3],
                                          q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b2);
                        mma_m16n8k16_bf16(acc[np*2+1][0], acc[np*2+1][1], acc[np*2+1][2], acc[np*2+1][3],
                                          q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b1, b3);
                    }
                }
                __syncthreads();
                if (blk + 2 < num_kv_blks) {
                    load_kv_tile_128(s_KV[blk & 1], K_base, (blk + 2) * 64, threadIdx.x);
                } else if (blk == num_kv_blks - 2) {
                    load_kv_tile_128(s_KV[blk & 1], V_base, 0, threadIdx.x);
                }

                float tm0 = m0, tm1 = m1;
                uint2 s_blk[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][0], acc[j][1]));
                    float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][2], acc[j][3]));
                    __nv_bfloat162 s0 = __floats2bfloat162_rn(b0.x * SCALE_F32, b0.y * SCALE_F32);
                    __nv_bfloat162 s1 = __floats2bfloat162_rn(b1.x * SCALE_F32, b1.y * SCALE_F32);
                    if (has_mask) {
                        int col = blk * 64 + j * 8 + t * 2;
                        s0 = __hadd2(s0, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col));
                        s1 = __hadd2(s1, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col));
                    }
                    uint2 su = make_uint2(*reinterpret_cast<uint32_t*>(&s0), *reinterpret_cast<uint32_t*>(&s1));
                    s_blk[j] = su;
                    my_S[static_cast<int64_t>(blk * 8 + j) * 32 + lane] = su;
                    float2 sf0 = __bfloat1622float2(s0), sf1 = __bfloat1622float2(s1);
                    tm0 = fmaxf(tm0, fmaxf(sf0.x, sf0.y));
                    tm1 = fmaxf(tm1, fmaxf(sf1.x, sf1.y));
                }
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

                if (blk > 0) {
                    l0 *= ex2_approx((m0 - tm0) * LOG2E);
                    l1 *= ex2_approx((m1 - tm1) * LOG2E);
                }
                m0 = tm0; m1 = tm1;
                float nm0 = -m0 * LOG2E, nm1 = -m1 * LOG2E;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_blk[j].x));
                    float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_blk[j].y));
                    l0 += ex2_approx(fmaf(sf0.x, LOG2E, nm0)) + ex2_approx(fmaf(sf0.y, LOG2E, nm0));
                    l1 += ex2_approx(fmaf(sf1.x, LOG2E, nm1)) + ex2_approx(fmaf(sf1.y, LOG2E, nm1));
                }
            }
        }

        int v0_buf = (num_kv_blks >= 2) ? ((num_kv_blks - 2) & 1) : 0;
        int v1_buf = v0_buf ^ 1;
        if (num_kv_blks == 1) load_kv_tile_128(s_KV[v0_buf], V_base, 0, threadIdx.x);
        else                  load_kv_tile_128(s_KV[v1_buf], V_base, 64, threadIdx.x);

        l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        float nm0 = -fmaf(m0, LOG2E, lg2_approx(l0)), nm1 = -fmaf(m1, LOG2E, lg2_approx(l1));

        {
            float o_acc[16][4];
            #pragma unroll
            for (int d = 0; d < 16; ++d) { o_acc[d][0]=0; o_acc[d][1]=0; o_acc[d][2]=0; o_acc[d][3]=0; }
            for (int blk = 0; blk < num_kv_blks; ++blk) {
                if (blk + 1 < num_kv_blks) cp_async_wait<1>();
                else                       cp_async_wait<0>();
                __syncthreads();

                int cur_buf = (v0_buf + blk) & 1;
                __nv_bfloat16* cur_V = s_KV[cur_buf];

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint2 uL = my_S[static_cast<int64_t>(blk * 8 + ks * 2 + 0) * 32 + lane];
                    uint2 uR = my_S[static_cast<int64_t>(blk * 8 + ks * 2 + 1) * 32 + lane];
                    float2 fa = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uL.x));
                    float2 fb = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uL.y));
                    float2 fc = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uR.x));
                    float2 fd = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uR.y));
                    uint32_t a0 = pack_bf16x2_f32(ex2_approx(fmaf(fa.x, LOG2E, nm0)), ex2_approx(fmaf(fa.y, LOG2E, nm0)));
                    uint32_t a1 = pack_bf16x2_f32(ex2_approx(fmaf(fb.x, LOG2E, nm1)), ex2_approx(fmaf(fb.y, LOG2E, nm1)));
                    uint32_t a2 = pack_bf16x2_f32(ex2_approx(fmaf(fc.x, LOG2E, nm0)), ex2_approx(fmaf(fc.y, LOG2E, nm0)));
                    uint32_t a3 = pack_bf16x2_f32(ex2_approx(fmaf(fd.x, LOG2E, nm1)), ex2_approx(fmaf(fd.y, LOG2E, nm1)));

                    #pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        int vr = ks * 16 + (lane & 15);
                        int vc = dp * 2 + (lane >> 4);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4_trans(b0, b1, b2, b3, cvta_smem(cur_V + vr * 128 + swz_chunk(vr, vc) * 8));
                        mma_m16n8k16_bf16(o_acc[dp*2+0][0], o_acc[dp*2+0][1], o_acc[dp*2+0][2], o_acc[dp*2+0][3], a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_bf16(o_acc[dp*2+1][0], o_acc[dp*2+1][1], o_acc[dp*2+1][2], o_acc[dp*2+1][3], a0, a1, a2, a3, b2, b3);
                    }
                }
                __syncthreads();
                if (blk + 2 < num_kv_blks) {
                    load_kv_tile_128(s_KV[cur_buf], V_base, (blk + 2) * 64, threadIdx.x);
                }
            }

            __nv_bfloat16* O_base = O + tok_base * 5120 + h_q * 128;
            float lm = store_o_coalesced_and_amax_4w(o_acc, reinterpret_cast<uint4*>(s_KV[0]) + warp * 256, O_base, lane);
            cta_max_all = fmaxf(cta_max_all, lm);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) cta_max_all = fmaxf(cta_max_all, __shfl_down_sync(0xffffffffu, cta_max_all, off));
    __shared__ float s_wmax[4];
    if (lane == 0) s_wmax[warp] = cta_max_all;
    __syncthreads();
    if (threadIdx.x == 0) {
        float cmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        atomicMaxFloatPos(o_amax_bits, cmax);
    }
}

// Tier C: 4-Warp 2-Pass Recompute (S >= 4096) — 32KB SMEM, 3 CTAs/SM = 12w/SM, 0 spills, ZERO scale_v_regs!
__global__ __launch_bounds__(128, 3) void flash_gqa_4w_2pass_32kb_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    const float* __restrict__ g_scalars_3,
    const LayerScalars* __restrict__ d_params,
    const __nv_bfloat16* __restrict__ mask,
    const uint32_t* __restrict__ mask_nz_flag,
    __nv_bfloat16* __restrict__ O,
    uint32_t* __restrict__ o_amax_bits,
    int B, int S
) {
    __shared__ __nv_bfloat16 s_KV[2][64 * 128];

    int q_blk = blockIdx.x;
    int bh_q = blockIdx.y;
    int b = bh_q / 40;
    int h_q = bh_q - b * 40;
    int h_kv = h_q / 5;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2, t = lane & 3;
    int q_start = q_blk * 64 + warp * 16;
    bool has_mask = (mask_nz_flag != nullptr) && (*mask_nz_flag != 0u);

    __nv_bfloat162 q_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(__fmul_rn(g_scalars_3[0], d_params->q_g_scale)));
    float eps = d_params->eps;

    int64_t tok_base = static_cast<int64_t>(b) * S + q_start;
    const __nv_bfloat16* Q_base = Q + tok_base * 5120 + h_q * 128;
    const __nv_bfloat16* K_base = K + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
    const __nv_bfloat16* V_base = V + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
    const __nv_bfloat16* M_base = has_mask ? (mask + tok_base * S) : nullptr;

    load_kv_tile_128(s_KV[0], K_base, 0, threadIdx.x);

    uint32_t q_reg[8][4];
    load_q_norm_rope_regs_8w(
        q_reg, reinterpret_cast<uint4*>(s_KV[1]) + warp * 256,
        Q_base, q_norm_w, cos_ptr + tok_base * 128, sin_ptr + tok_base * 128,
        q_alpha2, eps, lane);
    __syncthreads();

    int num_kv_blks = S >> 6;
    load_kv_tile_128(s_KV[1], K_base, 64, threadIdx.x);

    constexpr float SCALE_F32 = 0.08838834764831845f;
    constexpr float LOG2E = 1.4426950408889634f;

    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    for (int blk = 0; blk < num_kv_blks; ++blk) {
        if (blk + 1 < num_kv_blks) cp_async_wait<1>();
        else                       cp_async_wait<0>();
        __syncthreads();
        __nv_bfloat16* cur_K = s_KV[blk & 1];

        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { acc[j][0]=0; acc[j][1]=0; acc[j][2]=0; acc[j][3]=0; }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                int kr = np * 16 + (lane & 15);
                int kc = ks * 2 + (lane >> 4);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, cvta_smem(cur_K + kr * 128 + swz_chunk(kr, kc) * 8));
                mma_m16n8k16_bf16(acc[np*2+0][0], acc[np*2+0][1], acc[np*2+0][2], acc[np*2+0][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b2);
                mma_m16n8k16_bf16(acc[np*2+1][0], acc[np*2+1][1], acc[np*2+1][2], acc[np*2+1][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b1, b3);
            }
        }
        __syncthreads();
        if (blk + 2 < num_kv_blks) load_kv_tile_128(s_KV[blk & 1], K_base, (blk + 2) * 64, threadIdx.x);

        float tm0 = m0, tm1 = m1;
        uint2 s_blk[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][0], acc[j][1]));
            float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][2], acc[j][3]));
            __nv_bfloat162 s0 = __floats2bfloat162_rn(b0.x * SCALE_F32, b0.y * SCALE_F32);
            __nv_bfloat162 s1 = __floats2bfloat162_rn(b1.x * SCALE_F32, b1.y * SCALE_F32);
            if (has_mask) {
                int col = blk * 64 + j * 8 + t * 2;
                s0 = __hadd2(s0, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col));
                s1 = __hadd2(s1, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col));
            }
            s_blk[j] = make_uint2(*reinterpret_cast<uint32_t*>(&s0), *reinterpret_cast<uint32_t*>(&s1));
            float2 sf0 = __bfloat1622float2(s0), sf1 = __bfloat1622float2(s1);
            tm0 = fmaxf(tm0, fmaxf(sf0.x, sf0.y));
            tm1 = fmaxf(tm1, fmaxf(sf1.x, sf1.y));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1)); tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1)); tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        if (blk > 0) { l0 *= ex2_approx((m0 - tm0) * LOG2E); l1 *= ex2_approx((m1 - tm1) * LOG2E); }
        m0 = tm0; m1 = tm1;
        float nm0 = -m0 * LOG2E, nm1 = -m1 * LOG2E;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_blk[j].x));
            float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_blk[j].y));
            l0 += ex2_approx(fmaf(sf0.x, LOG2E, nm0)) + ex2_approx(fmaf(sf0.y, LOG2E, nm0));
            l1 += ex2_approx(fmaf(sf1.x, LOG2E, nm1)) + ex2_approx(fmaf(sf1.y, LOG2E, nm1));
        }
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float nm0 = -fmaf(m0, LOG2E, lg2_approx(l0)), nm1 = -fmaf(m1, LOG2E, lg2_approx(l1));

    float o_acc[16][4];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o_acc[d][0]=0; o_acc[d][1]=0; o_acc[d][2]=0; o_acc[d][3]=0; }

    load_kv_tile_128(s_KV[0], K_base, 0, threadIdx.x);
    load_kv_tile_128(s_KV[1], V_base, 0, threadIdx.x);

    for (int blk = 0; blk < num_kv_blks; ++blk) {
        cp_async_wait<1>();
        __syncthreads();

        float acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) { acc[j][0]=0; acc[j][1]=0; acc[j][2]=0; acc[j][3]=0; }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                int kr = np * 16 + (lane & 15);
                int kc = ks * 2 + (lane >> 4);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, cvta_smem(s_KV[0] + kr * 128 + swz_chunk(kr, kc) * 8));
                mma_m16n8k16_bf16(acc[np*2+0][0], acc[np*2+0][1], acc[np*2+0][2], acc[np*2+0][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b2);
                mma_m16n8k16_bf16(acc[np*2+1][0], acc[np*2+1][1], acc[np*2+1][2], acc[np*2+1][3],
                                  q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b1, b3);
            }
        }
        cp_async_wait<0>();
        __syncthreads();
        if (blk + 1 < num_kv_blks) {
            load_kv_tile_128(s_KV[0], K_base, (blk + 1) * 64, threadIdx.x);
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float2 b00 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+0][0], acc[ks*2+0][1]));
            float2 b10 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+0][2], acc[ks*2+0][3]));
            float2 b08 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+1][0], acc[ks*2+1][1]));
            float2 b18 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+1][2], acc[ks*2+1][3]));
            __nv_bfloat162 s00 = __floats2bfloat162_rn(b00.x * SCALE_F32, b00.y * SCALE_F32);
            __nv_bfloat162 s10 = __floats2bfloat162_rn(b10.x * SCALE_F32, b10.y * SCALE_F32);
            __nv_bfloat162 s08 = __floats2bfloat162_rn(b08.x * SCALE_F32, b08.y * SCALE_F32);
            __nv_bfloat162 s18 = __floats2bfloat162_rn(b18.x * SCALE_F32, b18.y * SCALE_F32);
            if (has_mask) {
                int col0 = blk * 64 + ks * 16 + t * 2, col8 = col0 + 8;
                s00 = __hadd2(s00, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col0));
                s10 = __hadd2(s10, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col0));
                s08 = __hadd2(s08, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col8));
                s18 = __hadd2(s18, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col8));
            }
            float2 fa = __bfloat1622float2(s00), fb = __bfloat1622float2(s10);
            float2 fc = __bfloat1622float2(s08), fd = __bfloat1622float2(s18);
            uint32_t a0 = pack_bf16x2_f32(ex2_approx(fmaf(fa.x, LOG2E, nm0)), ex2_approx(fmaf(fa.y, LOG2E, nm0)));
            uint32_t a1 = pack_bf16x2_f32(ex2_approx(fmaf(fb.x, LOG2E, nm1)), ex2_approx(fmaf(fb.y, LOG2E, nm1)));
            uint32_t a2 = pack_bf16x2_f32(ex2_approx(fmaf(fc.x, LOG2E, nm0)), ex2_approx(fmaf(fc.y, LOG2E, nm0)));
            uint32_t a3 = pack_bf16x2_f32(ex2_approx(fmaf(fd.x, LOG2E, nm1)), ex2_approx(fmaf(fd.y, LOG2E, nm1)));
            #pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                int vr = ks * 16 + (lane & 15);
                int vc = dp * 2 + (lane >> 4);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4_trans(b0, b1, b2, b3, cvta_smem(s_KV[1] + vr * 128 + swz_chunk(vr, vc) * 8));
                mma_m16n8k16_bf16(o_acc[dp*2+0][0], o_acc[dp*2+0][1], o_acc[dp*2+0][2], o_acc[dp*2+0][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16(o_acc[dp*2+1][0], o_acc[dp*2+1][1], o_acc[dp*2+1][2], o_acc[dp*2+1][3], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
        if (blk + 1 < num_kv_blks) {
            load_kv_tile_128(s_KV[1], V_base, (blk + 1) * 64, threadIdx.x);
        }
    }

    __nv_bfloat16* O_base = O + tok_base * 5120 + h_q * 128;
    float local_max = store_o_coalesced_and_amax_4w(o_acc, reinterpret_cast<uint4*>(s_KV[0]) + warp * 256, O_base, lane);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    __shared__ float s_wmax[4];
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float cmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        atomicMaxFloatPos(o_amax_bits, cmax);
    }
}



__device__ __forceinline__ void quantize_smem_64x128_to_nvfp4_128t(
    const uint4* s_o_u4,
    uint4* out_fp4_u4,
    uint8_t* out_scale_swizzled,
    int m_base, int h_q, int half64,
    float global_encode_scale, float global_decode_scale,
    int tid
) {
    int r_lo_half = tid >> 3;   // 0..15
    int b_col = tid & 7;        // 0..7
    int rb = m_base >> 7;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int r_lo = r_lo_half + p * 16;
        uint32_t sf4_2[2];
        #pragma unroll
        for (int rg = 0; rg < 2; ++rg) {
            int r_local = r_lo + rg * 32;
            uint4 x0 = s_o_u4[r_local * 16 + swz_chunk(r_local, b_col * 2 + 0)];
            uint4 x1 = s_o_u4[r_local * 16 + swz_chunk(r_local, b_col * 2 + 1)];

            float vf[16];
            float bmax = 0.0f;
            const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(xb0[i]);
                vf[2 * i] = f0.x; vf[2 * i + 1] = f0.y;
                bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f1 = __bfloat1622float2(xb1[i]);
                vf[8 + 2 * i] = f1.x; vf[8 + 2 * i + 1] = f1.y;
                bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            }
            float ds = __fmul_rn(__fmul_rn(bmax, 1.0f / 6.0f), global_encode_scale);
            uint8_t sf = static_cast<uint8_t>(f32x2_to_e4m3x2_rtne(ds, 0.0f) & 0xFFu);
            uint2 pk = quantize_16_f32_to_fp4(vf, e4m3fn_to_f32(sf), global_decode_scale);

            uint32_t px_hi = __shfl_down_sync(0xffffffffu, pk.x, 1);
            uint32_t py_hi = __shfl_down_sync(0xffffffffu, pk.y, 1);
            if ((b_col & 1) == 0) {
                int m = m_base + r_local;
                out_fp4_u4[static_cast<int64_t>(m) * 160 + h_q * 4 + (b_col >> 1)] =
                    make_uint4(pk.x, pk.y, px_hi, py_hi);
            }
            uint32_t s0 = static_cast<uint32_t>(sf);
            uint32_t s1 = __shfl_down_sync(0xffffffffu, s0, 1);
            uint32_t s2 = __shfl_down_sync(0xffffffffu, s0, 2);
            uint32_t s3 = __shfl_down_sync(0xffffffffu, s0, 3);
            sf4_2[rg] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        if ((b_col & 3) == 0) {
            int cb = h_q * 2 + (b_col >> 2);
            int64_t swizzle_byte_idx = (static_cast<int64_t>(rb) * 80 + cb) * 512 + r_lo * 16 + half64 * 8;
            *reinterpret_cast<uint2*>(out_scale_swizzled + swizzle_byte_idx) = make_uint2(sf4_2[0], sf4_2[1]);
        }
    }
}

__device__ __forceinline__ void quantize_gmem_64x128_to_nvfp4_128t(
    const __nv_bfloat16* O,
    uint4* out_fp4_u4,
    uint8_t* out_scale_swizzled,
    int m_base, int h_q, int half64,
    float global_encode_scale, float global_decode_scale,
    int tid
) {
    int r_lo_half = tid >> 3;
    int b_col = tid & 7;
    int rb = m_base >> 7;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int r_lo = r_lo_half + p * 16;
        uint32_t sf4_2[2];
        #pragma unroll
        for (int rg = 0; rg < 2; ++rg) {
            int r_local = r_lo + rg * 32;
            int m = m_base + r_local;
            const uint4* row_ptr = reinterpret_cast<const uint4*>(O + static_cast<int64_t>(m) * 5120 + h_q * 128);
            uint4 x0 = ld_global_cs_u4(row_ptr + b_col * 2 + 0);
            uint4 x1 = ld_global_cs_u4(row_ptr + b_col * 2 + 1);

            float vf[16];
            float bmax = 0.0f;
            const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(xb0[i]);
                vf[2 * i] = f0.x; vf[2 * i + 1] = f0.y;
                bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f1 = __bfloat1622float2(xb1[i]);
                vf[8 + 2 * i] = f1.x; vf[8 + 2 * i + 1] = f1.y;
                bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            }
            float ds = __fmul_rn(__fmul_rn(bmax, 1.0f / 6.0f), global_encode_scale);
            uint8_t sf = static_cast<uint8_t>(f32x2_to_e4m3x2_rtne(ds, 0.0f) & 0xFFu);
            uint2 pk = quantize_16_f32_to_fp4(vf, e4m3fn_to_f32(sf), global_decode_scale);

            uint32_t px_hi = __shfl_down_sync(0xffffffffu, pk.x, 1);
            uint32_t py_hi = __shfl_down_sync(0xffffffffu, pk.y, 1);
            if ((b_col & 1) == 0) {
                out_fp4_u4[static_cast<int64_t>(m) * 160 + h_q * 4 + (b_col >> 1)] =
                    make_uint4(pk.x, pk.y, px_hi, py_hi);
            }
            uint32_t s0 = static_cast<uint32_t>(sf);
            uint32_t s1 = __shfl_down_sync(0xffffffffu, s0, 1);
            uint32_t s2 = __shfl_down_sync(0xffffffffu, s0, 2);
            uint32_t s3 = __shfl_down_sync(0xffffffffu, s0, 3);
            sf4_2[rg] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
        if ((b_col & 3) == 0) {
            int cb = h_q * 2 + (b_col >> 2);
            int64_t swizzle_byte_idx = (static_cast<int64_t>(rb) * 80 + cb) * 512 + r_lo * 16 + half64 * 8;
            *reinterpret_cast<uint2*>(out_scale_swizzled + swizzle_byte_idx) = make_uint2(sf4_2[0], sf4_2[1]);
        }
    }
}


// Mode 3: 4-Warp 32KB 3-CTA/SM Persistent FlashGQA + SMEM/L2-Reverse Fused NVFP4 Epilogue (M >= 2048, S <= 2048)
__global__ __launch_bounds__(128, 3) void flash_gqa_4w_scache_32kb_fused_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    const float* __restrict__ g_scalars_3,
    const LayerScalars* __restrict__ d_params,
    const __nv_bfloat16* __restrict__ mask,
    const uint32_t* __restrict__ mask_nz_flag,
    __nv_bfloat16* __restrict__ O,
    uint4* __restrict__ out_fp4_u4,
    uint8_t* __restrict__ out_scale_swizzled,
    float* __restrict__ out_o_alpha,
    uint32_t* __restrict__ o_amax_bits,
    uint32_t* __restrict__ grid_barrier_cnt,
    uint2* __restrict__ s_cache_u2,
    int B, int S
) {
    __shared__ __nv_bfloat16 s_KV[2][64 * 128];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2, t = lane & 3;
    bool has_mask = (mask_nz_flag != nullptr) && (*mask_nz_flag != 0u);

    __nv_bfloat162 q_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(__fmul_rn(g_scalars_3[0], d_params->q_g_scale)));
    float eps = d_params->eps;

    int num_q_blks = S >> 6;
    int total_tiles = B * 40 * num_q_blks;
    int num_kv_blks = S >> 6;

    int64_t warp_s_stride = static_cast<int64_t>(S >> 3) * 32;
    uint2* my_S = s_cache_u2 + (static_cast<int64_t>(blockIdx.x) * 4 + warp) * warp_s_stride;

    constexpr float SCALE_F32 = 0.08838834764831845f;
    constexpr float LOG2E = 1.4426950408889634f;
    float cta_max_all = 0.0f;
    int last_tile_id = -1;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bh_q = tile_id / num_q_blks;
        int q_blk = tile_id - bh_q * num_q_blks;
        int b = bh_q / 40;
        int h_q = bh_q - b * 40;
        int h_kv = h_q / 5;
        int q_start = q_blk * 64 + warp * 16;

        int64_t tok_base = static_cast<int64_t>(b) * S + q_start;
        const __nv_bfloat16* Q_base = Q + tok_base * 5120 + h_q * 128;
        const __nv_bfloat16* K_base = K + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
        const __nv_bfloat16* V_base = V + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
        const __nv_bfloat16* M_base = has_mask ? (mask + tok_base * S) : nullptr;

        float m0 = -FLT_MAX, m1 = -FLT_MAX;
        float l0 = 0.0f, l1 = 0.0f;

        {
            load_kv_tile_128(s_KV[0], K_base, 0, threadIdx.x);
            uint32_t q_reg[8][4];
            load_q_norm_rope_regs_8w(
                q_reg, reinterpret_cast<uint4*>(s_KV[1]) + warp * 256,
                Q_base, q_norm_w, cos_ptr + tok_base * 128, sin_ptr + tok_base * 128,
                q_alpha2, eps, lane);
            __syncthreads();
            if (num_kv_blks > 1) load_kv_tile_128(s_KV[1], K_base, 64, threadIdx.x);

            for (int blk = 0; blk < num_kv_blks; ++blk) {
                if (blk + 1 < num_kv_blks) cp_async_wait<1>();
                else                       cp_async_wait<0>();
                __syncthreads();

                __nv_bfloat16* cur_K = s_KV[blk & 1];
                float acc[8][4];
                #pragma unroll
                for (int j = 0; j < 8; ++j) { acc[j][0]=0; acc[j][1]=0; acc[j][2]=0; acc[j][3]=0; }
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    #pragma unroll
                    for (int np = 0; np < 4; ++np) {
                        int kr = np * 16 + (lane & 15);
                        int kc = ks * 2 + (lane >> 4);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, cvta_smem(cur_K + kr * 128 + swz_chunk(kr, kc) * 8));
                        mma_m16n8k16_bf16(acc[np*2+0][0], acc[np*2+0][1], acc[np*2+0][2], acc[np*2+0][3],
                                          q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b2);
                        mma_m16n8k16_bf16(acc[np*2+1][0], acc[np*2+1][1], acc[np*2+1][2], acc[np*2+1][3],
                                          q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b1, b3);
                    }
                }
                __syncthreads();
                if (blk + 2 < num_kv_blks) {
                    load_kv_tile_128(s_KV[blk & 1], K_base, (blk + 2) * 64, threadIdx.x);
                } else if (blk == num_kv_blks - 2) {
                    load_kv_tile_128(s_KV[blk & 1], V_base, 0, threadIdx.x);
                }

                float tm0 = m0, tm1 = m1;
                uint2 s_blk[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][0], acc[j][1]));
                    float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][2], acc[j][3]));
                    __nv_bfloat162 s0 = __floats2bfloat162_rn(b0.x * SCALE_F32, b0.y * SCALE_F32);
                    __nv_bfloat162 s1 = __floats2bfloat162_rn(b1.x * SCALE_F32, b1.y * SCALE_F32);
                    if (has_mask) {
                        int col = blk * 64 + j * 8 + t * 2;
                        s0 = __hadd2(s0, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col));
                        s1 = __hadd2(s1, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col));
                    }
                    uint2 su = make_uint2(*reinterpret_cast<uint32_t*>(&s0), *reinterpret_cast<uint32_t*>(&s1));
                    s_blk[j] = su;
                    my_S[static_cast<int64_t>(blk * 8 + j) * 32 + lane] = su;
                    float2 sf0 = __bfloat1622float2(s0), sf1 = __bfloat1622float2(s1);
                    tm0 = fmaxf(tm0, fmaxf(sf0.x, sf0.y));
                    tm1 = fmaxf(tm1, fmaxf(sf1.x, sf1.y));
                }
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

                if (blk > 0) {
                    l0 *= ex2_approx((m0 - tm0) * LOG2E);
                    l1 *= ex2_approx((m1 - tm1) * LOG2E);
                }
                m0 = tm0; m1 = tm1;
                float nm0 = -m0 * LOG2E, nm1 = -m1 * LOG2E;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_blk[j].x));
                    float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_blk[j].y));
                    l0 += ex2_approx(fmaf(sf0.x, LOG2E, nm0)) + ex2_approx(fmaf(sf0.y, LOG2E, nm0));
                    l1 += ex2_approx(fmaf(sf1.x, LOG2E, nm1)) + ex2_approx(fmaf(sf1.y, LOG2E, nm1));
                }
            }
        }

        int v0_buf = (num_kv_blks >= 2) ? ((num_kv_blks - 2) & 1) : 0;
        int v1_buf = v0_buf ^ 1;
        if (num_kv_blks == 1) load_kv_tile_128(s_KV[v0_buf], V_base, 0, threadIdx.x);
        else                  load_kv_tile_128(s_KV[v1_buf], V_base, 64, threadIdx.x);

        l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        float nm0 = -fmaf(m0, LOG2E, lg2_approx(l0));
        float nm1 = -fmaf(m1, LOG2E, lg2_approx(l1));

        {
            float o_acc[16][4];
            #pragma unroll
            for (int d = 0; d < 16; ++d) { o_acc[d][0]=0; o_acc[d][1]=0; o_acc[d][2]=0; o_acc[d][3]=0; }
            for (int blk = 0; blk < num_kv_blks; ++blk) {
                if (blk + 1 < num_kv_blks) cp_async_wait<1>();
                else                       cp_async_wait<0>();
                __syncthreads();

                int cur_buf = (v0_buf + blk) & 1;
                __nv_bfloat16* cur_V = s_KV[cur_buf];

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint2 uL = my_S[static_cast<int64_t>(blk * 8 + ks * 2 + 0) * 32 + lane];
                    uint2 uR = my_S[static_cast<int64_t>(blk * 8 + ks * 2 + 1) * 32 + lane];
                    float2 fa = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uL.x));
                    float2 fb = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uL.y));
                    float2 fc = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uR.x));
                    float2 fd = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&uR.y));
                    uint32_t a0 = pack_bf16x2_f32(ex2_approx(fmaf(fa.x, LOG2E, nm0)), ex2_approx(fmaf(fa.y, LOG2E, nm0)));
                    uint32_t a1 = pack_bf16x2_f32(ex2_approx(fmaf(fb.x, LOG2E, nm1)), ex2_approx(fmaf(fb.y, LOG2E, nm1)));
                    uint32_t a2 = pack_bf16x2_f32(ex2_approx(fmaf(fc.x, LOG2E, nm0)), ex2_approx(fmaf(fc.y, LOG2E, nm0)));
                    uint32_t a3 = pack_bf16x2_f32(ex2_approx(fmaf(fd.x, LOG2E, nm1)), ex2_approx(fmaf(fd.y, LOG2E, nm1)));

                    #pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        int vr = ks * 16 + (lane & 15);
                        int vc = dp * 2 + (lane >> 4);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4_trans(b0, b1, b2, b3, cvta_smem(cur_V + vr * 128 + swz_chunk(vr, vc) * 8));
                        mma_m16n8k16_bf16(o_acc[dp*2+0][0], o_acc[dp*2+0][1], o_acc[dp*2+0][2], o_acc[dp*2+0][3], a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_bf16(o_acc[dp*2+1][0], o_acc[dp*2+1][1], o_acc[dp*2+1][2], o_acc[dp*2+1][3], a0, a1, a2, a3, b2, b3);
                    }
                }
                __syncthreads();
                if (blk + 2 < num_kv_blks) {
                    load_kv_tile_128(s_KV[cur_buf], V_base, (blk + 2) * 64, threadIdx.x);
                }
            }

            if (tile_id + static_cast<int>(gridDim.x) >= total_tiles) {
                float lm = stage_o_to_smem_and_amax_8w(o_acc, reinterpret_cast<uint4*>(s_KV[0]) + warp * 256, lane);
                cta_max_all = fmaxf(cta_max_all, lm);
                last_tile_id = tile_id;
            } else {
                __nv_bfloat16* O_base = O + tok_base * 5120 + h_q * 128;
                float lm = store_o_coalesced_and_amax_4w(o_acc, reinterpret_cast<uint4*>(s_KV[0]) + warp * 256, O_base, lane);
                cta_max_all = fmaxf(cta_max_all, lm);
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) cta_max_all = fmaxf(cta_max_all, __shfl_down_sync(0xffffffffu, cta_max_all, off));
    __shared__ float s_wmax[4];
    if (lane == 0) s_wmax[warp] = cta_max_all;
    __syncthreads();

    if (threadIdx.x == 0) {
        float cmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        atomicMaxFloatPos(o_amax_bits, cmax);
        __threadfence();
        uint32_t arrived = atomicAdd(grid_barrier_cnt, 1u) + 1u;
        uint32_t target = static_cast<uint32_t>(gridDim.x);
        if (arrived < target) {
            uint32_t cur;
            do {
                asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(cur) : "l"(grid_barrier_cnt));
            } while (cur < target);
        }
    }
    __syncthreads();

    float global_amax = __uint_as_float(*o_amax_bits);
    float global_encode_scale = fminf(__fdiv_rn(2688.0f, global_amax), FLT_MAX);
    if (global_encode_scale == 0.0f) global_encode_scale = 1.0f;
    float global_decode_scale = __fdiv_rn(1.0f, global_encode_scale);

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *out_o_alpha = __bfloat162float(__float2bfloat16_rn(__fmul_rn(global_decode_scale, d_params->o_g_scale)));
        if (mask_nz_flag != nullptr) const_cast<uint32_t*>(mask_nz_flag)[0] = 0u;
    }

    if (last_tile_id >= 0) {
        int bh_q = last_tile_id / num_q_blks;
        int q_blk = last_tile_id - bh_q * num_q_blks;
        int b = bh_q / 40;
        int h_q = bh_q - b * 40;
        quantize_smem_64x128_to_nvfp4_128t(
            reinterpret_cast<const uint4*>(s_KV[0]), out_fp4_u4, out_scale_swizzled,
            b * S + q_blk * 64, h_q, q_blk & 1, global_encode_scale, global_decode_scale, threadIdx.x);
    }

    int num_gmem_tiles = total_tiles - static_cast<int>(gridDim.x);
    for (int tile_id = num_gmem_tiles - 1 - static_cast<int>(blockIdx.x); tile_id >= 0; tile_id -= static_cast<int>(gridDim.x)) {
        int bh_q = tile_id / num_q_blks;
        int q_blk = tile_id - bh_q * num_q_blks;
        int b = bh_q / 40;
        int h_q = bh_q - b * 40;
        quantize_gmem_64x128_to_nvfp4_128t(
            O, out_fp4_u4, out_scale_swizzled,
            b * S + q_blk * 64, h_q, q_blk & 1, global_encode_scale, global_decode_scale, threadIdx.x);
    }
}


// Mode 4: 4-Warp 32KB 3-CTA/SM Persistent 2-Pass Recompute FlashGQA + SMEM/L2-Reverse Fused NVFP4 Epilogue (S >= 4096)
__global__ __launch_bounds__(128, 3) void flash_gqa_4w_2pass_32kb_fused_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ cos_ptr,
    const __nv_bfloat16* __restrict__ sin_ptr,
    const float* __restrict__ g_scalars_3,
    const LayerScalars* __restrict__ d_params,
    const __nv_bfloat16* __restrict__ mask,
    const uint32_t* __restrict__ mask_nz_flag,
    __nv_bfloat16* __restrict__ O,
    uint4* __restrict__ out_fp4_u4,
    uint8_t* __restrict__ out_scale_swizzled,
    float* __restrict__ out_o_alpha,
    uint32_t* __restrict__ o_amax_bits,
    uint32_t* __restrict__ grid_barrier_cnt,
    int B, int S
) {
    __shared__ __nv_bfloat16 s_KV[2][64 * 128];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2, t = lane & 3;
    bool has_mask = (mask_nz_flag != nullptr) && (*mask_nz_flag != 0u);

    __nv_bfloat162 q_alpha2 = __bfloat162bfloat162(__float2bfloat16_rn(__fmul_rn(g_scalars_3[0], d_params->q_g_scale)));
    float eps = d_params->eps;

    int num_q_blks = S >> 6;
    int total_tiles = B * 40 * num_q_blks;
    int num_kv_blks = S >> 6;

    constexpr float SCALE_F32 = 0.08838834764831845f;
    constexpr float LOG2E = 1.4426950408889634f;
    float cta_max_all = 0.0f;
    int last_tile_id = -1;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int bh_q = tile_id / num_q_blks;
        int q_blk = tile_id - bh_q * num_q_blks;
        int b = bh_q / 40;
        int h_q = bh_q - b * 40;
        int h_kv = h_q / 5;
        int q_start = q_blk * 64 + warp * 16;

        int64_t tok_base = static_cast<int64_t>(b) * S + q_start;
        const __nv_bfloat16* Q_base = Q + tok_base * 5120 + h_q * 128;
        const __nv_bfloat16* K_base = K + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
        const __nv_bfloat16* V_base = V + static_cast<int64_t>(b) * S * 1024 + h_kv * 128;
        const __nv_bfloat16* M_base = has_mask ? (mask + tok_base * S) : nullptr;

        {
            load_kv_tile_128(s_KV[0], K_base, 0, threadIdx.x);
            uint32_t q_reg[8][4];
            load_q_norm_rope_regs_8w(
                q_reg, reinterpret_cast<uint4*>(s_KV[1]) + warp * 256,
                Q_base, q_norm_w, cos_ptr + tok_base * 128, sin_ptr + tok_base * 128,
                q_alpha2, eps, lane);
            __syncthreads();
            load_kv_tile_128(s_KV[1], K_base, 64, threadIdx.x);

            float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
            for (int blk = 0; blk < num_kv_blks; ++blk) {
                if (blk + 1 < num_kv_blks) cp_async_wait<1>();
                else                       cp_async_wait<0>();
                __syncthreads();
                __nv_bfloat16* cur_K = s_KV[blk & 1];

                float acc[8][4];
                #pragma unroll
                for (int j = 0; j < 8; ++j) { acc[j][0]=0; acc[j][1]=0; acc[j][2]=0; acc[j][3]=0; }
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    #pragma unroll
                    for (int np = 0; np < 4; ++np) {
                        int kr = np * 16 + (lane & 15);
                        int kc = ks * 2 + (lane >> 4);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, cvta_smem(cur_K + kr * 128 + swz_chunk(kr, kc) * 8));
                        mma_m16n8k16_bf16(acc[np*2+0][0], acc[np*2+0][1], acc[np*2+0][2], acc[np*2+0][3],
                                          q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b2);
                        mma_m16n8k16_bf16(acc[np*2+1][0], acc[np*2+1][1], acc[np*2+1][2], acc[np*2+1][3],
                                          q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b1, b3);
                    }
                }
                __syncthreads();
                if (blk + 2 < num_kv_blks) load_kv_tile_128(s_KV[blk & 1], K_base, (blk + 2) * 64, threadIdx.x);

                float tm0 = m0, tm1 = m1;
                uint2 s_blk[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][0], acc[j][1]));
                    float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(acc[j][2], acc[j][3]));
                    __nv_bfloat162 s0 = __floats2bfloat162_rn(b0.x * SCALE_F32, b0.y * SCALE_F32);
                    __nv_bfloat162 s1 = __floats2bfloat162_rn(b1.x * SCALE_F32, b1.y * SCALE_F32);
                    if (has_mask) {
                        int col = blk * 64 + j * 8 + t * 2;
                        s0 = __hadd2(s0, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col));
                        s1 = __hadd2(s1, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col));
                    }
                    s_blk[j] = make_uint2(*reinterpret_cast<uint32_t*>(&s0), *reinterpret_cast<uint32_t*>(&s1));
                    float2 sf0 = __bfloat1622float2(s0), sf1 = __bfloat1622float2(s1);
                    tm0 = fmaxf(tm0, fmaxf(sf0.x, sf0.y));
                    tm1 = fmaxf(tm1, fmaxf(sf1.x, sf1.y));
                }
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1)); tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1)); tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
                if (blk > 0) { l0 *= ex2_approx((m0 - tm0) * LOG2E); l1 *= ex2_approx((m1 - tm1) * LOG2E); }
                m0 = tm0; m1 = tm1;
                float nm0 = -m0 * LOG2E, nm1 = -m1 * LOG2E;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_blk[j].x));
                    float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_blk[j].y));
                    l0 += ex2_approx(fmaf(sf0.x, LOG2E, nm0)) + ex2_approx(fmaf(sf0.y, LOG2E, nm0));
                    l1 += ex2_approx(fmaf(sf1.x, LOG2E, nm1)) + ex2_approx(fmaf(sf1.y, LOG2E, nm1));
                }
            }
            l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
            l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
            float nm0 = -fmaf(m0, LOG2E, lg2_approx(l0));
            float nm1 = -fmaf(m1, LOG2E, lg2_approx(l1));

            float o_acc[16][4];
            #pragma unroll
            for (int d = 0; d < 16; ++d) { o_acc[d][0]=0; o_acc[d][1]=0; o_acc[d][2]=0; o_acc[d][3]=0; }

            load_kv_tile_128(s_KV[0], K_base, 0, threadIdx.x);
            load_kv_tile_128(s_KV[1], V_base, 0, threadIdx.x);

            for (int blk = 0; blk < num_kv_blks; ++blk) {
                cp_async_wait<1>();
                __syncthreads();

                float acc[8][4];
                #pragma unroll
                for (int j = 0; j < 8; ++j) { acc[j][0]=0; acc[j][1]=0; acc[j][2]=0; acc[j][3]=0; }
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    #pragma unroll
                    for (int np = 0; np < 4; ++np) {
                        int kr = np * 16 + (lane & 15);
                        int kc = ks * 2 + (lane >> 4);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, cvta_smem(s_KV[0] + kr * 128 + swz_chunk(kr, kc) * 8));
                        mma_m16n8k16_bf16(acc[np*2+0][0], acc[np*2+0][1], acc[np*2+0][2], acc[np*2+0][3],
                                          q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b2);
                        mma_m16n8k16_bf16(acc[np*2+1][0], acc[np*2+1][1], acc[np*2+1][2], acc[np*2+1][3],
                                          q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b1, b3);
                    }
                }
                cp_async_wait<0>();
                __syncthreads();
                if (blk + 1 < num_kv_blks) {
                    load_kv_tile_128(s_KV[0], K_base, (blk + 1) * 64, threadIdx.x);
                }

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    float2 b00 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+0][0], acc[ks*2+0][1]));
                    float2 b10 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+0][2], acc[ks*2+0][3]));
                    float2 b08 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+1][0], acc[ks*2+1][1]));
                    float2 b18 = __bfloat1622float2(__floats2bfloat162_rn(acc[ks*2+1][2], acc[ks*2+1][3]));
                    __nv_bfloat162 s00 = __floats2bfloat162_rn(b00.x * SCALE_F32, b00.y * SCALE_F32);
                    __nv_bfloat162 s10 = __floats2bfloat162_rn(b10.x * SCALE_F32, b10.y * SCALE_F32);
                    __nv_bfloat162 s08 = __floats2bfloat162_rn(b08.x * SCALE_F32, b08.y * SCALE_F32);
                    __nv_bfloat162 s18 = __floats2bfloat162_rn(b18.x * SCALE_F32, b18.y * SCALE_F32);
                    if (has_mask) {
                        int col0 = blk * 64 + ks * 16 + t * 2, col8 = col0 + 8;
                        s00 = __hadd2(s00, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col0));
                        s10 = __hadd2(s10, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col0));
                        s08 = __hadd2(s08, *reinterpret_cast<const __nv_bfloat162*>(M_base + g * S + col8));
                        s18 = __hadd2(s18, *reinterpret_cast<const __nv_bfloat162*>(M_base + (g + 8) * S + col8));
                    }
                    float2 fa = __bfloat1622float2(s00), fb = __bfloat1622float2(s10);
                    float2 fc = __bfloat1622float2(s08), fd = __bfloat1622float2(s18);
                    uint32_t a0 = pack_bf16x2_f32(ex2_approx(fmaf(fa.x, LOG2E, nm0)), ex2_approx(fmaf(fa.y, LOG2E, nm0)));
                    uint32_t a1 = pack_bf16x2_f32(ex2_approx(fmaf(fb.x, LOG2E, nm1)), ex2_approx(fmaf(fb.y, LOG2E, nm1)));
                    uint32_t a2 = pack_bf16x2_f32(ex2_approx(fmaf(fc.x, LOG2E, nm0)), ex2_approx(fmaf(fc.y, LOG2E, nm0)));
                    uint32_t a3 = pack_bf16x2_f32(ex2_approx(fmaf(fd.x, LOG2E, nm1)), ex2_approx(fmaf(fd.y, LOG2E, nm1)));
                    #pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        int vr = ks * 16 + (lane & 15);
                        int vc = dp * 2 + (lane >> 4);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4_trans(b0, b1, b2, b3, cvta_smem(s_KV[1] + vr * 128 + swz_chunk(vr, vc) * 8));
                        mma_m16n8k16_bf16(o_acc[dp*2+0][0], o_acc[dp*2+0][1], o_acc[dp*2+0][2], o_acc[dp*2+0][3], a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_bf16(o_acc[dp*2+1][0], o_acc[dp*2+1][1], o_acc[dp*2+1][2], o_acc[dp*2+1][3], a0, a1, a2, a3, b2, b3);
                    }
                }
                __syncthreads();
                if (blk + 1 < num_kv_blks) {
                    load_kv_tile_128(s_KV[1], V_base, (blk + 1) * 64, threadIdx.x);
                }
            }

            if (tile_id + static_cast<int>(gridDim.x) >= total_tiles) {
                float lm = stage_o_to_smem_and_amax_8w(o_acc, reinterpret_cast<uint4*>(s_KV[0]) + warp * 256, lane);
                cta_max_all = fmaxf(cta_max_all, lm);
                last_tile_id = tile_id;
            } else {
                __nv_bfloat16* O_base = O + tok_base * 5120 + h_q * 128;
                float lm = store_o_coalesced_and_amax_4w(o_acc, reinterpret_cast<uint4*>(s_KV[0]) + warp * 256, O_base, lane);
                cta_max_all = fmaxf(cta_max_all, lm);
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) cta_max_all = fmaxf(cta_max_all, __shfl_down_sync(0xffffffffu, cta_max_all, off));
    __shared__ float s_wmax[4];
    if (lane == 0) s_wmax[warp] = cta_max_all;
    __syncthreads();

    if (threadIdx.x == 0) {
        float cmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        atomicMaxFloatPos(o_amax_bits, cmax);
        __threadfence();
        uint32_t arrived = atomicAdd(grid_barrier_cnt, 1u) + 1u;
        uint32_t target = static_cast<uint32_t>(gridDim.x);
        if (arrived < target) {
            uint32_t cur;
            do {
                asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(cur) : "l"(grid_barrier_cnt));
            } while (cur < target);
        }
    }
    __syncthreads();

    float global_amax = __uint_as_float(*o_amax_bits);
    float global_encode_scale = fminf(__fdiv_rn(2688.0f, global_amax), FLT_MAX);
    if (global_encode_scale == 0.0f) global_encode_scale = 1.0f;
    float global_decode_scale = __fdiv_rn(1.0f, global_encode_scale);

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *out_o_alpha = __bfloat162float(__float2bfloat16_rn(__fmul_rn(global_decode_scale, d_params->o_g_scale)));
        if (mask_nz_flag != nullptr) const_cast<uint32_t*>(mask_nz_flag)[0] = 0u;
    }

    if (last_tile_id >= 0) {
        int bh_q = last_tile_id / num_q_blks;
        int q_blk = last_tile_id - bh_q * num_q_blks;
        int b = bh_q / 40;
        int h_q = bh_q - b * 40;
        quantize_smem_64x128_to_nvfp4_128t(
            reinterpret_cast<const uint4*>(s_KV[0]), out_fp4_u4, out_scale_swizzled,
            b * S + q_blk * 64, h_q, q_blk & 1, global_encode_scale, global_decode_scale, threadIdx.x);
    }

    int num_gmem_tiles = total_tiles - static_cast<int>(gridDim.x);
    for (int tile_id = num_gmem_tiles - 1 - static_cast<int>(blockIdx.x); tile_id >= 0; tile_id -= static_cast<int>(gridDim.x)) {
        int bh_q = tile_id / num_q_blks;
        int q_blk = tile_id - bh_q * num_q_blks;
        int b = bh_q / 40;
        int h_q = bh_q - b * 40;
        quantize_gmem_64x128_to_nvfp4_128t(
            O, out_fp4_u4, out_scale_swizzled,
            b * S + q_blk * 64, h_q, q_blk & 1, global_encode_scale, global_decode_scale, threadIdx.x);
    }
}



// ============================================================================
// Stage 5A: 0-Spill 320-Thread Post-Attention NVFP4 Quant + Direct 128x4 Swizzle (4-row)
// ============================================================================
__global__ __launch_bounds__(320, 4) void post_attn_quant_swizzle_320t_4row_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ amax_flag_5,
    uint2* __restrict__ out_fp4_u2,
    uint8_t* __restrict__ out_scale_swizzled,
    float* __restrict__ out_o_alpha,
    const LayerScalars* __restrict__ d_params,
    int M, int M_padded, int reverse_rb
) {
    int num_rb = M_padded >> 7;
    int raw_rb = blockIdx.x >> 5;
    int rb = reverse_rb ? (num_rb - 1 - raw_rb) : raw_rb;
    int r_lo = blockIdx.x & 31;
    int m0 = rb * 128 + r_lo;
    int tid = threadIdx.x;

    float global_amax = __uint_as_float(amax_flag_5[1]);
    float global_encode_scale = fminf(__fdiv_rn(2688.0f, global_amax), FLT_MAX);
    if (global_encode_scale == 0.0f) global_encode_scale = 1.0f;
    float global_decode_scale = __fdiv_rn(1.0f, global_encode_scale);

    if (blockIdx.x == 0 && tid == 0) {
        *out_o_alpha = __bfloat162float(__float2bfloat16_rn(__fmul_rn(global_decode_scale, d_params->o_g_scale)));
        amax_flag_5[2] = 0u;
    }

    uint32_t sf4_all[4];
    #pragma unroll
    for (int r_grp = 0; r_grp < 4; ++r_grp) {
        int m = m0 + r_grp * 32;
        uint2* out_row = out_fp4_u2 + static_cast<int64_t>(m) * 320;
        uint32_t sf0 = 0;
        if (m < M) {
            const uint4* row_ptr = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * 5120);
            uint4 x0 = ld_global_cs_u4(row_ptr + tid * 2 + 0);
            uint4 x1 = ld_global_cs_u4(row_ptr + tid * 2 + 1);
            float vf[16];
            float bmax = 0.0f;
            auto load8 = [&](uint4 xv, float* dst) {
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 of = __bfloat1622float2(xb[i]);
                    dst[2 * i] = of.x; dst[2 * i + 1] = of.y;
                    bmax = fmaxf(bmax, fmaxf(fabsf(of.x), fabsf(of.y)));
                }
            };
            load8(x0, vf);
            load8(x1, vf + 8);
            float ds0 = __fmul_rn(__fmul_rn(bmax, 1.0f / 6.0f), global_encode_scale);
            sf0 = static_cast<uint32_t>(f32x2_to_e4m3x2_rtne(ds0, 0.0f) & 0xFFu);
            out_row[tid] = quantize_16_f32_to_fp4(vf, e4m3fn_to_f32(static_cast<uint8_t>(sf0)), global_decode_scale);
        } else {
            out_row[tid] = make_uint2(0, 0);
        }
        uint32_t s1 = __shfl_down_sync(0xffffffffu, sf0, 1);
        uint32_t s2 = __shfl_down_sync(0xffffffffu, sf0, 2);
        uint32_t s3 = __shfl_down_sync(0xffffffffu, sf0, 3);
        sf4_all[r_grp] = sf0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    if ((tid & 3) == 0) {
        int cb = tid >> 2;
        int64_t swizzle_byte_idx = (static_cast<int64_t>(rb) * 80 + cb) * 512 + r_lo * 16;
        *reinterpret_cast<uint4*>(out_scale_swizzled + swizzle_byte_idx) = make_uint4(sf4_all[0], sf4_all[1], sf4_all[2], sf4_all[3]);
    }
}

__global__ void mask_scan_cs_kernel(
    const uint4* __restrict__ mask_u4,
    int64_t mask_n_u4,
    uint32_t* __restrict__ mask_nz_flag
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    uint32_t acc = 0u;
    int64_t i = tid;
    int64_t stride4 = stride * 4;
    for (; i + stride * 3 < mask_n_u4; i += stride4) {
        uint4 v0 = ld_global_cs_u4(mask_u4 + i);
        uint4 v1 = ld_global_cs_u4(mask_u4 + i + stride);
        uint4 v2 = ld_global_cs_u4(mask_u4 + i + stride * 2);
        uint4 v3 = ld_global_cs_u4(mask_u4 + i + stride * 3);
        acc |= (v0.x & 0x7FFF7FFFu) | (v0.y & 0x7FFF7FFFu) | (v0.z & 0x7FFF7FFFu) | (v0.w & 0x7FFF7FFFu)
             | (v1.x & 0x7FFF7FFFu) | (v1.y & 0x7FFF7FFFu) | (v1.z & 0x7FFF7FFFu) | (v1.w & 0x7FFF7FFFu)
             | (v2.x & 0x7FFF7FFFu) | (v2.y & 0x7FFF7FFFu) | (v2.z & 0x7FFF7FFFu) | (v2.w & 0x7FFF7FFFu)
             | (v3.x & 0x7FFF7FFFu) | (v3.y & 0x7FFF7FFFu) | (v3.z & 0x7FFF7FFFu) | (v3.w & 0x7FFF7FFFu);
    }
    for (; i < mask_n_u4; i += stride) {
        uint4 v = ld_global_cs_u4(mask_u4 + i);
        acc |= (v.x & 0x7FFF7FFFu) | (v.y & 0x7FFF7FFFu) | (v.z & 0x7FFF7FFFu) | (v.w & 0x7FFF7FFFu);
    }
    if (__any_sync(0xffffffffu, acc != 0u)) {
        if ((threadIdx.x & 31) == 0) *mask_nz_flag = 1u;
    }
}

} // namespace

static void emit_full_layer(
    cudaStream_t s0,
    bool allow_parallel,
    const void* hidden_states, const void* input_ln_w,
    const void* cos_ptr, const void* sin_ptr,
    const void* mask_ptr, int64_t mask_n_u4,
    const void* qw, const void* qs,
    const void* kw, const void* ks,
    const void* vw, const void* vs,
    const void* ow, const void* os,
    const void* q_norm_w, const void* k_norm_w,
    void* inv_rms_buf, void* amax_flag_3, void* g_scalars_3,
    void* x_fp4, void* x_sf,
    void* q_s_blk, void* k_s_blk, void* v_s_blk, void* o_s_blk,
    void* kv_w_buf, void* kv_buf,
    void* q_buf, void* k_buf, void* v_buf, void* o_buf, void* s_cache,
    void* attn_out,
    int B, int S, int M, int M_padded
) {
    ShapeConfig cfg = lookup_shape_config(B, S, M);
    bool use_serial_fused = (cfg.qkv_fork == 3);
    bool eff_parallel = allow_parallel && (!use_serial_fused);
    bool use_fused_kv = (cfg.qkv_fork == 2) || use_serial_fused;
    bool use_3way = eff_parallel && (!use_fused_kv) && (cfg.qkv_fork == 1);
    cudaStream_t s2_use = cfg.hiprio_kv ? g_s2 : g_s2_lo;
    cudaStream_t s3_use = cfg.hiprio_kv ? g_s3 : g_s3_lo;
    cudaStream_t s4_use = cfg.hiprio_kv ? g_s4 : g_s4_lo;

    cudaStream_t sq = eff_parallel ? g_s1 : s0;
    cudaStream_t sk = eff_parallel ? s2_use : s0;
    cudaStream_t sv = use_3way ? s3_use : sk;

    if (use_serial_fused) {
        int g_mask = 0;
        if (mask_n_u4 > 0) {
            g_mask = static_cast<int>((mask_n_u4 + 1023) / 1024);
            if (g_mask > 752) g_mask = 752;
            if (g_mask < 1) g_mask = 1;
        }
        swizzle_all_pack_mask_kernel<<<928 + g_mask, 320, 0, s0>>>(
            (const uint32_t*)qs, (const uint32_t*)ks, (const uint32_t*)vs, (const uint32_t*)os,
            (uint4*)q_s_blk, (uint4*)k_s_blk, (uint4*)v_s_blk, (uint4*)o_s_blk,
            (const uint4*)kw, (const uint4*)vw, (uint4*)kv_w_buf,
            (const uint4*)mask_ptr, mask_n_u4, (uint32_t*)amax_flag_3 + 2, g_mask);
    } else if (eff_parallel) {
        cudaEventRecord(g_ev_zero, s0);
        cudaStreamWaitEvent(s2_use, g_ev_zero, 0);
        swizzle_qkv_320t_kernel<<<448, 320, 0, s2_use>>>(
            (const uint32_t*)qs, (const uint32_t*)ks, (const uint32_t*)vs,
            (uint4*)q_s_blk, (uint4*)k_s_blk, (uint4*)v_s_blk);
        if (use_fused_kv) {
            pack_kv_weights_kernel<<<160, 256, 0, s2_use>>>(
                (const uint4*)kw, (const uint4*)vw, (uint4*)kv_w_buf);
        }
        cudaEventRecord(g_ev_swiz, s2_use);

        if (mask_n_u4 > 0) {
            cudaStreamWaitEvent(s4_use, g_ev_zero, 0);
            int mb = static_cast<int>((mask_n_u4 + 1023) / 1024);
            if (mb > 752) mb = 752;
            if (mb < 1) mb = 1;
            mask_scan_cs_kernel<<<mb, 256, 0, s4_use>>>(
                (const uint4*)mask_ptr, mask_n_u4, (uint32_t*)amax_flag_3 + 2);
            cudaEventRecord(g_ev_mask, s4_use);
        }
    } else {
        swizzle_qkv_320t_kernel<<<448, 320, 0, s0>>>(
            (const uint32_t*)qs, (const uint32_t*)ks, (const uint32_t*)vs,
            (uint4*)q_s_blk, (uint4*)k_s_blk, (uint4*)v_s_blk);
        if (use_fused_kv) {
            pack_kv_weights_kernel<<<160, 256, 0, s0>>>(
                (const uint4*)kw, (const uint4*)vw, (uint4*)kv_w_buf);
        }
        swizzle_oscale_320t_kernel<<<320, 320, 0, s0>>>((const uint32_t*)os, (uint4*)o_s_blk);
        if (mask_n_u4 > 0) {
            int mb = static_cast<int>((mask_n_u4 + 1023) / 1024);
            if (mb > 752) mb = 752;
            if (mb < 1) mb = 1;
            mask_scan_cs_kernel<<<mb, 256, 0, s0>>>(
                (const uint4*)mask_ptr, mask_n_u4, (uint32_t*)amax_flag_3 + 2);
        }
    }

    // Stage 1: 1-Launch Direct-Swizzled NVFP4 across ALL M regimes!
    // M<=1024: SMEM 0-ULP 1-pass; M>=2048: 0-Spill Persistent 320t (4 CTAs/SM = 752 resident CTAs, 0 SMEM for x)
    static int s_max_s1_2r = -1, s_max_s1_4r = -1, s_max_s1_320_cs = -1, s_max_s1_320_nc = -1;
    if (s_max_s1_2r < 0) {
        int mb2 = 0, mb4 = 0, mb_cs = 0, mb_nc = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb2, stage1_single_pass_0ulp_kernel<2>, 64, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb4, stage1_single_pass_0ulp_kernel<4>, 128, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb_cs, stage1_persistent_320t_kernel<true>, 320, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb_nc, stage1_persistent_320t_kernel<false>, 320, 0);
        s_max_s1_2r = mb2 * 188;
        s_max_s1_4r = mb4 * 188;
        s_max_s1_320_cs = mb_cs * 188;
        s_max_s1_320_nc = mb_nc * 188;
    }
    if (M_padded <= 512 && (M_padded >> 1) <= s_max_s1_2r) {
        stage1_single_pass_0ulp_kernel<2><<<M_padded >> 1, 64, 0, s0>>>(
            (const __nv_bfloat16*)hidden_states, (const __nv_bfloat16*)input_ln_w,
            (uint32_t*)amax_flag_3, (uint4*)x_fp4, (uint8_t*)x_sf,
            (float*)g_scalars_3, (float*)g_scalars_3 + 1, g_d_params, M, M_padded);
    } else if (M_padded <= 1024 && (M_padded >> 2) <= s_max_s1_4r) {
        stage1_single_pass_0ulp_kernel<4><<<M_padded >> 2, 128, 0, s0>>>(
            (const __nv_bfloat16*)hidden_states, (const __nv_bfloat16*)input_ln_w,
            (uint32_t*)amax_flag_3, (uint4*)x_fp4, (uint8_t*)x_sf,
            (float*)g_scalars_3, (float*)g_scalars_3 + 1, g_d_params, M, M_padded);
    } else {
        int reverse_rb = (M >= 8192) ? 1 : 0;
        if (M >= 4096) {
            int g_p = (M_padded >> 2);
            if (g_p > s_max_s1_320_cs) g_p = s_max_s1_320_cs;
            stage1_persistent_320t_kernel<true><<<g_p, 320, 0, s0>>>(
                (const __nv_bfloat16*)hidden_states, (const __nv_bfloat16*)input_ln_w,
                (float*)inv_rms_buf, (uint32_t*)amax_flag_3,
                (uint2*)x_fp4, (uint8_t*)x_sf,
                (float*)g_scalars_3, (float*)g_scalars_3 + 1,
                g_d_params, M, M_padded, reverse_rb);
        } else {
            int g_p = (M_padded >> 2);
            if (g_p > s_max_s1_320_nc) g_p = s_max_s1_320_nc;
            stage1_persistent_320t_kernel<false><<<g_p, 320, 0, s0>>>(
                (const __nv_bfloat16*)hidden_states, (const __nv_bfloat16*)input_ln_w,
                (float*)inv_rms_buf, (uint32_t*)amax_flag_3,
                (uint2*)x_fp4, (uint8_t*)x_sf,
                (float*)g_scalars_3, (float*)g_scalars_3 + 1,
                g_d_params, M, M_padded, reverse_rb);
        }
    }

    if (eff_parallel) {
        cudaEventRecord(g_ev_prep, s0);
        cudaStreamWaitEvent(g_s1, g_ev_prep, 0);
        cudaStreamWaitEvent(g_s1, g_ev_swiz, 0);
        cudaStreamWaitEvent(s2_use, g_ev_prep, 0);
        if (use_3way) {
            cudaStreamWaitEvent(s3_use, g_ev_prep, 0);
            cudaStreamWaitEvent(s3_use, g_ev_swiz, 0);
        }
    }

    // Branch 1: Q GEMM ONLY (Q-Norm+RoPE fused into FlashGQA prologue)
    run_hybrid_gemm(x_fp4, qw, x_sf, q_s_blk, q_buf, nullptr, M_padded, 5120, 5120, cfg.gemm_q, 0, g_lt1, g_ws1, sq);

    if (use_fused_kv) {
        // Branch 2: Fused-KV-N2048 GEMM -> kv_post_split_u4_kernel -> optional async O-scale swizzle
        run_hybrid_gemm(x_fp4, kv_w_buf, x_sf, k_s_blk, kv_buf, nullptr, M_padded, 2048, 5120, cfg.gemm_kv, 1, g_lt2, g_ws2, sk);
        if (cfg.prescaled_v) {
            kv_post_split_u4_kernel<true><<<M, 128, 0, sk>>>(
                (const __nv_bfloat16*)kv_buf, (__nv_bfloat16*)k_buf, (__nv_bfloat16*)v_buf,
                (const __nv_bfloat16*)k_norm_w, (const __nv_bfloat16*)cos_ptr, (const __nv_bfloat16*)sin_ptr,
                (const float*)g_scalars_3, g_d_params, (uint32_t*)amax_flag_3);
        } else {
            kv_post_split_u4_kernel<false><<<M, 128, 0, sk>>>(
                (const __nv_bfloat16*)kv_buf, (__nv_bfloat16*)k_buf, (__nv_bfloat16*)v_buf,
                (const __nv_bfloat16*)k_norm_w, (const __nv_bfloat16*)cos_ptr, (const __nv_bfloat16*)sin_ptr,
                (const float*)g_scalars_3, g_d_params, (uint32_t*)amax_flag_3);
        }
        if (eff_parallel) {
            swizzle_oscale_320t_kernel<<<320, 320, 0, sk>>>((const uint32_t*)os, (uint4*)o_s_blk);
        }
    } else {
        // Branch 2: K GEMM -> K-Norm+RoPE
        run_hybrid_gemm(x_fp4, kw, x_sf, k_s_blk, k_buf, nullptr, M_padded, 1024, 5120, cfg.gemm_kv, 1, g_lt2, g_ws2, sk);
        k_norm_rope_u4_inplace_kernel<<<M, 128, 0, sk>>>(
            (__nv_bfloat16*)k_buf, (const __nv_bfloat16*)k_norm_w,
            (const __nv_bfloat16*)cos_ptr, (const __nv_bfloat16*)sin_ptr,
            (const float*)g_scalars_3, g_d_params, (uint32_t*)amax_flag_3);

        // Branch 3 (3-way) or Branch 2 (2-way): V GEMM (+ optional hidden V-scale & O-scale swizzle)
        run_hybrid_gemm(x_fp4, vw, x_sf, v_s_blk, v_buf, nullptr, M_padded, 1024, 5120, cfg.gemm_kv,
                        use_3way ? 2 : 1, use_3way ? g_lt3 : g_lt2, use_3way ? g_ws3 : g_ws2, sv);
        if (cfg.prescaled_v) {
            v_scale_u4_inplace_kernel<<<M, 128, 0, sv>>>(
                (__nv_bfloat16*)v_buf, (const float*)g_scalars_3, g_d_params);
        }
        if (eff_parallel) {
            swizzle_oscale_320t_kernel<<<320, 320, 0, sv>>>((const uint32_t*)os, (uint4*)o_s_blk);
        }
    }

    if (eff_parallel) {
        cudaEventRecord(g_ev_q, g_s1);
        cudaEventRecord(g_ev_kv, s2_use);
        cudaStreamWaitEvent(s0, g_ev_q, 0);
        cudaStreamWaitEvent(s0, g_ev_kv, 0);
        if (use_3way) {
            cudaEventRecord(g_ev_v, s3_use);
            cudaStreamWaitEvent(s0, g_ev_v, 0);
        }
        if (mask_n_u4 > 0) {
            cudaStreamWaitEvent(s0, g_ev_mask, 0);
        }
    }

    // Stage 4: Pure-CUDA sm_120a Hybrid FlashGQA
    static int s_max_fused_ctas[4] = {-1, -1, -1, -1};
    static int s_max_fused4w_ctas = -1;
    static int s_max_fused4w2p_ctas = -1;
    if (s_max_fused_ctas[0] < 0) {
        int mb = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, flash_gqa_8w_scache_fused_nvfp4_kernel<false, false>, 256, 0);
        s_max_fused_ctas[0] = mb * 188;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, flash_gqa_8w_scache_fused_nvfp4_kernel<false, true>, 256, 0);
        s_max_fused_ctas[1] = mb * 188;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, flash_gqa_8w_scache_fused_nvfp4_kernel<true, false>, 256, 0);
        s_max_fused_ctas[2] = mb * 188;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, flash_gqa_8w_scache_fused_nvfp4_kernel<true, true>, 256, 0);
        s_max_fused_ctas[3] = mb * 188;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, flash_gqa_4w_scache_32kb_fused_nvfp4_kernel, 128, 0);
        s_max_fused4w_ctas = mb * 188;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, flash_gqa_4w_2pass_32kb_fused_nvfp4_kernel, 128, 0);
        s_max_fused4w2p_ctas = mb * 188;
    }

    int mode4 = (cfg.attn_48k == 1 ? 2 : 0) | (cfg.prescaled_v ? 1 : 0);
    int total_tiles_scache = B * 40 * (S >> 7);
    bool fused_epilogue_done = false;
    int fused_mode = (total_tiles_scache <= s_max_fused_ctas[mode4]) ? mode4 : (mode4 & 1);
    if (cfg.fused_nvfp4 == 1 && S >= 256 && S <= 1024 && M == M_padded && total_tiles_scache <= s_max_fused_ctas[fused_mode]) {
        auto launch_fused = [&](auto u48, auto pv) {
            flash_gqa_8w_scache_fused_nvfp4_kernel<decltype(u48)::value, decltype(pv)::value><<<total_tiles_scache, 256, 0, s0>>>(
                (const __nv_bfloat16*)q_buf, (const __nv_bfloat16*)k_buf, (const __nv_bfloat16*)v_buf,
                (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)cos_ptr, (const __nv_bfloat16*)sin_ptr,
                (const float*)g_scalars_3, g_d_params,
                (const __nv_bfloat16*)mask_ptr, (const uint32_t*)amax_flag_3 + 2,
                (uint4*)x_fp4, (uint8_t*)x_sf, (float*)g_scalars_3 + 2,
                (uint32_t*)amax_flag_3 + 1, (uint32_t*)amax_flag_3 + 3,
                (uint2*)s_cache, B, S);
        };
        if      (fused_mode == 0) launch_fused(std::false_type{}, std::false_type{});
        else if (fused_mode == 1) launch_fused(std::false_type{}, std::true_type{});
        else if (fused_mode == 2) launch_fused(std::true_type{},  std::false_type{});
        else                      launch_fused(std::true_type{},  std::true_type{});
        fused_epilogue_done = true;
    } else if (cfg.fused_nvfp4 == 3 && cfg.prescaled_v && S >= 256 && S <= 2048 && M == M_padded && s_max_fused4w_ctas > 0) {
        int total_tiles = B * 40 * (S >> 6);
        int max_slots = (S >= 2048) ? 376 : 564;
        if (max_slots > s_max_fused4w_ctas) max_slots = s_max_fused4w_ctas;
        int slots = (total_tiles < max_slots) ? total_tiles : max_slots;
        flash_gqa_4w_scache_32kb_fused_nvfp4_kernel<<<slots, 128, 0, s0>>>(
            (const __nv_bfloat16*)q_buf, (const __nv_bfloat16*)k_buf, (const __nv_bfloat16*)v_buf,
            (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)cos_ptr, (const __nv_bfloat16*)sin_ptr,
            (const float*)g_scalars_3, g_d_params,
            (const __nv_bfloat16*)mask_ptr, (const uint32_t*)amax_flag_3 + 2,
            (__nv_bfloat16*)o_buf, (uint4*)x_fp4, (uint8_t*)x_sf, (float*)g_scalars_3 + 2,
            (uint32_t*)amax_flag_3 + 1, (uint32_t*)amax_flag_3 + 3,
            (uint2*)s_cache, B, S);
        fused_epilogue_done = true;
    } else if (cfg.fused_nvfp4 == 4 && cfg.prescaled_v && S >= 4096 && M == M_padded && s_max_fused4w2p_ctas > 0) {
        int total_tiles = B * 40 * (S >> 6);
        int max_slots = s_max_fused4w2p_ctas;
        int slots = (total_tiles < max_slots) ? total_tiles : max_slots;
        flash_gqa_4w_2pass_32kb_fused_nvfp4_kernel<<<slots, 128, 0, s0>>>(
            (const __nv_bfloat16*)q_buf, (const __nv_bfloat16*)k_buf, (const __nv_bfloat16*)v_buf,
            (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)cos_ptr, (const __nv_bfloat16*)sin_ptr,
            (const float*)g_scalars_3, g_d_params,
            (const __nv_bfloat16*)mask_ptr, (const uint32_t*)amax_flag_3 + 2,
            (__nv_bfloat16*)o_buf, (uint4*)x_fp4, (uint8_t*)x_sf, (float*)g_scalars_3 + 2,
            (uint32_t*)amax_flag_3 + 1, (uint32_t*)amax_flag_3 + 3,
            B, S);
        fused_epilogue_done = true;
    } else if (cfg.attn_48k == 3 && S >= 4096) {
        if (cfg.prescaled_v) {
            flash_gqa_8w_2pass_32kb_2cta_kernel<true><<<dim3(S >> 7, B * 40), 256, 0, s0>>>(
                (const __nv_bfloat16*)q_buf, (const __nv_bfloat16*)k_buf, (const __nv_bfloat16*)v_buf,
                (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)cos_ptr, (const __nv_bfloat16*)sin_ptr,
                (const float*)g_scalars_3, g_d_params,
                (const __nv_bfloat16*)mask_ptr, (const uint32_t*)amax_flag_3 + 2,
                (__nv_bfloat16*)o_buf, (uint32_t*)amax_flag_3 + 1, B, S);
        } else {
            flash_gqa_8w_2pass_32kb_2cta_kernel<false><<<dim3(S >> 7, B * 40), 256, 0, s0>>>(
                (const __nv_bfloat16*)q_buf, (const __nv_bfloat16*)k_buf, (const __nv_bfloat16*)v_buf,
                (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)cos_ptr, (const __nv_bfloat16*)sin_ptr,
                (const float*)g_scalars_3, g_d_params,
                (const __nv_bfloat16*)mask_ptr, (const uint32_t*)amax_flag_3 + 2,
                (__nv_bfloat16*)o_buf, (uint32_t*)amax_flag_3 + 1, B, S);
        }
    } else if (cfg.attn_48k == 2 && cfg.prescaled_v) {
        if (S == 128) {
            flash_gqa_4w_s128_kernel<<<dim3(S >> 6, B * 40), 128, 0, s0>>>(
                (const __nv_bfloat16*)q_buf, (const __nv_bfloat16*)k_buf, (const __nv_bfloat16*)v_buf,
                (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)cos_ptr, (const __nv_bfloat16*)sin_ptr,
                (const float*)g_scalars_3, g_d_params,
                (const __nv_bfloat16*)mask_ptr, (const uint32_t*)amax_flag_3 + 2,
                (__nv_bfloat16*)o_buf, (uint32_t*)amax_flag_3 + 1, B);
        } else if (S >= 4096) {
            flash_gqa_4w_2pass_32kb_kernel<<<dim3(S >> 6, B * 40), 128, 0, s0>>>(
                (const __nv_bfloat16*)q_buf, (const __nv_bfloat16*)k_buf, (const __nv_bfloat16*)v_buf,
                (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)cos_ptr, (const __nv_bfloat16*)sin_ptr,
                (const float*)g_scalars_3, g_d_params,
                (const __nv_bfloat16*)mask_ptr, (const uint32_t*)amax_flag_3 + 2,
                (__nv_bfloat16*)o_buf, (uint32_t*)amax_flag_3 + 1, B, S);
        } else {
            int total_tiles = B * 40 * (S >> 6);
            int max_slots = (S >= 2048) ? 376 : 564;
            int slots = (total_tiles < max_slots) ? total_tiles : max_slots;
            flash_gqa_4w_scache_32kb_kernel<<<slots, 128, 0, s0>>>(
                (const __nv_bfloat16*)q_buf, (const __nv_bfloat16*)k_buf, (const __nv_bfloat16*)v_buf,
                (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)cos_ptr, (const __nv_bfloat16*)sin_ptr,
                (const float*)g_scalars_3, g_d_params,
                (const __nv_bfloat16*)mask_ptr, (const uint32_t*)amax_flag_3 + 2,
                (__nv_bfloat16*)o_buf, (uint32_t*)amax_flag_3 + 1,
                (uint2*)s_cache, B, S);
        }
    } else if (S == 128) {
        auto launch_s128 = [&](auto u48, auto pv) {
            flash_gqa_8w_s128_kernel<decltype(u48)::value, decltype(pv)::value><<<B * 40, 256, 0, s0>>>(
                (const __nv_bfloat16*)q_buf, (const __nv_bfloat16*)k_buf, (const __nv_bfloat16*)v_buf,
                (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)cos_ptr, (const __nv_bfloat16*)sin_ptr,
                (const float*)g_scalars_3, g_d_params,
                (const __nv_bfloat16*)mask_ptr, (const uint32_t*)amax_flag_3 + 2,
                (__nv_bfloat16*)o_buf, (uint32_t*)amax_flag_3 + 1, B);
        };
        if      (mode4 == 0) launch_s128(std::false_type{}, std::false_type{});
        else if (mode4 == 1) launch_s128(std::false_type{}, std::true_type{});
        else if (mode4 == 2) launch_s128(std::true_type{},  std::false_type{});
        else                 launch_s128(std::true_type{},  std::true_type{});
    } else if (S >= 4096) {
        auto launch_2p = [&](auto u48, auto pv) {
            flash_gqa_8w_2pass_kernel<decltype(u48)::value, decltype(pv)::value><<<dim3(S >> 7, B * 40), 256, 0, s0>>>(
                (const __nv_bfloat16*)q_buf, (const __nv_bfloat16*)k_buf, (const __nv_bfloat16*)v_buf,
                (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)cos_ptr, (const __nv_bfloat16*)sin_ptr,
                (const float*)g_scalars_3, g_d_params,
                (const __nv_bfloat16*)mask_ptr, (const uint32_t*)amax_flag_3 + 2,
                (__nv_bfloat16*)o_buf, (uint32_t*)amax_flag_3 + 1, B, S);
        };
        if      (mode4 == 0) launch_2p(std::false_type{}, std::false_type{});
        else if (mode4 == 1) launch_2p(std::false_type{}, std::true_type{});
        else if (mode4 == 2) launch_2p(std::true_type{},  std::false_type{});
        else                 launch_2p(std::true_type{},  std::true_type{});
    } else {
        int total_tiles = B * 40 * (S >> 7);
        int max_slots = (S >= 2048) ? 188 : 376;
        int slots = (total_tiles < max_slots) ? total_tiles : max_slots;
        auto launch_sc = [&](auto u48, auto pv) {
            flash_gqa_8w_scache_kernel<decltype(u48)::value, decltype(pv)::value><<<slots, 256, 0, s0>>>(
                (const __nv_bfloat16*)q_buf, (const __nv_bfloat16*)k_buf, (const __nv_bfloat16*)v_buf,
                (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)cos_ptr, (const __nv_bfloat16*)sin_ptr,
                (const float*)g_scalars_3, g_d_params,
                (const __nv_bfloat16*)mask_ptr, (const uint32_t*)amax_flag_3 + 2,
                (__nv_bfloat16*)o_buf, (uint32_t*)amax_flag_3 + 1,
                (uint2*)s_cache, B, S);
        };
        if      (mode4 == 0) launch_sc(std::false_type{}, std::false_type{});
        else if (mode4 == 1) launch_sc(std::false_type{}, std::true_type{});
        else if (mode4 == 2) launch_sc(std::true_type{},  std::false_type{});
        else                 launch_sc(std::true_type{},  std::true_type{});
    }

    // Stage 5: Post-Attn 320t PTX-pack8 NVFP4 Quant (SKIPPED when fused!) + Hybrid Void-C O-Proj GEMM
    if (!fused_epilogue_done) {
        post_attn_quant_swizzle_320t_4row_kernel<<<M_padded / 4, 320, 0, s0>>>(
            (const __nv_bfloat16*)o_buf, (uint32_t*)amax_flag_3,
            (uint2*)x_fp4, (uint8_t*)x_sf,
            (float*)g_scalars_3 + 2, g_d_params, M, M_padded, cfg.postq_rev);
    }

    run_hybrid_gemm(x_fp4, ow, x_sf, o_s_blk, attn_out, (const float*)g_scalars_3 + 2, M_padded, 5120, 5120, cfg.gemm_q, 0, g_lt1, g_ws1, s0);
}

extern "C" void launch_full_layer_arena(
    const void* hidden_states, const void* input_ln_w,
    const void* cos_ptr, const void* sin_ptr,
    const void* mask_ptr, int64_t mask_n_u4,
    const void* qw, const void* qs, float q_g_scale,
    const void* kw, const void* ks, float k_g_scale,
    const void* vw, const void* vs, float v_g_scale,
    const void* ow, const void* os, float o_g_scale,
    const void* q_norm_w, const void* k_norm_w,
    void* attn_out,
    int B, int S, int M, int M_padded, float eps
) {
    GraphKey gkey{B, S,
                  hidden_states, input_ln_w, cos_ptr, sin_ptr, mask_ptr,
                  qw, qs, kw, ks, vw, vs, ow, os, q_norm_w, k_norm_w, attn_out};

    // Ultra-fast MRU path: ctx + arena + graph already ready!
    if (__builtin_expect(g_mru_valid && g_mru_key == gkey, 1)) {
        if (__builtin_expect(
            !g_params_valid ||
            g_last_params.q_g_scale != q_g_scale ||
            g_last_params.k_g_scale != k_g_scale ||
            g_last_params.v_g_scale != v_g_scale ||
            g_last_params.o_g_scale != o_g_scale ||
            g_last_params.eps != eps, 0)) {
            LayerScalars* slot = &g_h_params[g_h_slot & 15];
            g_h_slot++;
            slot->q_g_scale = q_g_scale;
            slot->k_g_scale = k_g_scale;
            slot->v_g_scale = v_g_scale;
            slot->o_g_scale = o_g_scale;
            slot->eps = eps;
            slot->pad = 0.0f;
            cudaMemcpyAsync(g_d_params, slot, sizeof(LayerScalars), cudaMemcpyHostToDevice, 0);
            g_last_params = *slot;
            g_params_valid = true;
        }
        cudaGraphLaunch(g_mru_exec, 0);
        return;
    }

    ensure_ctx();
    ensure_arena(M_padded, S);

    if (!g_params_valid ||
        g_last_params.q_g_scale != q_g_scale ||
        g_last_params.k_g_scale != k_g_scale ||
        g_last_params.v_g_scale != v_g_scale ||
        g_last_params.o_g_scale != o_g_scale ||
        g_last_params.eps != eps) {
        LayerScalars* slot = &g_h_params[g_h_slot & 15];
        g_h_slot++;
        slot->q_g_scale = q_g_scale;
        slot->k_g_scale = k_g_scale;
        slot->v_g_scale = v_g_scale;
        slot->o_g_scale = o_g_scale;
        slot->eps = eps;
        slot->pad = 0.0f;
        cudaMemcpyAsync(g_d_params, slot, sizeof(LayerScalars), cudaMemcpyHostToDevice, 0);
        g_last_params = *slot;
        g_params_valid = true;
    }

    if (cudaGraphExec_t found = graph_tbl_find(gkey)) {
        g_mru_key = gkey;
        g_mru_exec = found;
        g_mru_valid = true;
        cudaGraphLaunch(found, 0);
        return;
    }

    // Warmup & initialize all GEMM descriptors sequentially on default 0
    emit_full_layer(0, false,
                    hidden_states, input_ln_w, cos_ptr, sin_ptr, mask_ptr, mask_n_u4,
                    qw, qs, kw, ks, vw, vs, ow, os,
                    q_norm_w, k_norm_w, g_arena.inv_rms, g_arena.amax_flag_3, g_arena.g_scalars_3,
                    g_arena.x_fp4, g_arena.x_sf,
                    g_arena.q_s_blk, g_arena.k_s_blk, g_arena.v_s_blk, g_arena.o_s_blk,
                    g_arena.kv_w_buf, g_arena.kv_buf,
                    g_arena.q_buf, g_arena.k_buf, g_arena.v_buf, g_arena.o_buf, g_arena.s_cache,
                    attn_out, B, S, M, M_padded);
    cudaDeviceSynchronize();

    // Capture full DAG on non-blocking g_s0
    if (g_graph_count >= 64) graph_tbl_clear();
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(g_s0, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        emit_full_layer(g_s0, true,
                        hidden_states, input_ln_w, cos_ptr, sin_ptr, mask_ptr, mask_n_u4,
                        qw, qs, kw, ks, vw, vs, ow, os,
                        q_norm_w, k_norm_w, g_arena.inv_rms, g_arena.amax_flag_3, g_arena.g_scalars_3,
                        g_arena.x_fp4, g_arena.x_sf,
                        g_arena.q_s_blk, g_arena.k_s_blk, g_arena.v_s_blk, g_arena.o_s_blk,
                        g_arena.kv_w_buf, g_arena.kv_buf,
                        g_arena.q_buf, g_arena.k_buf, g_arena.v_buf, g_arena.o_buf, g_arena.s_cache,
                        attn_out, B, S, M, M_padded);
        if (cudaStreamEndCapture(g_s0, &graph) == cudaSuccess && graph != nullptr) {
            cudaGraphExec_t exec = nullptr;
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                graph_tbl_insert(gkey, exec);
                g_mru_key = gkey;
                g_mru_exec = exec;
                g_mru_valid = true;
            }
            cudaGraphDestroy(graph);
        }
    }
}
"""

_PYWRAP_SRC = r"""
#include <Python.h>
#include <torch/csrc/autograd/python_variable.h>
#include <ATen/ATen.h>
#include <cstdint>
#include <unordered_map>

extern "C" void launch_full_layer_arena(
    const void* hidden_states, const void* input_ln_w,
    const void* cos_ptr, const void* sin_ptr,
    const void* mask_ptr, int64_t mask_n_u4,
    const void* qw, const void* qs, float q_g_scale,
    const void* kw, const void* ks, float k_g_scale,
    const void* vw, const void* vs, float v_g_scale,
    const void* ow, const void* os, float o_g_scale,
    const void* q_norm_w, const void* k_norm_w,
    void* attn_out,
    int B, int S, int M, int M_padded, float eps
);

struct OutEntry {
    at::Tensor storage_t;
    PyObject* py_ret = nullptr;
    void* ptr = nullptr;
};

static constexpr int OUT_CAP = 32;
static uint64_t g_out_keys[OUT_CAP] = {};
static OutEntry g_out_vals[OUT_CAP];
static int g_out_cnt = 0;
static uint64_t g_last_out_key = 0;
static OutEntry* g_last_out_entry = nullptr;

static inline float fast_as_float(PyObject* o) {
    if (PyFloat_CheckExact(o)) return static_cast<float>(PyFloat_AS_DOUBLE(o));
    return static_cast<float>(PyFloat_AsDouble(o));
}

static PyObject* run_fast(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 20) {
        PyErr_SetString(PyExc_TypeError, "run_fast expects exactly 20 positional arguments");
        return nullptr;
    }
    const at::Tensor& hs  = THPVariable_Unpack(args[0]);
    const at::Tensor& cos = THPVariable_Unpack(args[1]);
    const at::Tensor& sin = THPVariable_Unpack(args[2]);
    const at::Tensor& msk = THPVariable_Unpack(args[3]);
    const at::Tensor& lnw = THPVariable_Unpack(args[4]);
    const at::Tensor& qw  = THPVariable_Unpack(args[5]);
    const at::Tensor& qs  = THPVariable_Unpack(args[6]);
    float q_gs            = fast_as_float(args[7]);
    const at::Tensor& kw  = THPVariable_Unpack(args[8]);
    const at::Tensor& ks  = THPVariable_Unpack(args[9]);
    float k_gs            = fast_as_float(args[10]);
    const at::Tensor& vw  = THPVariable_Unpack(args[11]);
    const at::Tensor& vs  = THPVariable_Unpack(args[12]);
    float v_gs            = fast_as_float(args[13]);
    const at::Tensor& ow  = THPVariable_Unpack(args[14]);
    const at::Tensor& os  = THPVariable_Unpack(args[15]);
    float o_gs            = fast_as_float(args[16]);
    const at::Tensor& qnw = THPVariable_Unpack(args[17]);
    const at::Tensor& knw = THPVariable_Unpack(args[18]);
    float eps             = fast_as_float(args[19]);

    int B = static_cast<int>(hs.size(0));
    int S = static_cast<int>(hs.size(1));
    int M = B * S;
    int M_padded = ((M + 127) / 128) * 128;
    int dev_idx = hs.device().index();

    uint64_t out_key = (static_cast<uint64_t>(dev_idx & 0xFF) << 48)
                     | (static_cast<uint64_t>(B & 0xFFFFFF) << 24)
                     | static_cast<uint64_t>(S & 0xFFFFFF);

    OutEntry* oe = nullptr;
    if (__builtin_expect(g_last_out_entry != nullptr && g_last_out_key == out_key, 1)) {
        oe = g_last_out_entry;
    } else {
        for (int i = 0; i < g_out_cnt; ++i) {
            if (g_out_keys[i] == out_key) { oe = &g_out_vals[i]; break; }
        }
        if (oe == nullptr) {
            int slot = (g_out_cnt < OUT_CAP) ? g_out_cnt++ : (OUT_CAP - 1);
            OutEntry& e = g_out_vals[slot];
            if (e.py_ret) { Py_DECREF(e.py_ret); e.py_ret = nullptr; }
            auto opts = hs.options().dtype(at::kBFloat16).requires_grad(false);
            if (M_padded == M) {
                e.storage_t = at::empty({B, S, 5120}, opts);
                e.ptr = e.storage_t.data_ptr();
                e.py_ret = THPVariable_Wrap(e.storage_t);
            } else {
                e.storage_t = at::empty({M_padded, 5120}, opts);
                e.ptr = e.storage_t.data_ptr();
                at::Tensor view_t = e.storage_t.narrow(0, 0, M).view({B, S, 5120});
                e.py_ret = THPVariable_Wrap(view_t);
            }
            g_out_keys[slot] = out_key;
            oe = &e;
        }
        g_last_out_key = out_key;
        g_last_out_entry = oe;
    }

    int64_t mask_n_u4 = msk.numel() >> 3;
    launch_full_layer_arena(
        hs.data_ptr(), lnw.data_ptr(),
        cos.data_ptr(), sin.data_ptr(),
        msk.data_ptr(), mask_n_u4,
        qw.data_ptr(), qs.data_ptr(), q_gs,
        kw.data_ptr(), ks.data_ptr(), k_gs,
        vw.data_ptr(), vs.data_ptr(), v_gs,
        ow.data_ptr(), os.data_ptr(), o_gs,
        qnw.data_ptr(), knw.data_ptr(),
        oe->ptr,
        B, S, M, M_padded, eps
    );

    Py_INCREF(oe->py_ret);
    return oe->py_ret;
}

static PyMethodDef g_methods[] = {
    {"run_fast", reinterpret_cast<PyCFunction>(run_fast), METH_FASTCALL, "Single-C++-entry zero-alloc forward"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef g_module = {
    PyModuleDef_HEAD_INIT,
    "w15_a147_s1_ops",
    nullptr,
    -1,
    g_methods
};

PyMODINIT_FUNC PyInit_w15_a147_s1_ops(void) {
    return PyModule_Create(&g_module);
}
"""

_FAST_RUN = None


def _get_fast_run():
    global _FAST_RUN
    if _FAST_RUN is not None:
        return _FAST_RUN
    from torch.utils.cpp_extension import include_paths, library_paths

    h_cu = hashlib.sha256(_CUDA_SRC.encode()).hexdigest()[:16]
    h = hashlib.sha256((_CUDA_SRC + _PYWRAP_SRC).encode()).hexdigest()[:16]
    cache_dir = os.path.join(tempfile.gettempdir(), "w15_a147_s1_v2")
    os.makedirs(cache_dir, exist_ok=True)
    cu_path = os.path.join(cache_dir, f"ops_{h_cu}.cu")
    cu_obj = os.path.join(cache_dir, f"ops_{h_cu}.o")
    cpp_path = os.path.join(cache_dir, f"pywrap_{h}.cpp")
    cpp_obj = os.path.join(cache_dir, f"pywrap_{h}.o")
    so_path = os.path.join(cache_dir, f"w15_a147_s1_ops_{h}.so")
    if not os.path.exists(so_path):
        tmp_so = f"{so_path}.{os.getpid()}.tmp"
        if not os.path.exists(cu_obj):
            tmp_obj = f"{cu_obj}.{os.getpid()}.tmp"
            with open(cu_path, "w") as f:
                f.write(_CUDA_SRC)
            subprocess.check_call([
                "nvcc", "-O3", "-t", "8", "-std=c++17", "--expt-relaxed-constexpr",
                "-c", "-Xcompiler", "-fPIC",
                "-gencode", "arch=compute_120a,code=sm_120a",
                "-I/usr/local/cutlass/include",
                "-I/usr/local/cutlass/tools/util/include",
                cu_path, "-o", tmp_obj,
            ])
            os.replace(tmp_obj, cu_obj)
        with open(cpp_path, "w") as f:
            f.write(_PYWRAP_SRC)
        inc_flags = [f"-I{sysconfig.get_path('include')}"] + [f"-I{p}" for p in include_paths()]
        lib_flags = [f"-L{p}" for p in library_paths()]
        subprocess.check_call([
            "g++", "-O3", "-std=c++17", "-fPIC", "-c",
            *inc_flags,
            cpp_path, "-o", cpp_obj,
        ])
        subprocess.check_call([
            "g++", "-shared", "-fPIC",
            cu_obj, cpp_obj,
            *lib_flags,
            "-L/usr/local/cuda/lib64",
            "-Wl,-rpath," + ":".join(library_paths()),
            "-ltorch_python", "-ltorch_cpu", "-ltorch", "-lc10",
            "-lcudart", "-lcublasLt", "-lcuda",
            "-o", tmp_so,
        ])
        os.replace(tmp_so, so_path)
    spec = importlib.util.spec_from_file_location("w15_a147_s1_ops", so_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _FAST_RUN = mod.run_fast
    return _FAST_RUN


def run(
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    attention_mask: torch.Tensor,
    input_layernorm_weight: torch.Tensor,
    q_weight_fp4: torch.Tensor,
    q_scale: torch.Tensor,
    q_global_scale: float,
    k_weight_fp4: torch.Tensor,
    k_scale: torch.Tensor,
    k_global_scale: float,
    v_weight_fp4: torch.Tensor,
    v_scale: torch.Tensor,
    v_global_scale: float,
    o_weight_fp4: torch.Tensor,
    o_scale: torch.Tensor,
    o_global_scale: float,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    rms_norm_eps: float,
):
    fn = _FAST_RUN
    if fn is None:
        fn = _get_fast_run()
    return fn(
        hidden_states, cos, sin, attention_mask, input_layernorm_weight,
        q_weight_fp4, q_scale, q_global_scale,
        k_weight_fp4, k_scale, k_global_scale,
        v_weight_fp4, v_scale, v_global_scale,
        o_weight_fp4, o_scale, o_global_scale,
        q_norm_weight, k_norm_weight, rms_norm_eps,
    )
