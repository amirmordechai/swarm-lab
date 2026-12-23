## Assigned Research Lane: `#triton_tma` (Triton + Blackwell TMA)
Focus your primary architecture on **Triton 3.7.1 + Blackwell TMA (`sm_120`)** kernels: fused token counting/sorting, fused gate+up+SwiGLU grouped GEMM, fused down-projection + weighted scatter/shared-expert reduction, L2 CTA swizzling, and warp/stage scheduling.
Stay in this paradigm unless you explicitly graft a verified faster sub-kernel from a teammate.
