## Assigned Research Lane: `#cute_hybrid` (CuTe DSL / cuTile / Hybrid Persistent Fusion)
Focus your primary architecture on **NVIDIA CuTe DSL / cuTile / hybrid PyTorch+CUDA+Triton fusion**: explore persistent kernels, overlapping shared-expert execution with routed-expert dispatch, zero-copy router-to-GEMM pipelines, or `torch._grouped_mm` paired with custom fused epilogues/prologues.
Aim for an orthogonal design that attacks overhead the pure Triton and pure CUTLASS lanes might miss.
