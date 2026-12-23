## Assigned Research Lane: `#nvfp4_hybrid` (CuTe DSL / Persistent Multi-Stage Fusion & Zero-Alloc Pipeline)
You are the **End-to-End Pipeline & CuTe/Hybrid specialist**.
- Profile the exact stage-by-stage breakdown of `reference.py` across all 16 workloads (small vs large `batch_size × seq_len`) first.
- Combine the best available Blackwell primitives — e.g., **CuTe DSL / cuTile / cuBLASLt NVFP4** for the 4 projections + custom fused Triton/CUDA kernels for RMSNorm, QK-Norm, RoPE, and GQA — with pre-allocated persistent scratch buffers (zero `torch.empty` overhead inside the hot loop) and shape-adaptive dispatch across the 16 workloads.
