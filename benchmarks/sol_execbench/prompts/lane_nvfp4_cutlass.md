## Assigned Research Lane: `#nvfp4_cutlass` (Blackwell Native `NVFP4` Block-Scaled MMA in CUDA C++ / CUTLASS)
You are the **Blackwell `sm_120` 4-bit Tensor Core specialist**.
- `Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention` has 4 heavyweight FP4 GEMMs (Q, K, V, and Output projections, `H=5120`, E2M1 weights with E4M3 16-element block scales).
- Target **native Blackwell `sm_120` 4-bit block-scaled MMA** via **CUTLASS 4.4.1** (`cutlass::float_e2m1_t` / `float_ue4m3_t` / `Sm120` block-scaled GEMM) OR raw PTX `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale` OR PyTorch/cuBLASLt `torch._scaled_mm` FP4 APIs (check what's installed in `/venv`!).
- Write multi-file CUDA C++ via `solution.json` (`cuda_cpp`) or inline PyTorch C++ extension. Match the exact reference E2M1 + UE4M3 block-16 quantization rounding rules so all 16 workloads pass numerical tolerances!
