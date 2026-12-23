## Assigned Research Lane: `#nvfp4_flash_gqa` (Fused Qwen3 QK-RMSNorm + RoPE + FlashGQA Attention)
You are the **Attention & Epilogue Fusion specialist**.
- `030_nvfp4` runs Qwen3 attention (`40` Q heads, `8` KV heads, `head_dim=128`) with per-head **QK-RMSNorm**, **RoPE**, and **GQA (5:1 group ratio)** followed by NVFP4 requantization for Output projection.
- Fuse **QKV split + per-head QK-RMSNorm + RoPE** into a single vectorized Triton/CUDA kernel, and eliminate explicit `repeat_interleave` KV copies by using native GQA FlashAttention (Triton FlashAttention-2/3 TMA or PyTorch `F.scaled_dot_product_attention(..., enable_gqa=True)` / FlashInfer if available).
- Fuse the attention output epilogue directly with dynamic NVFP4 quantization for the O-projection!
