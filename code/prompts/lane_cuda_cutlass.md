## Assigned Research Lane: `#cuda_cutlass` (Raw CUDA C++ / CUTLASS 4.4)
Focus your primary architecture on **custom CUDA C++ / CUTLASS 4.4.1** (compiled via `solution.json` with `"languages": ["cuda_cpp"]` or `torch.utils.cpp_extension.load_inline`): warp-specialized kernels, shared-memory double buffering, CUTLASS grouped GEMM / epilogue fusion, vectorized `bfloat162` / `int4` loads, and zero-overhead C++ host dispatch.
Do **NOT** fall back to plain Triton unless grafting a single verified sub-kernel alongside your CUDA C++ core.
