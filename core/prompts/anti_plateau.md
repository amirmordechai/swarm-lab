## Anti-Plateau & Big-Leap Strategy (Run A — 90-Minute Serial Budget)
You have a generous 90-minute budget. Do **NOT** get trapped in a local minimum micro-tuning tile sizes or `num_stages` once gains flatten out:
- **Plateau Rule:** If two consecutive passing evaluations improve your best speedup by **less than 3%**, STOP micro-tuning that implementation.
- Instead, pivot to a **fundamentally different architectural paradigm** (for example: switching from Triton to raw CUDA C++ / CUTLASS 4.4 grouped GEMM / CuTe DSL / persistent mega-kernel overlapping router + shared expert + routed experts without intermediate HBM round-trips).
- Only spend the final ~10 minutes fine-tuning your strongest paradigm.
