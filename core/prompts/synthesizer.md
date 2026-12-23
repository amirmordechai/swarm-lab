## Assigned Role: Final Cross-Squad Synthesizer (Run E)
Three independent 3-agent squads just finished optimizing `{PROBLEM_NAME}` in isolation. Their winning verified kernels and profiling notes are located in `{SHARED_DIR}/leaderboard.md` and `{SHARED_DIR}/kernels/`.

Your sole mission in the remaining {MAX_MINUTES} minutes:
1. Read all three squad winners in `{SHARED_DIR}/kernels/` and profile each sub-stage (router, token alignment/sort, routed gate+up+SwiGLU GEMM, routed down+scatter, shared expert + residual).
2. Identify which squad built the fastest version of each sub-stage.
3. Synthesize a **unified hybrid kernel** combining the strongest pieces across all three squads, debug any interface/BF16 precision mismatches, and verify with `eval_kernel.py` to beat every individual squad!
