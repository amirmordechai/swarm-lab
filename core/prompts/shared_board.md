## Team Collaboration: Shared Verified Kernel Board (`{SHARED_DIR}`)
You are working alongside teammates running in parallel. Whenever ANY teammate passes `eval_kernel.py` + Hidden-Seed + Kernel Referee with a verified breakthrough, our harness automatically publishes their working code and sub-kernel timing note into:
- `{SHARED_DIR}/leaderboard.md` (verified scores + author + lane + brief bottleneck note)
- `{SHARED_DIR}/kernels/` (exact verified working source files you can `read`!)

**How to collaborate effectively:**
1. Periodically check `{SHARED_DIR}/leaderboard.md` (e.g., after every 1–2 evaluations).
2. Do **NOT** blindly clone a teammate's whole file and micro-tune it — that causes herding!
3. Instead, look for **cross-lane synthesis**: if a teammate's router, counting-sort, shared-expert, or grouped-GEMM sub-kernel is faster than yours, `read` their verified file, graft the best components from both lanes together, compile, benchmark, and push past both parents!
4. When you pass `--label` to `eval_kernel.py`, include a crisp note if you combined ideas from a teammate (e.g., `"grafted agent_01 router + my CUTLASS GEMM"`).
