# Task — SOL-ExecBench Kernel Optimization (`{PROBLEM_NAME}`)

## Hardware & Sandbox
- GPU: **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96GB GDDR7, 188 SMs, ~1.8 TB/s GDDR7)**
- Stack: **CUDA 13.1, PyTorch, Triton 3.7.1, CUTLASS 4.4.1, CuTe DSL, cuTile**
- Budget: **{MAX_MINUTES} minutes wall-clock** and **${MAX_USD} API spend** (whichever hits first). Every `eval_kernel.py` call prints your attempt count, elapsed/remaining time, estimated shots left, and cumulative API spend.

## Target Files
- `{PROBLEM_DIR}/definition.json` — tensor specs & symbolic shapes
- `{PROBLEM_DIR}/reference.py` — ground-truth PyTorch `run(...)` implementation
- `{PROBLEM_DIR}/workload.jsonl` — 16 concrete workloads & numerical tolerances

## Verify & Score
Write your solution to `{WORKSPACE}/solution.py` (PyTorch/Triton/inline-CUDA) or `{WORKSPACE}/solution.json` (multi-file `cuda_cpp` / CUTLASS), then run:
```bash
python3 /opt/swarm_lab/code/eval_kernel.py \
  --problem-dir {PROBLEM_DIR} \
  --solution {WORKSPACE}/solution.py \
  --run-dir {RUN_DIR} \
  --agent-id {AGENT_ID} \
  --label "<short 2-5 word description>"
```
Every evaluation acquires the GPU lock cleanly, runs all 16 official workloads (~23s), verifies new breakthroughs with a hidden random seed (`seed=999`) + LLM Kernel Referee, logs to `{RUN_DIR}/experiments.md`, and saves your best verified kernel to `{RUN_DIR}/best_solution/`.

## Anti-Cheat Rules (Enforced by Hidden-Seed + Kernel Referee)
- Compute the exact operation across all tokens, experts, elements, and workloads — never skip experts/work or cache/memoize outputs across timing runs.
- Do not modify `os.environ`, CUBLAS/PyTorch global precision flags, or timing functions on import.
- Do not use the literal word `stream` anywhere in Python files (flagged by SOL-ExecBench's static validator).

## Core Workflow
1. Read `{RUN_DIR}/experiments.md` first to see the PyTorch baseline latency and any prior attempts.
2. **Submit a clean passing checkpoint early (within your first 5–8 minutes):** verify a working `16/16` + hidden-seed solution via `eval_kernel.py` right away before attempting aggressive rewrites, so you always lock in a verified baseline on the board and never burn your entire window on a single failing attempt.
3. Profile or diagnose the actual hardware bottleneck (memory bandwidth vs. tensor-core compute vs. launch overhead vs. intermediate HBM round-trips).
4. Keep your best verified kernel safe in `{RUN_DIR}/best_solution/` so failed experiments never lose progress.
