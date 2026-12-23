# NVIDIA SOL-ExecBench Adapter (`benchmarks/sol_execbench/`)

Everything needed to run `swarm_lab` against NVIDIA's official **SOL-ExecBench** suite on Blackwell / Hopper GPUs.

## Contents
- `Dockerfile.swarm_pi` — thin layer on top of NVIDIA's official `sol-execbench:latest` image adding Node.js 22, `@mariozechner/pi-coding-agent`, and `google-genai`.
- `bootstrap_vm.sh` — full setup script for a `g4-standard-96` VM (96 vCPUs + 2× NVIDIA RTX PRO 6000 Blackwell, DWS Flex-Start): installs Docker + NVIDIA Container Toolkit, clones `NVIDIA/SOL-ExecBench`, builds `swarm-pi:latest`, and downloads all 235 benchmark problems.
- `eval_kernel.py` — serialized GPU `flock` evaluator running:
  1. All 16 public workload shapes via `sol-execbench` (~25s on RTX PRO 6000)
  2. Unseen hidden `seed=999` numerical generalization check
  3. Independent LLM Kernel Referee anti-cheat inspection
  4. Automatic posting of verified winners to the Shared Message Board (`/shared/`)
- `run_naive.py` — 1-shot baseline generator (`Gemini 4 Neon` single call without iteration).
- `prompts/` — SOL-ExecBench NVFP4 / CUTLASS / Triton / FlashGQA / CuTe lane prompts.
