# NVIDIA SOL-ExecBench Adapter (`benchmarks/sol_execbench/`)

Everything needed to run `swarm_lab` with **Google Antigravity CLI (`agy`)** + **`Gemini 4 Neon`** against NVIDIA's official **SOL-ExecBench** suite on Blackwell / Hopper GPUs.

## Contents
- `Dockerfile.swarm_agy` — thin layer on top of NVIDIA's official `sol-execbench:latest` image adding the native `agy` CLI binary and `google-genai`.
- `bootstrap_vm_agy.sh` — full setup script for a `g4-standard-96` VM (96 vCPUs + 2× NVIDIA RTX PRO 6000 Blackwell, DWS Flex-Start): installs Docker + NVIDIA Container Toolkit, clones `NVIDIA/SOL-ExecBench`, builds `swarm-agy:latest`, verifies `agy` ADC authentication, and downloads all 235 benchmark problems.
- `eval_kernel.py` — serialized GPU `flock` evaluator enforcing full workload completion (`passed == expected_total` and `exit_code == 0`):
  1. All 16/16 public workload shapes via `sol-execbench` (~25s on RTX PRO 6000)
  2. Unseen hidden `seed=999` numerical generalization check
  3. Independent LLM Kernel Referee anti-cheat inspection
  4. Automatic posting of verified winners to the Shared Message Board
- `run_naive.py` — 1-shot baseline generator (`Gemini 4 Neon` single call without iteration).
- `prompts/` — SOL-ExecBench NVFP4 / CUTLASS / Triton / FlashGQA / CuTe lane prompts.
