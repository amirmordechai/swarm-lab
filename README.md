# One Research Agent vs. 150: When Agent Swarms Scale — and When They Collapse
### Breaking 0.90 ms (21.9×) on NVIDIA Speed-of-Light ExecBench

> **Live Interactive Report & Thinking Traces:** [Open Interactive Report](https://amirmordechai.github.io/swarm-lab/) (click **"Inspect All 7 Run Reports"** inside for every learning curve & thinking trace) · **Target Benchmark:** [NVIDIA SOL-ExecBench Kernel #206](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/206/B200)

Autonomous research swarms are unlocking real breakthroughs by pairing AI agents with fast, objective verification: the faster you can test an idea, the more shots on goal the swarm gets — and the faster discoveries compound. We put that to the test on **NVIDIA SOL-ExecBench** (`Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention`, 524-line Qwen3-14B NVFP4 fused decoder layer). Across 7 experiments, we ran **217 Gemini 4 Neon agents** (powered by **Google Antigravity CLI (`agy`)**), scaling from **1 agent to 150 across 15 adaptive waves** on a single `g4-standard-96` VM (96 vCPUs + 2× NVIDIA RTX PRO 6000 Blackwell) — slashing runtime from **19.57 ms to 0.89 ms (21.9× faster)** across all 16/16 workloads, with full code, interactive reports, and thinking traces included.

![150-Agent × 15-Wave Replay](docs/assets/04_swarm_150_waves.gif)

---

## Key Results (Lower Runtime is Better ↓ · All 16/16 Workloads Verified)

| Experiment | Structure | Best Runtime | Speedup | Verified `16/16` / Evals |
| :--- | :--- | :---: | :---: | :---: |
| **PyTorch Baseline** | Reference implementation | `19.57 ms` | `1.00×` | `16/16` |
| **Exp 5 (Collapse)** | 10 Agents × 30m (1 Flat Wave) | `1.70 ms` | `11.52×` | `1 / 32` |
| **Exp 3 (Fleet)** | 3 Independent × 60m | `1.34 ms` | `14.62×` | `6 / 25` |
| **Exp 4 (Swarm)** | 3 Shared Message Board × 60m | `1.18 ms` | `16.61×` | `15 / 28` |
| **Exp 2 (Solo)** | 1 Long Agent × 180m | `1.04 ms` | `18.90×` | `16 / 30` |
| **Exp 6 (100 Waves)** | 100 Agents — 10 Waves × 10 | `0.91 ms` | `21.42×` | `122 / 184` |
| **Exp 7B (150 Deep)** | +50 Agents — 10 Waves × 5 | `0.91 ms` | `21.53×` | `163 / 231` |
| **Exp 7A ★ (150 Wide)** | **+50 Agents — 5 Waves × 10** | **`0.89 ms`** | **`21.94×`** | **`175 / 248`** |

---

## Repository Structure

```text
.
├── core/                         # Benchmark-agnostic swarm engine
│   ├── run_agent.py              # Single agy/pi + Gemini 4 Neon research agent harness
│   ├── run_multi.py              # Parallel multi-agent / adaptive wave runner + Shared Message Board
│   ├── wave_director.py          # 1× Gemini 4 Neon Wave Director (adaptive lane planner)
│   ├── plot_curve.py             # Interactive HTML learning-curve + trace report generator
│   └── prompts/                  # Generic swarm prompts (base, anti-plateau, shared board)
├── benchmarks/                   # Pluggable benchmark adapters
│   ├── README.md                 # Guide: how to adapt swarm_lab to GPU MODE, Highload.fun, SAIR, etc.
│   └── sol_execbench/            # NVIDIA SOL-ExecBench adapter (Dockerfile.swarm_agy, VM bootstrap, eval_kernel.py, prompts)
├── examples/                     # Ready-to-run scripts & winning solution from our study
│   ├── README.md                 # Step-by-step commands to reproduce all 7 agy experiments
│   ├── run_exp_vm1_solo_fleet_swarm_and_wide150.sh
│   ├── run_exp_vm2_flat_100waves_and_deep150.sh
│   └── winning_solution/         # Verified 16/16 0.8921 ms (21.94×) kernel w15_a147 (4,896 lines CUDA/CUTLASS)
└── docs/                         # Interactive blog + assets + 7 clickable run reports
```

![Live 2-Agent Architecture Loop](docs/assets/05_architecture_loop.gif)

---

## Quickstart

1. **Set up the NVIDIA SOL-ExecBench + `agy` container & dataset:** see [`benchmarks/sol_execbench/README.md`](benchmarks/sol_execbench/README.md)
2. **Verify our `0.8921 ms` (`21.94×`) kernel or reproduce our experiments:** see [`examples/README.md`](examples/README.md)
3. **Adapt `swarm_lab` to another autoresearch benchmark (GPU MODE, Highload.fun, SAIR, Optimization Arena):** see [`benchmarks/README.md`](benchmarks/README.md)

---

## License
Apache 2.0 — see [`LICENSE`](LICENSE).

## Disclaimer
Disclaimer: This code is provided "as-is" as a demonstration only to illustrate a potential solution. The code does not constitute a Google product or service of any kind, and Google offers no support, warranties, or liability of any kind with its regard. Whoever chooses to use this code accepts all responsibility related to it, including for its implementation, use, and ongoing maintenance. For the avoidance of doubt, this code is not eligible for the Google Open Source Software Vulnerability Rewards Program.
