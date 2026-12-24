# One Research Agent vs. 150: When Agent Swarms Scale — and When They Collapse
### Breaking Sub-1ms (19.86×) on SOL-ExecBench (RTX PRO 6000)

> **Interactive Report & Traces:** Open [`docs/index.html`](docs/index.html) locally (or view all 8 per-experiment reports in [`docs/reports/`](docs/reports/)) · **Target Benchmark:** [NVIDIA SOL-ExecBench Kernel #206](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/206/B200)

We scaled autonomous research agents (`pi` + `Gemini 4 Neon`) from **1 serial agent** to **150 agents across 20 adaptive waves** on NVIDIA **SOL-ExecBench** (`Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention`, 524-line NVFP4 fused decoder layer) on a single **`g4-standard-96`** VM (96 vCPUs + 2× NVIDIA RTX PRO 6000 Blackwell) — cutting kernel latency from **19.5527 ms → 0.9844 ms (19.86×, Sub-1ms)**.

![150-Agent × 20-Wave Replay](docs/assets/03_swarm_150_waves.gif)

---

## Repository Structure

```text
.
├── core/                         # Benchmark-agnostic swarm engine
│   ├── run_agent.py              # Single pi + Gemini 4 Neon coding agent harness
│   ├── run_multi.py              # Parallel multi-agent / adaptive wave runner + Shared Message Board
│   ├── wave_director.py          # 1× Gemini 4 Neon Wave Director (adaptive lane planner)
│   ├── plot_curve.py             # Interactive HTML learning-curve + trace report generator
│   └── prompts/                  # Generic swarm prompts (base, anti-plateau, shared board)
├── benchmarks/                   # Pluggable benchmark adapters
│   ├── README.md                 # Guide: how to adapt swarm_lab to GPU MODE, Highload.fun, SAIR, etc.
│   └── sol_execbench/            # NVIDIA SOL-ExecBench adapter (Dockerfile, VM bootstrap, eval_kernel.py, prompts)
├── examples/                     # Ready-to-run scripts & winning solution from our study
│   ├── README.md                 # Step-by-step commands to reproduce Exps 1–7B
│   ├── run_exp1_2_3_4_serial_and_3agent.sh
│   ├── run_exp6_100agents_10waves.sh
│   ├── run_exp7_150agents_deep_vs_wide.sh
│   └── winning_solution/         # Verified 19.86× (0.9844 ms) kernel w14_a117 (2,947 lines CUDA/C++)
└── docs/                         # GitHub Pages interactive blog + assets + 8 clickable run reports
```

![Live 2-Agent Architecture Loop](docs/assets/04_architecture_loop.gif)

---

## Quickstart

1. **Set up the NVIDIA SOL-ExecBench container & dataset:** see [`benchmarks/sol_execbench/README.md`](benchmarks/sol_execbench/README.md)
2. **Verify our `19.86×` (`0.9844 ms`) kernel or reproduce our experiments:** see [`examples/README.md`](examples/README.md)
3. **Adapt `swarm_lab` to another autoresearch benchmark (GPU MODE, Highload.fun, SAIR, Optimization Arena):** see [`benchmarks/README.md`](benchmarks/README.md)

---

## License
Apache 2.0 — see [`LICENSE`](LICENSE).

## Disclaimer
Disclaimer: This code is provided "as-is" as a demonstration only to illustrate a potential solution. The code does not constitute a Google product or service of any kind, and Google offers no support, warranties, or liability of any kind with its regard. Whoever chooses to use this code accepts all responsibility related to it, including for its implementation, use, and ongoing maintenance. For the avoidance of doubt, this code is not eligible for the Google Open Source Software Vulnerability Rewards Program.
