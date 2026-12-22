# swarm_lab — Scaling Coding Swarms to 150 Agents on SOL-ExecBench (RTX PRO 6000)

> **Interactive Report & Per-Experiment Learning Curves:** Open [`docs/index.html`](docs/index.html) (or enable GitHub Pages on `main / docs` to view live).

We scaled autonomous CUDA coding agents (`pi` + `Gemini 4 Neon`) from **1 serial agent** to **3-agent isolated vs. shared teams** to **150 agents across 20 adaptive waves** on NVIDIA **SOL-ExecBench** (`Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention`, 524-line Qwen3-14B NVFP4 fused decoder layer) running on **NVIDIA RTX PRO 6000 Blackwell** — driving kernel latency from **19.5527 ms → 0.9844 ms (19.86×, Sub-1ms)**.

![Live 2-Agent Architecture Loop](docs/assets/01_architecture_loop.gif)

## Scaling Highlights

| Experiment | Configuration | Best Verified Kernel | Valid / Evals | API Spend |
| :--- | :--- | :---: | :---: | :---: |
| **Exp 0** | PyTorch Reference / Naive 1-Shot | `1.00×` (`19.5527 ms`) / `FAIL` | 16/16 / 0/16 | `$0.42` |
| **Exp 1** | 1 Agent × 90m (Serial) | `16.42×` (`1.1905 ms`) | 6 / 16 | `$9.48` |
| **Exp 2** | 1 Agent × 180m (Serial) | `16.66×` (`1.1733 ms`) | 4 / 14 | `$19.10` |
| **Exp 3** | 3 Independent × 60m | `16.02×` (`1.2208 ms`) | 7 / 25 | `$20.77` |
| **Exp 4** | 3 Shared Message Board × 60m | `16.18×` (`1.2082 ms`) | **21 / 34** (`3×` valid throughput) | `$25.26` |
| **Exp 5** | 10 Shared Message Board × 30m (1 Wave) | `10.86×` (`1.8012 ms`) | 2 / 40 | `$38.51` |
| **Exp 6** | 100 Agents — 10 Adaptive Waves (10×25m) | `19.49×` (`1.0033 ms`) | 45 / 125 | `$254.63` |
| **Exp 7A** | 150 Agents — Wide Ext. (+5 Waves × 10×25m) | `19.49×` (`1.0033 ms`) | +15 / 21 (60/146) | `+$97.97` (`$352.60`) |
| **Exp 7B ★** | **150 Agents — Deep Relay (+10 Waves × 5×25m)** | **`19.86×` (`0.9844 ms`, Sub-1ms!)** | **+20 / 38 (65/163)** | **`+$110.65` (`$365.28`)** |

![150-Agent × 20-Wave Replay](docs/assets/04_swarm_150_waves.gif)

---

## Repository Layout

```text
.
├── code/
│   ├── Dockerfile.swarm_pi        # NVIDIA sol-execbench:latest + Node 22 + pi + google-genai
│   ├── bootstrap_vm.sh            # End-to-end GPU VM setup (Docker, NVIDIA toolkit, SOL-ExecBench)
│   ├── run_agent.py               # Single pi + Gemini 4 Neon coding agent harness
│   ├── run_multi.py               # Parallel multi-agent / adaptive wave runner + Shared Message Board
│   ├── wave_director.py           # 1× Gemini 4 Neon Wave Director (adaptive lane planner)
│   ├── eval_kernel.py             # Serialized GPU flock evaluator + hidden seed=999 + LLM Referee
│   ├── plot_curve.py              # Interactive HTML learning-curve + trace report generator
│   ├── prompts/                   # Modular agent prompts (base, anti-plateau, shared board, lanes)
│   └── run_suite_nvfp4_*.sh       # Reproducible suite launch scripts (Exps 0–7B)
├── winning_solution/              # Verified 19.86× (0.9844 ms) kernel w14_a117 (2,947 lines CUDA/C++)
│   ├── kernel.h
│   ├── kernel.cu
│   ├── main.cpp
│   └── w14_a117_solution.json
└── docs/                          # GitHub Pages interactive report + all 8 clickable run reports
    ├── index.html
    ├── assets/
    └── reports/
```

---

## Quickstart: Reproduce on Any NVIDIA Blackwell / Hopper GPU

### Prerequisites
- Linux machine with an NVIDIA GPU (tested on **NVIDIA RTX PRO 6000 Blackwell 96GB**, CUDA 13.1 driver)
- Docker + NVIDIA Container Toolkit
- Google Cloud credentials (`GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION=global`) or Gemini API key configured for `google-genai` and `@mariozechner/pi-coding-agent`

### 1. Build the Container & Download SOL-ExecBench
```bash
export GOOGLE_CLOUD_PROJECT="your-gcp-project-id"
export GOOGLE_CLOUD_LOCATION="global"

# Clone NVIDIA SOL-ExecBench and build the base + swarm-pi images
git clone --depth 1 https://github.com/NVIDIA/SOL-ExecBench.git /opt/swarm_lab/SOL-ExecBench
docker build -t sol-execbench:latest -f /opt/swarm_lab/SOL-ExecBench/docker/Dockerfile /opt/swarm_lab/SOL-ExecBench
docker build -t swarm-pi:latest -f code/Dockerfile.swarm_pi code/

# Download the 235-problem SOL-ExecBench dataset
mkdir -p /opt/swarm_lab/SOL-ExecBench/data/flashinfer-trace
docker run --rm   -v /opt/swarm_lab/SOL-ExecBench:/sol-execbench   -e FLASHINFER_TRACE_DIR=/sol-execbench/data/flashinfer-trace   -w /sol-execbench swarm-pi:latest   python /sol-execbench/scripts/download_solexecbench.py
```

### 2. Verify Our Winning `19.86×` (`0.9844 ms`) Kernel Locally
```bash
docker run --rm --gpus all --ipc=host --privileged   -v /opt/swarm_lab/SOL-ExecBench:/sol-execbench   -v "$(pwd)/winning_solution:/winning:ro"   -e FLASHINFER_TRACE_DIR=/sol-execbench/data/flashinfer-trace   swarm-pi:latest   sol-execbench /sol-execbench/data/flashinfer-trace/problems/Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention   --solution /winning/w14_a117_solution.json --json
```

### 3. Run a Single Agent or a Shared-Board Adaptive Wave Swarm
```bash
# Single 90-minute serial agent
docker run --rm --network=host --gpus all --ipc=host --privileged   -v /opt/swarm_lab/SOL-ExecBench:/sol-execbench   -v "$(pwd)/code:/opt/swarm_lab/code:ro"   -v "$(pwd)/runs:/opt/swarm_lab/runs"   -e FLASHINFER_TRACE_DIR=/sol-execbench/data/flashinfer-trace   -e GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT}"   -e GOOGLE_CLOUD_LOCATION="global"   swarm-pi:latest   python3 /opt/swarm_lab/code/run_agent.py     --problem Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention     --run-dir /opt/swarm_lab/runs/my_solo_run     --budget-min 90 --max-usd 30

# Adaptive Wave Swarm (e.g., 5 waves × 5 agents with Shared Message Board + LLM Wave Director)
docker run --rm --network=host --gpus all --ipc=host --privileged   -v /opt/swarm_lab/SOL-ExecBench:/sol-execbench   -v "$(pwd)/code:/opt/swarm_lab/code:ro"   -v "$(pwd)/runs:/opt/swarm_lab/runs"   -e FLASHINFER_TRACE_DIR=/sol-execbench/data/flashinfer-trace   -e GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT}"   -e GOOGLE_CLOUD_LOCATION="global"   swarm-pi:latest   python3 /opt/swarm_lab/code/run_multi.py     --problem Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention     --run-dir /opt/swarm_lab/runs/my_wave_swarm     --waves 5 --wave-size 5 --wave-minutes 25     --shared-board --wave-director llm
```

### 4. Generate Interactive HTML Report
```bash
python3 code/plot_curve.py --run-dir runs/my_wave_swarm
```

---

## License
Apache 2.0 — see [`LICENSE`](LICENSE).
