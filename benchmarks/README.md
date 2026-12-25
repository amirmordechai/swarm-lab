# Pluggable Benchmarks (`benchmarks/`)

`swarm_lab` separates the **benchmark-agnostic swarm engine** (`core/`) from **benchmark adapters** (`benchmarks/<name>/`). This makes it straightforward to point the exact same Solo / Fleet / Swarm / Adaptive Wave Relay engine at any verifiable autoresearch benchmark — such as **GPU MODE**, **Highload.fun**, the **SAIR Mathematics Distillation Challenge**, **Optimization Arena**, or your own internal harness.

---

## Included Benchmarks

| Benchmark | Folder | Target Metric | Verification Gate |
| :--- | :--- | :--- | :--- |
| **NVIDIA SOL-ExecBench** | [`benchmarks/sol_execbench/`](sol_execbench/) | Kernel runtime (`ms`, lower is better) & speedup (`×` over PyTorch reference) | All 16/16 public workload shapes + unseen hidden `seed=999` + independent LLM Kernel Referee |

---

## How to Adapt `swarm_lab` to a New Benchmark (3-Piece Interface)

Create a new folder `benchmarks/<your_benchmark>/` containing three pieces:

### 1. Deterministic Evaluator (`eval.py`)
Write a CLI script invoked by each research agent via bash (e.g. `python3 /opt/swarm_lab/benchmarks/<your_benchmark>/eval.py --candidate <path>`).

Your evaluator should:
1. **Serialize hardware access** if measuring latency/throughput (e.g., `fcntl.flock` per GPU or pinned CPU cores so parallel agents compile/think simultaneously while benchmarking one candidate at a time).
2. **Enforce full workload completion & anti-cheat checks** (verify `passed == expected_total` and `exit_code == 0`, plus hidden test inputs/seeds and an independent LLM Referee) *before* awarding a score.
3. **Append one JSON record to `attempts.jsonl`** and print a clean summary to stdout so the agent and Wave Director can parse it:

```json
{
  "step": 246,
  "agent_id": "w15_a147",
  "status": "PASS",
  "passed": 16,
  "total": 16,
  "speedup": 21.94,
  "geomean_ms": 0.8921,
  "label": "v2 1-launch 0spill persistent-320t S1 + inline graph-tbl",
  "hidden_seed_ok": true
}
```

When `status == "PASS"` beats a threshold or sets a new record, copy the verified artifact to `/shared/kernels/` and append a one-line entry to `/shared/leaderboard.md` so live teammates and the Wave Director immediately see it.

### 2. Domain Prompts (`prompts/`)
Add a `prompts/` folder with:
- `base.md` — task specification, exact evaluator command, hardware specs, and rules against reward hacking.
- `lane_*.md` — 3–5 distinct research-angle starting prompts.

### 3. Execution Environment (`Dockerfile` or Setup Script)
Provide a `Dockerfile` (or VM setup script) that installs your benchmark's toolchain/verifier alongside:
- **Google Antigravity CLI (`agy`)** (or any CLI agent supported by `core/run_agent.py --backend agy|pi`)
- Python 3 + `google-genai`

Then point `core/run_agent.py` or `core/run_multi.py` at your new `prompts/` and `eval.py` — no changes to the Shared Message Board, Wave Director (`core/wave_director.py`), or HTML report generator (`core/plot_curve.py`) are required.
