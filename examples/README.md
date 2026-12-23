# Reproducing Our SOL-ExecBench Experiments (`examples/`)

This folder contains the exact launch scripts and verified winning kernel from our **1-agent → 150-agent** scaling study on `Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention` (NVIDIA RTX PRO 6000 Blackwell).

## 1. Verify Our Winning `19.86×` (`0.9844 ms`, Sub-1ms) Kernel

```bash
docker run --rm --gpus all --ipc=host --privileged \
  -v /opt/swarm_lab/SOL-ExecBench:/sol-execbench \
  -v "$(pwd)/examples/winning_solution:/winning:ro" \
  -e FLASHINFER_TRACE_DIR=/sol-execbench/data/flashinfer-trace \
  swarm-pi:latest \
  sol-execbench /sol-execbench/data/flashinfer-trace/problems/Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention \
  --solution /winning/w14_a117_solution.json --json
```

## 2. Run the Experiment Suites

Set your GCP project and optional GCS sync bucket first:
```bash
export GOOGLE_CLOUD_PROJECT="your-gcp-project-id"
export GOOGLE_CLOUD_LOCATION="global"
export GCS_BUCKET="gs://your-bucket/swarm_lab"
```

| Script | Experiments Executed | Measured Peak |
| :--- | :--- | :---: |
| [`run_exp1_2_3_4_serial_and_3agent.sh`](run_exp1_2_3_4_serial_and_3agent.sh) | `1×180m` Serial vs. `3×60m` Independent (Fleet) vs. `3×60m` Shared Message Board (Swarm) | `16.66×` (`1.1733 ms`) / `3×` valid throughput on Shared |
| [`run_exp6_100agents_10waves.sh`](run_exp6_100agents_10waves.sh) | `1×90m`, `10×30m` Static Wave, and **100 Agents — 10 Adaptive Waves × 10** | `19.49×` (`1.0033 ms`) |
| [`run_exp7_150agents_deep_vs_wide.sh`](run_exp7_150agents_deep_vs_wide.sh) | **150 Agents** — Wide (`+5×10`) vs. **Deep Relay (`+10×5`)** built on the 100-agent board | **`19.86×` (`0.9844 ms`, Sub-1ms ★)** |

## 3. Run a Single Custom Swarm Locally (Without GCS)

```bash
# 5 adaptive waves × 5 agents with Shared Message Board + LLM Wave Director
docker run --rm --network=host --gpus all --ipc=host --privileged \
  -v /opt/swarm_lab/SOL-ExecBench:/sol-execbench \
  -v "$(pwd)/core:/opt/swarm_lab/code:ro" \
  -v "$(pwd)/benchmarks/sol_execbench/eval_kernel.py:/opt/swarm_lab/code/eval_kernel.py:ro" \
  -v "$(pwd)/benchmarks/sol_execbench/prompts:/opt/swarm_lab/code/benchmarks/sol_execbench/prompts:ro" \
  -v "$(pwd)/runs:/opt/swarm_lab/runs" \
  -e FLASHINFER_TRACE_DIR=/sol-execbench/data/flashinfer-trace \
  -e GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT}" \
  -e GOOGLE_CLOUD_LOCATION="global" \
  swarm-pi:latest \
  python3 /opt/swarm_lab/code/run_multi.py \
    --problem Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention \
    --run-dir /opt/swarm_lab/runs/my_wave_swarm \
    --waves 5 --wave-size 5 --wave-minutes 25 \
    --shared-board --wave-director llm
```
