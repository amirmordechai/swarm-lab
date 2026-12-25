# Reproducing Our SOL-ExecBench Experiments (`examples/`)

This folder contains the exact launch scripts and verified `16/16` winning kernel from our **1-agent → 150-agent** Google Antigravity CLI (`agy`) scaling study on `Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention` (NVIDIA RTX PRO 6000 Blackwell).

## 1. Verify Our Winning `0.8921 ms` (`21.94×`) Kernel (16/16 Pass)

```bash
docker run --rm --gpus all --ipc=host --privileged \
  -v /opt/swarm_lab/SOL-ExecBench:/sol-execbench \
  -v "$(pwd)/examples/winning_solution:/winning:ro" \
  -e FLASHINFER_TRACE_DIR=/sol-execbench/data/flashinfer-trace \
  swarm-agy:latest \
  sol-execbench /sol-execbench/data/flashinfer-trace/problems/Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention \
  --solution /winning/step_246_w15_a147_solution.py --json
```

## 2. Run the Experiment Suites

Set your GCP project and optional GCS sync bucket first:
```bash
export GOOGLE_CLOUD_PROJECT="your-gcp-project-id"
export GOOGLE_CLOUD_LOCATION="global"
export GCS_BUCKET="gs://your-bucket/swarm_lab"
```

| Script | Experiments Executed | Measured Best Runtime (`16/16`) |
| :--- | :--- | :---: |
| [`run_exp_vm1_solo_fleet_swarm_and_wide150.sh`](run_exp_vm1_solo_fleet_swarm_and_wide150.sh) | `1×180m` Solo (`1.04 ms`), `3×60m` Fleet (`1.34 ms`), `3×60m` Shared (`1.18 ms`), and **150 Agents Wide Relay (`+5×10`)** | **`0.8921 ms` (`21.94×` ★)** |
| [`run_exp_vm2_flat_100waves_and_deep150.sh`](run_exp_vm2_flat_100waves_and_deep150.sh) | `10×30m` Flat Collapse (`1.70 ms`), **100 Agents — 10 Adaptive Waves (`0.9141 ms`)**, and **150 Agents Deep Relay (`+10×5`, `0.9093 ms`)** | `0.9093 ms` (`21.53×`) |

## 3. Run a Single Custom Swarm Locally (Without GCS)

```bash
# 5 adaptive waves × 10 agy agents with Shared Message Board + LLM Wave Director
docker run --rm --network=host --gpus all --ipc=host --privileged \
  -v /opt/swarm_lab/SOL-ExecBench:/sol-execbench \
  -v "$(pwd)/core:/opt/swarm_lab/code:ro" \
  -v "$(pwd)/benchmarks/sol_execbench/eval_kernel.py:/opt/swarm_lab/code/eval_kernel.py:ro" \
  -v "$(pwd)/benchmarks/sol_execbench/prompts:/opt/swarm_lab/code/benchmarks/sol_execbench/prompts:ro" \
  -v "$(pwd)/runs:/opt/swarm_lab/runs" \
  -e FLASHINFER_TRACE_DIR=/sol-execbench/data/flashinfer-trace \
  -e SWARM_AGENT_BACKEND="agy" \
  -e AGY_ADC_AUTH="true" \
  -e GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT}" \
  -e GOOGLE_CLOUD_LOCATION="global" \
  swarm-agy:latest \
  python3 /opt/swarm_lab/code/run_multi.py \
    --problem Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention \
    --run-dir /opt/swarm_lab/runs/my_wave_swarm \
    --waves 5 --wave-size 10 --wave-minutes 25 \
    --shared-board --wave-director llm
```
