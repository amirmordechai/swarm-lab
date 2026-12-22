#!/usr/bin/env bash
# Unattended 100-Agent Adaptive-Wave Mega-Swarm on NVIDIA SOL-ExecBench:
#   Target: Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention (Qwen3-14B-NVFP4, B200 leaderboard #206)
#   Hardware: 2x NVIDIA RTX PRO 6000 Blackwell (`g4-standard-96`, FLEX_START, 9h max)
#
# Schedule (~6.6h total):
#   Stage 0 (~8m):   PyTorch Baseline + Naive 1-Shot
#   Wave A  (~90m):  Stage 1 (1x90m Serial on GPU 0) || Stage 2 (3x30m Indep) -> Stage 3 (3x30m Shared) on GPU 1
#   Stage 4 (~30m):  10 Shared-Board x 30m (1 static wave across GPUs 0,1)
#   Stage 5 (~255m): 100 Agents = 10 Adaptive Waves (10 x 25m each across GPUs 0,1) + Wave Director (4-3-2-1)
#
# Live GCS sync after EVERY stage AND every wave of Stage 5 -> ${GCS_BUCKET}/
# Auto-deletes VM via trap EXIT on completion!
set -uo pipefail

LOG="/opt/swarm_lab/suite_nvfp4_100.log"
exec > >(tee -a "$LOG") 2>&1

export GOOGLE_API_USE_CLIENT_CERTIFICATE="false"
export CLOUDSDK_CONTEXT_AWARE_USE_CLIENT_CERTIFICATE="false"

GCS_ROOT="${GCS_BUCKET:?Set GCS_BUCKET (e.g. gs://your-bucket/swarm_lab)}"
VM_NAME="$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/name 2>/dev/null || hostname -s)"
VM_ZONE="$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone 2>/dev/null | awk -F/ '{print $NF}')"
VM_ZONE="${VM_ZONE:-us-central1-b}"
PROB="Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention"
PROB_CONTAINER="/sol-execbench/data/benchmark/${PROB}"
ROOT="/opt/swarm_lab/runs_v4"
BASE_JSON="${ROOT}/baseline.json"

mkdir -p "${ROOT}" /tmp/swarm_gpu_locks/nvfp4/gpu0 /tmp/swarm_gpu_locks/nvfp4/gpu1

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

sync_gcs() {
  local src="$1"
  local dst="$2"
  log "Syncing ${src} -> ${dst}"
  env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage rsync -r "${src}" "${dst}" --quiet || true
}

cleanup_vm() {
  log "=== FINAL GCS SYNC + AUTO-DELETING VM ${VM_NAME} ==="
  sync_gcs "${ROOT}/s5_100agents_10waves" "${GCS_ROOT}/s5_100agents_10waves" || true
  env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage cp "${LOG}" "${GCS_ROOT}/suite_nvfp4_100.log" --quiet || true
  env -u GOOGLE_APPLICATION_CREDENTIALS gcloud compute instances delete "${VM_NAME}" \
    --zone="${VM_ZONE}" --project="${GOOGLE_CLOUD_PROJECT:?Set GOOGLE_CLOUD_PROJECT}" --quiet || true
}
trap cleanup_vm EXIT

run_docker() {
  local cname="$1"; shift
  local gpu_flag="$1"; shift
  sudo docker rm -f "$cname" >/dev/null 2>&1 || true
  local cred_args=()
  if [ -f /opt/swarm_lab/creds/sa.json ]; then
    cred_args=(-v /opt/swarm_lab/creds:/opt/swarm_lab/creds:ro -e GOOGLE_APPLICATION_CREDENTIALS=/opt/swarm_lab/creds/sa.json)
  fi
  sudo docker run --rm --name "$cname" --network=host --gpus "${gpu_flag}" --ipc=host --privileged \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v /opt/swarm_lab/SOL-ExecBench:/sol-execbench:ro \
    -v /opt/swarm_lab/code:/opt/swarm_lab/code:ro \
    -v "${ROOT}:${ROOT}" \
    -v /tmp/swarm_gpu_locks/nvfp4:/tmp/swarm_gpu_locks/nvfp4 \
    "${cred_args[@]}" \
    -e FLASHINFER_TRACE_DIR=/sol-execbench/data/flashinfer-trace \
    -e GOOGLE_API_USE_CLIENT_CERTIFICATE=false \
    -e GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT:?Set GOOGLE_CLOUD_PROJECT}" \
    -e GOOGLE_CLOUD_LOCATION=global \
    -w "${ROOT}" \
    swarm-pi:latest "$@"
}

# -------------------- STAGE 0: Baseline + Naive 1-Shot --------------------
log "=== STAGE 0: PyTorch Baseline + Naive 1-Shot (${PROB}) ==="
run_docker nv_base '"device=0"' python3 /opt/swarm_lab/code/eval_kernel.py \
  --problem-dir "${PROB_CONTAINER}" \
  --solution "${PROB_CONTAINER}/reference.py" \
  --mode baseline --skip-referee \
  --run-dir "${ROOT}/s0_base"
cp "${ROOT}/s0_base/baseline.json" "${BASE_JSON}"

run_docker nv_naive '"device=0"' python3 /opt/swarm_lab/code/run_naive.py \
  --problem-dir "${PROB_CONTAINER}" --run-dir "${ROOT}/s0_base" || true
sync_gcs "${ROOT}/s0_base" "${GCS_ROOT}/s0_base"

# -------------------- WAVE A: Stage 1 (GPU 0) || Stages 2 -> 3 (GPU 1) --------------------
log "=== WAVE A: Stage 1 (1x90m GPU 0) || Stage 2 (3 Indep) -> Stage 3 (3 Shared) on GPU 1 ==="
(
  run_docker nv_s1 '"device=0"' python3 /opt/swarm_lab/code/run_multi.py \
    --benchmark sol_nvfp4 --mode serial --n-agents 1 --minutes 90 --max-usd 25 \
    --problem-dir "${PROB_CONTAINER}" --run-dir "${ROOT}/s1_1x90m" \
    --baseline-json "${BASE_JSON}" --gpus 0 --lock-dir /tmp/swarm_gpu_locks/nvfp4/gpu0 || true
  sync_gcs "${ROOT}/s1_1x90m" "${GCS_ROOT}/s1_1x90m"
) &
PID_S1=$!

(
  run_docker nv_s2 '"device=1"' python3 /opt/swarm_lab/code/run_multi.py \
    --benchmark sol_nvfp4 --mode indep --n-agents 3 --minutes 30 --max-usd 10 \
    --problem-dir "${PROB_CONTAINER}" --run-dir "${ROOT}/s2_3x30m_indep" \
    --baseline-json "${BASE_JSON}" --gpus 0 --lock-dir /tmp/swarm_gpu_locks/nvfp4/gpu1 || true
  sync_gcs "${ROOT}/s2_3x30m_indep" "${GCS_ROOT}/s2_3x30m_indep"

  run_docker nv_s3 '"device=1"' python3 /opt/swarm_lab/code/run_multi.py \
    --benchmark sol_nvfp4 --mode shared --n-agents 3 --minutes 30 --max-usd 10 \
    --problem-dir "${PROB_CONTAINER}" --run-dir "${ROOT}/s3_3x30m_shared" \
    --baseline-json "${BASE_JSON}" --gpus 0 --lock-dir /tmp/swarm_gpu_locks/nvfp4/gpu1 || true
  sync_gcs "${ROOT}/s3_3x30m_shared" "${GCS_ROOT}/s3_3x30m_shared"
) &
PID_S23=$!

wait "${PID_S1}" || true
wait "${PID_S23}" || true

# -------------------- STAGE 4: 10 Shared-Board x 30m --------------------
log "=== STAGE 4: 10 Shared-Board x 30m (GPUs 0,1) ==="
run_docker nv_s4 all python3 /opt/swarm_lab/code/run_multi.py \
  --benchmark sol_nvfp4 --mode shared --n-agents 10 --minutes 30 --max-usd 6 \
  --problem-dir "${PROB_CONTAINER}" --run-dir "${ROOT}/s4_10x30m_shared" \
  --baseline-json "${BASE_JSON}" --gpus 0,1 --lock-dir /tmp/swarm_gpu_locks/nvfp4 || true
sync_gcs "${ROOT}/s4_10x30m_shared" "${GCS_ROOT}/s4_10x30m_shared"

# -------------------- STAGE 5: 100 Agents = 10 Adaptive Waves (10 x 25m) + Wave Director --------------------
log "=== STAGE 5: 100 AGENTS (10 Adaptive Waves x 10 Agents x 25m + Wave Director) ==="
# Background GCS watcher syncs Stage 5 automatically after every single wave finishes!
(
  LAST_W=0
  while true; do
    sleep 45
    CUR_W=$(ls -1 "${ROOT}/s5_100agents_10waves"/_wave_*_done 2>/dev/null | wc -l || echo 0)
    if [ "${CUR_W}" -gt "${LAST_W}" ]; then
      LAST_W="${CUR_W}"
      sync_gcs "${ROOT}/s5_100agents_10waves" "${GCS_ROOT}/s5_100agents_10waves"
      env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage cp "${LOG}" "${GCS_ROOT}/suite_nvfp4_100.log" --quiet || true
    fi
  done
) &
PID_SYNC=$!

run_docker nv_s5 all python3 /opt/swarm_lab/code/run_multi.py \
  --benchmark sol_nvfp4 --mode adaptive_waves \
  --waves 10,10,10,10,10,10,10,10,10,10 \
  --minutes 25 --max-usd 3.25 \
  --problem-dir "${PROB_CONTAINER}" --run-dir "${ROOT}/s5_100agents_10waves" \
  --baseline-json "${BASE_JSON}" --gpus 0,1 --lock-dir /tmp/swarm_gpu_locks/nvfp4 || true

kill "${PID_SYNC}" >/dev/null 2>&1 || true
sync_gcs "${ROOT}/s5_100agents_10waves" "${GCS_ROOT}/s5_100agents_10waves"
log "=== ALL STAGES 0-5 (100-AGENT ADAPTIVE SWARM) COMPLETE! ==="
