#!/usr/bin/env bash
# Unattended AGY Suite VM 1 on NVIDIA SOL-ExecBench:
#   Agent: Google Antigravity CLI (`agy` + `gemini-4-neon-medium` + `AGY_ADC_AUTH=true`)
#   Target: Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention (Qwen3-14B-NVFP4)
#   Hardware: 2x NVIDIA RTX PRO 6000 Blackwell (`g4-standard-96`, FLEX_START, 5h max)
#
# Schedule (~3.2h total wall-clock via dual-GPU parallel packing):
#   Stage 0 (~6m):   PyTorch Baseline + Naive 1-Shot -> s0_base
#   GPU 0 (~180m):   1 Long Agent x 180m Serial (max $30) -> s1_1x180m
#   GPU 1 (~150m):   3 Independent x 60m -> s2_3x60m_indep
#                    then 3 Shared Message Board x 60m -> s3_3x60m_shared
#                    then 10 Flat Shared x 30m -> s4_10x30m_shared
#
# Live GCS sync -> ${GCS_BUCKET}/
# Auto-deletes VM cleanly via trap EXIT using metadata instance/name!
set -uo pipefail

LOG="/opt/swarm_lab/suite_agy_vm1.log"
exec > >(tee -a "$LOG") 2>&1

export GOOGLE_API_USE_CLIENT_CERTIFICATE="false"
export CLOUDSDK_CONTEXT_AWARE_USE_CLIENT_CERTIFICATE="false"

GCS_ROOT="${GCS_BUCKET:?Set GCS_BUCKET (e.g. gs://your-bucket/swarm_lab)}"
VM_NAME="$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/name 2>/dev/null || hostname -s)"
VM_ZONE="$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone 2>/dev/null | awk -F/ '{print $NF}')"
VM_ZONE="${VM_ZONE:-us-central1-b}"
PROB="Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention"
PROB_CONTAINER="/sol-execbench/data/benchmark/${PROB}"
ROOT="/opt/swarm_lab/runs_v5_agy"
BASE_JSON="${ROOT}/baseline.json"

mkdir -p "${ROOT}" /tmp/swarm_gpu_locks/agy_vm1/gpu0 /tmp/swarm_gpu_locks/agy_vm1/gpu1

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

sync_gcs() {
  local src="$1"
  local dst="$2"
  log "Syncing ${src} -> ${dst}"
  env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage rsync -r "${src}" "${dst}" --quiet || true
}

cleanup_vm() {
  log "=== FINAL GCS SYNC + AUTO-DELETING VM ${VM_NAME} (zone=${VM_ZONE}) ==="
  for d in s0_base s1_1x180m s2_3x60m_indep s3_3x60m_shared s4_10x30m_shared; do
    [ -d "${ROOT}/${d}" ] && sync_gcs "${ROOT}/${d}" "${GCS_ROOT}/${d}" || true
  done
  env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage cp "${LOG}" "${GCS_ROOT}/suite_agy_vm1.log" --quiet || true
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
    -v /tmp/swarm_gpu_locks/agy_vm1:/tmp/swarm_gpu_locks/agy_vm1 \
    "${cred_args[@]}" \
    -e FLASHINFER_TRACE_DIR=/sol-execbench/data/flashinfer-trace \
    -e SWARM_AGENT_BACKEND=agy \
    -e AGY_ADC_AUTH=true \
    -e GOOGLE_API_USE_CLIENT_CERTIFICATE=false \
    -e GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT:?Set GOOGLE_CLOUD_PROJECT}" \
    -e GOOGLE_CLOUD_LOCATION=global \
    -w "${ROOT}" \
    swarm-agy:latest "$@"
}

# -------------------- STAGE 0: Baseline + Naive 1-Shot --------------------
log "=== STAGE 0: PyTorch Baseline + Naive 1-Shot (${PROB}) ==="
run_docker agy_base '"device=0"' python3 /opt/swarm_lab/code/eval_kernel.py \
  --problem-dir "${PROB_CONTAINER}" \
  --solution "${PROB_CONTAINER}/reference.py" \
  --mode baseline --skip-referee \
  --run-dir "${ROOT}/s0_base"
cp "${ROOT}/s0_base/baseline.json" "${BASE_JSON}"

run_docker agy_naive '"device=0"' python3 /opt/swarm_lab/code/run_naive.py \
  --problem-dir "${PROB_CONTAINER}" --run-dir "${ROOT}/s0_base" || true
sync_gcs "${ROOT}/s0_base" "${GCS_ROOT}/s0_base"

# Background live sync every 180s
(
  while true; do
    sleep 180
    for d in s1_1x180m s2_3x60m_indep s3_3x60m_shared s4_10x30m_shared; do
      [ -d "${ROOT}/${d}" ] && sync_gcs "${ROOT}/${d}" "${GCS_ROOT}/${d}" >/dev/null 2>&1 || true
    done
    env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage cp "${LOG}" "${GCS_ROOT}/suite_agy_vm1.log" --quiet >/dev/null 2>&1 || true
  done
) &
SYNC_PID=$!

# Track 1 (GPU 0): 1 Long AGY Agent x 180m Serial
(
  log "=== [GPU 0] Exp 2 (AGY): 1 Agent x 180m Serial (s1_1x180m) ==="
  run_docker agy_s1 '"device=0"' python3 /opt/swarm_lab/code/run_multi.py \
    --benchmark sol_nvfp4 --mode serial --n-agents 1 --minutes 180 --max-usd 30 \
    --problem-dir "${PROB_CONTAINER}" --problem-name "${PROB}" \
    --run-dir "${ROOT}/s1_1x180m" --gpus 0 \
    --lock-dir /tmp/swarm_gpu_locks/agy_vm1/gpu0 --baseline-json "${BASE_JSON}" || true
  sync_gcs "${ROOT}/s1_1x180m" "${GCS_ROOT}/s1_1x180m"
  log "=== [GPU 0] Exp 2 (1x180m) COMPLETE! ==="
) &
PID_GPU0=$!

# Track 2 (GPU 1): 3 Indep x 60m -> 3 Shared x 60m -> 10 Flat x 30m
(
  log "=== [GPU 1] Exp 3 (AGY): 3 Independent x 60m (s2_3x60m_indep) ==="
  run_docker agy_s2 '"device=1"' python3 /opt/swarm_lab/code/run_multi.py \
    --benchmark sol_nvfp4 --mode indep --n-agents 3 --minutes 60 --max-usd 10 \
    --problem-dir "${PROB_CONTAINER}" --problem-name "${PROB}" \
    --run-dir "${ROOT}/s2_3x60m_indep" --gpus 0 \
    --lock-dir /tmp/swarm_gpu_locks/agy_vm1/gpu1 --baseline-json "${BASE_JSON}" || true
  sync_gcs "${ROOT}/s2_3x60m_indep" "${GCS_ROOT}/s2_3x60m_indep"
  log "=== [GPU 1] Exp 3 (3x60m Indep) COMPLETE! ==="

  log "=== [GPU 1] Exp 4 (AGY): 3 Shared Message Board x 60m (s3_3x60m_shared) ==="
  run_docker agy_s3 '"device=1"' python3 /opt/swarm_lab/code/run_multi.py \
    --benchmark sol_nvfp4 --mode shared --n-agents 3 --minutes 60 --max-usd 10 \
    --problem-dir "${PROB_CONTAINER}" --problem-name "${PROB}" \
    --run-dir "${ROOT}/s3_3x60m_shared" --gpus 0 \
    --lock-dir /tmp/swarm_gpu_locks/agy_vm1/gpu1 --baseline-json "${BASE_JSON}" || true
  sync_gcs "${ROOT}/s3_3x60m_shared" "${GCS_ROOT}/s3_3x60m_shared"
  log "=== [GPU 1] Exp 4 (3x60m Shared) COMPLETE! ==="

  log "=== [GPU 1] Exp 5 (AGY): 10 Flat Shared x 30m (s4_10x30m_shared) ==="
  run_docker agy_s4 '"device=1"' python3 /opt/swarm_lab/code/run_multi.py \
    --benchmark sol_nvfp4 --mode shared --n-agents 10 --minutes 30 --max-usd 6 \
    --problem-dir "${PROB_CONTAINER}" --problem-name "${PROB}" \
    --run-dir "${ROOT}/s4_10x30m_shared" --gpus 0 \
    --lock-dir /tmp/swarm_gpu_locks/agy_vm1/gpu1 --baseline-json "${BASE_JSON}" || true
  sync_gcs "${ROOT}/s4_10x30m_shared" "${GCS_ROOT}/s4_10x30m_shared"
  log "=== [GPU 1] Exp 5 (10x30m Flat) COMPLETE! ==="
) &
PID_GPU1=$!

wait $PID_GPU0 || true
wait $PID_GPU1 || true
kill $SYNC_PID >/dev/null 2>&1 || true
log "=== AGY VM 1 SUITE COMPLETE! ==="
