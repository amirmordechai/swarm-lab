#!/usr/bin/env bash
# Unattended AGY Suite VM 2 (100-Agent Waves + 150-Agent Wide vs. Deep) on NVIDIA SOL-ExecBench:
#   Agent: Google Antigravity CLI (`agy` + `gemini-4-neon-medium` + `AGY_ADC_AUTH=true`)
#   Target: Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention (Qwen3-14B-NVFP4)
#   Hardware: 2x NVIDIA RTX PRO 6000 Blackwell (`g4-standard-96`, FLEX_START, 11h max)
#
# Schedule (~9.3h total wall-clock):
#   Phase 0 (~3m):   PyTorch Baseline -> baseline.json
#   Phase 1 (~4.5h): Exp 6 — 100 Agents (10 Adaptive Waves x 10 x 25m across GPUs 0,1) -> s5_100agents_10waves
#   Phase 2 (~4.5h): Clones s5_100agents_10waves -> runs in parallel:
#                    GPU 0 (~2.2h): Exp 7A Wide (+5 Waves x 10 x 25m) -> s6a_150agents_5x10
#                    GPU 1 (~4.5h): Exp 7B Deep (+10 Waves x 5 x 25m) -> s6b_150agents_10x5
#
# Live GCS sync after EVERY wave -> ${GCS_BUCKET}/
# Auto-deletes VM cleanly via trap EXIT using metadata instance/name!
set -uo pipefail

LOG="/opt/swarm_lab/suite_agy_vm2.log"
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

mkdir -p "${ROOT}" /tmp/swarm_gpu_locks/agy_vm2/gpu0 /tmp/swarm_gpu_locks/agy_vm2/gpu1

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

sync_gcs() {
  local src="$1"
  local dst="$2"
  log "Syncing ${src} -> ${dst}"
  env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage rsync -r "${src}" "${dst}" --quiet || true
}

cleanup_vm() {
  log "=== FINAL GCS SYNC + AUTO-DELETING VM ${VM_NAME} (zone=${VM_ZONE}) ==="
  for d in s5_100agents_10waves s6a_150agents_5x10 s6b_150agents_10x5; do
    [ -d "${ROOT}/${d}" ] && sync_gcs "${ROOT}/${d}" "${GCS_ROOT}/${d}" || true
  done
  env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage cp "${LOG}" "${GCS_ROOT}/suite_agy_vm2.log" --quiet || true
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
    -v /tmp/swarm_gpu_locks/agy_vm2:/tmp/swarm_gpu_locks/agy_vm2 \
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

# -------------------- PHASE 0: Baseline --------------------
log "=== PHASE 0: Ensuring baseline.json (${PROB}) ==="
env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage cp "${GCS_ROOT}/s0_base/baseline.json" "${BASE_JSON}" --quiet 2>/dev/null || {
  run_docker agy_base2 '"device=0"' python3 /opt/swarm_lab/code/eval_kernel.py \
    --problem-dir "${PROB_CONTAINER}" \
    --solution "${PROB_CONTAINER}/reference.py" \
    --mode baseline --skip-referee \
    --run-dir "${ROOT}/s0_base_vm2"
  cp "${ROOT}/s0_base_vm2/baseline.json" "${BASE_JSON}"
}

# -------------------- PHASE 1: Exp 6 (100 AGY Agents — 10 Adaptive Waves x 10) --------------------
log "=== PHASE 1: Exp 6 (AGY 100 AGENTS — 10 Adaptive Waves x 10 x 25m across GPUs 0,1) ==="
(
  LAST_W=0
  while true; do
    sleep 45
    CUR_W=$(ls -1 "${ROOT}/s5_100agents_10waves"/_wave_*_done 2>/dev/null | wc -l || echo 0)
    if [ "${CUR_W}" -gt "${LAST_W}" ]; then
      LAST_W="${CUR_W}"
      sync_gcs "${ROOT}/s5_100agents_10waves" "${GCS_ROOT}/s5_100agents_10waves"
      env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage cp "${LOG}" "${GCS_ROOT}/suite_agy_vm2.log" --quiet || true
    fi
  done
) &
PID_SYNC1=$!

run_docker agy_s5 all python3 /opt/swarm_lab/code/run_multi.py \
  --benchmark sol_nvfp4 --mode adaptive_waves \
  --waves 10,10,10,10,10,10,10,10,10,10 \
  --minutes 25 --max-usd 3.25 \
  --problem-dir "${PROB_CONTAINER}" --problem-name "${PROB}" \
  --run-dir "${ROOT}/s5_100agents_10waves" \
  --baseline-json "${BASE_JSON}" --gpus 0,1 --lock-dir /tmp/swarm_gpu_locks/agy_vm2 || true

kill "${PID_SYNC1}" >/dev/null 2>&1 || true
sync_gcs "${ROOT}/s5_100agents_10waves" "${GCS_ROOT}/s5_100agents_10waves"
log "=== PHASE 1 (100 AGY AGENTS) COMPLETE! ==="

# -------------------- PHASE 2: Clone 100-agent checkpoint -> Exp 7A (Wide) || Exp 7B (Deep) --------------------
log "=== PHASE 2: Cloning 100-agent checkpoint into s6a_150agents_5x10 & s6b_150agents_10x5 ==="
rm -rf "${ROOT}/s6a_150agents_5x10" "${ROOT}/s6b_150agents_10x5"
cp -a "${ROOT}/s5_100agents_10waves" "${ROOT}/s6a_150agents_5x10"
cp -a "${ROOT}/s5_100agents_10waves" "${ROOT}/s6b_150agents_10x5"
log "Seed check: $(ls -1 ${ROOT}/s6a_150agents_5x10/_wave_*_done 2>/dev/null | wc -l) waves pre-completed"

(
  while true; do
    sleep 120
    sync_gcs "${ROOT}/s6a_150agents_5x10" "${GCS_ROOT}/s6a_150agents_5x10" >/dev/null 2>&1 || true
    sync_gcs "${ROOT}/s6b_150agents_10x5" "${GCS_ROOT}/s6b_150agents_10x5" >/dev/null 2>&1 || true
    env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage cp "${LOG}" "${GCS_ROOT}/suite_agy_vm2.log" --quiet >/dev/null 2>&1 || true
  done
) &
PID_SYNC2=$!

# GPU 0: Exp 7A Wide (+5 Waves x 10 Agents x 25m)
(
  log "=== [GPU 0] Exp 7A (AGY Wide): Waves 11-15 (5x10x25m) ==="
  run_docker agy_s6a '"device=0"' python3 /opt/swarm_lab/code/run_multi.py \
    --benchmark sol_nvfp4 --mode adaptive_waves \
    --waves 10,10,10,10,10,10,10,10,10,10,10,10,10,10,10 --minutes 25 --max-usd 3.25 \
    --problem-dir "${PROB_CONTAINER}" --problem-name "${PROB}" \
    --run-dir "${ROOT}/s6a_150agents_5x10" --gpus 0 \
    --lock-dir /tmp/swarm_gpu_locks/agy_vm2/gpu0 --baseline-json "${BASE_JSON}" || true
  sync_gcs "${ROOT}/s6a_150agents_5x10" "${GCS_ROOT}/s6a_150agents_5x10"
  log "=== [GPU 0] Exp 7A (Wide) COMPLETE! ==="
) &
PID_6A=$!

# GPU 1: Exp 7B Deep (+10 Waves x 5 Agents x 25m)
(
  log "=== [GPU 1] Exp 7B (AGY Deep): Waves 11-20 (10x5x25m) ==="
  run_docker agy_s6b '"device=1"' python3 /opt/swarm_lab/code/run_multi.py \
    --benchmark sol_nvfp4 --mode adaptive_waves \
    --waves 10,10,10,10,10,10,10,10,10,10,5,5,5,5,5,5,5,5,5,5 --minutes 25 --max-usd 3.25 \
    --problem-dir "${PROB_CONTAINER}" --problem-name "${PROB}" \
    --run-dir "${ROOT}/s6b_150agents_10x5" --gpus 0 \
    --lock-dir /tmp/swarm_gpu_locks/agy_vm2/gpu1 --baseline-json "${BASE_JSON}" || true
  sync_gcs "${ROOT}/s6b_150agents_10x5" "${GCS_ROOT}/s6b_150agents_10x5"
  log "=== [GPU 1] Exp 7B (Deep) COMPLETE! ==="
) &
PID_6B=$!

wait $PID_6A || true
wait $PID_6B || true
kill $PID_SYNC2 >/dev/null 2>&1 || true
log "=== AGY VM 2 SUITE (100 + 150 WIDE + 150 DEEP) COMPLETE! ==="
