#!/usr/bin/env bash
# Unattended Option 1 Extension Suite on NVIDIA SOL-ExecBench:
#   Target: Quant/030_nvfp4_fused_decoder_layer_pre_norm_attention (Qwen3-14B-NVFP4)
#   Hardware: 2x NVIDIA RTX PRO 6000 Blackwell (`g4-standard-96`, FLEX_START, 6h max)
#
# Preserves s3_3x30m_shared AND s5_100agents_10waves 100% untouched!
# Schedule (~4.5h total wall-clock via dual-GPU parallel packing):
#   GPU 0:
#     1) Exp 3b (s3_3x30m_shared_v2): 3 Shared x 30m (with Fast-First-Pass prompt) (~30m, ~$12)
#     2) Exp 6A (s6a_150agents_5x10): Clones s5_100agents_10waves -> Waves 11-15 (5 waves x 10 agents x 25m, 4-3-2-1 LLM Director) (~135m, ~$130)
#   GPU 1 (in parallel from minute 0!):
#     3) Exp 6B (s6b_150agents_10x5): Clones s5_100agents_10waves -> Waves 11-20 (10 waves x 5 agents x 25m, 2-1-1-1 LLM Director) (~265m, ~$130)
#
# Live GCS sync after every wave -> ${GCS_BUCKET}/
# Auto-deletes VM cleanly via trap EXIT using metadata instance/name!
set -uo pipefail

LOG="/opt/swarm_lab/suite_nvfp4_ext150.log"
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

mkdir -p "${ROOT}" /tmp/swarm_gpu_locks/ext150/gpu0 /tmp/swarm_gpu_locks/ext150/gpu1

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

sync_gcs() {
  local src="$1"
  local dst="$2"
  log "Syncing ${src} -> ${dst}"
  env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage rsync -r "${src}" "${dst}" --quiet || true
}

cleanup_vm() {
  log "=== FINAL GCS SYNC + AUTO-DELETING VM ${VM_NAME} (zone=${VM_ZONE}) ==="
  sync_gcs "${ROOT}/s3_3x30m_shared_v2" "${GCS_ROOT}/s3_3x30m_shared_v2" || true
  sync_gcs "${ROOT}/s6a_150agents_5x10" "${GCS_ROOT}/s6a_150agents_5x10" || true
  sync_gcs "${ROOT}/s6b_150agents_10x5" "${GCS_ROOT}/s6b_150agents_10x5" || true
  env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage cp "${LOG}" "${GCS_ROOT}/suite_nvfp4_ext150.log" --quiet || true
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
    -v /tmp/swarm_gpu_locks/ext150:/tmp/swarm_gpu_locks/ext150 \
    "${cred_args[@]}" \
    -e FLASHINFER_TRACE_DIR=/sol-execbench/data/flashinfer-trace \
    -e GOOGLE_API_USE_CLIENT_CERTIFICATE=false \
    -e GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT:?Set GOOGLE_CLOUD_PROJECT}" \
    -e GOOGLE_CLOUD_LOCATION=global \
    -w "${ROOT}" \
    swarm-pi:latest "$@"
}

log "=== Downloading Exp 5 (100-agent 19.49x) checkpoint + baseline from GCS ==="
mkdir -p "${ROOT}/s5_seed_100"
env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage cp "${GCS_ROOT}/s0_base/baseline.json" "${BASE_JSON}" --quiet || \
  env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage cp "${GCS_ROOT}/s5_100agents_10waves/baseline.json" "${BASE_JSON}" --quiet
env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage rsync -r "${GCS_ROOT}/s5_100agents_10waves" "${ROOT}/s5_seed_100" --quiet

log "=== Cloning frozen 100-agent checkpoint into s6a_150agents_5x10 and s6b_150agents_10x5 ==="
rm -rf "${ROOT}/s6a_150agents_5x10" "${ROOT}/s6b_150agents_10x5"
cp -a "${ROOT}/s5_seed_100" "${ROOT}/s6a_150agents_5x10"
cp -a "${ROOT}/s5_seed_100" "${ROOT}/s6b_150agents_10x5"

# Fix path references inside copied workspaces/leaderboard only if needed (all relative/shared paths use /shared)
log "Seed check: $(ls -1 ${ROOT}/s6a_150agents_5x10/_wave_*_done | wc -l) waves pre-completed in s6a & s6b"

# Background live sync watcher every 120s for both extension runs + log
(
  while true; do
    sleep 120
    sync_gcs "${ROOT}/s6a_150agents_5x10" "${GCS_ROOT}/s6a_150agents_5x10" >/dev/null 2>&1 || true
    sync_gcs "${ROOT}/s6b_150agents_10x5" "${GCS_ROOT}/s6b_150agents_10x5" >/dev/null 2>&1 || true
    env -u GOOGLE_APPLICATION_CREDENTIALS gcloud storage cp "${LOG}" "${GCS_ROOT}/suite_nvfp4_ext150.log" --quiet >/dev/null 2>&1 || true
  done
) &
SYNC_PID=$!

# Track 1 (GPU 0): Exp 3b (3 Shared x 30m) -> Exp 6A (5 Waves x 10 Agents x 25m on top of W1-W10)
(
  log "=== [GPU 0] Exp 3b: 3 Shared-Board x 30m (Fast-First-Pass prompt) ==="
  run_docker exp3b_gpu0 '"device=0"' python3 /opt/swarm_lab/code/run_multi.py \
    --benchmark sol_nvfp4 --mode shared --n-agents 3 --minutes 30 --max-usd 10 \
    --problem-dir "${PROB_CONTAINER}" --problem-name "${PROB}" \
    --run-dir "${ROOT}/s3_3x30m_shared_v2" --gpus 0 \
    --lock-dir /tmp/swarm_gpu_locks/ext150/gpu0 --baseline-json "${BASE_JSON}"
  sync_gcs "${ROOT}/s3_3x30m_shared_v2" "${GCS_ROOT}/s3_3x30m_shared_v2"

  log "=== [GPU 0] Exp 6A (Wide & Fast): Waves 11-15 (5 Waves x 10 Agents x 25m, 4-3-2-1 LLM Director) ==="
  run_docker exp6a_gpu0 '"device=0"' python3 /opt/swarm_lab/code/run_multi.py \
    --benchmark sol_nvfp4 --mode adaptive_waves \
    --waves 10,10,10,10,10,10,10,10,10,10,10,10,10,10,10 --minutes 25 --max-usd 3.25 \
    --problem-dir "${PROB_CONTAINER}" --problem-name "${PROB}" \
    --run-dir "${ROOT}/s6a_150agents_5x10" --gpus 0 \
    --lock-dir /tmp/swarm_gpu_locks/ext150/gpu0 --baseline-json "${BASE_JSON}"
  sync_gcs "${ROOT}/s6a_150agents_5x10" "${GCS_ROOT}/s6a_150agents_5x10"
  log "=== [GPU 0] Exp 3b + Exp 6A COMPLETE! ==="
) &
PID_GPU0=$!

# Track 2 (GPU 1): Exp 6B (Narrow & Deep): Waves 11-20 (10 Waves x 5 Agents x 25m, 2-1-1-1 LLM Director)
(
  log "=== [GPU 1] Exp 6B (Narrow & Deep): Waves 11-20 (10 Waves x 5 Agents x 25m, 2-1-1-1 LLM Director) ==="
  run_docker exp6b_gpu1 '"device=1"' python3 /opt/swarm_lab/code/run_multi.py \
    --benchmark sol_nvfp4 --mode adaptive_waves \
    --waves 10,10,10,10,10,10,10,10,10,10,5,5,5,5,5,5,5,5,5,5 --minutes 25 --max-usd 3.25 \
    --problem-dir "${PROB_CONTAINER}" --problem-name "${PROB}" \
    --run-dir "${ROOT}/s6b_150agents_10x5" --gpus 0 \
    --lock-dir /tmp/swarm_gpu_locks/ext150/gpu1 --baseline-json "${BASE_JSON}"
  sync_gcs "${ROOT}/s6b_150agents_10x5" "${GCS_ROOT}/s6b_150agents_10x5"
  log "=== [GPU 1] Exp 6B COMPLETE! ==="
) &
PID_GPU1=$!

wait $PID_GPU0 || true
wait $PID_GPU1 || true
kill $SYNC_PID >/dev/null 2>&1 || true
log "=== ALL OPTION 1 EXPERIMENTS (Exp 3b + Exp 6A + Exp 6B) COMPLETE! ==="
