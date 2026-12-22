#!/usr/bin/env bash
set -euo pipefail

LOG="/opt/swarm_lab/bootstrap.log"
sudo mkdir -p /opt/swarm_lab/creds /opt/swarm_lab/runs /opt/swarm_lab/code
sudo chown -R "$(id -u):$(id -g)" /opt/swarm_lab
exec > >(tee -a "$LOG") 2>&1

echo "[$(date -u +%H:%M:%S)] === 1. Installing Docker + NVIDIA Container Toolkit ==="
if ! command -v docker >/dev/null 2>&1; then
  for _try in 1 2 3 4 5; do sudo apt-get update -y && break; sleep 10; done
  sudo apt-get install -y ca-certificates curl gnupg git jq
  sudo install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/docker.gpg
  sudo chmod a+r /etc/apt/keyrings/docker.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null

  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null

  for _try in 1 2 3 4 5; do sudo apt-get update -y && break; sleep 10; done
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
  sudo usermod -aG docker "$USER"
fi

echo "[$(date -u +%H:%M:%S)] === 2. Cloning NVIDIA/SOL-ExecBench ==="
if [ ! -d /opt/swarm_lab/SOL-ExecBench ]; then
  git clone --depth 1 https://github.com/NVIDIA/SOL-ExecBench.git /opt/swarm_lab/SOL-ExecBench
fi

echo "[$(date -u +%H:%M:%S)] === 3. Building sol-execbench:latest (official NVIDIA CUDA 13.1 image) ==="
cd /opt/swarm_lab/SOL-ExecBench
sudo docker build \
  -t sol-execbench:latest \
  --build-arg HOST_UID=0 \
  --build-arg HOST_GID=0 \
  --build-arg HOST_USER=root \
  -f docker/Dockerfile .

echo "[$(date -u +%H:%M:%S)] === 4. Building swarm-pi:latest (adds Node 22 + pi + google-genai) ==="
sudo docker build \
  -t swarm-pi:latest \
  -f /opt/swarm_lab/code/Dockerfile.swarm_pi \
  /opt/swarm_lab/code

echo "[$(date -u +%H:%M:%S)] === 5. Downloading SOL-ExecBench dataset (235 problems) ==="
mkdir -p /opt/swarm_lab/SOL-ExecBench/data/flashinfer-trace
sudo docker run --rm \
  -v /opt/swarm_lab/SOL-ExecBench:/sol-execbench \
  -e FLASHINFER_TRACE_DIR=/sol-execbench/data/flashinfer-trace \
  -w /sol-execbench \
  swarm-pi:latest \
  python /sol-execbench/scripts/download_solexecbench.py

echo "[$(date -u +%H:%M:%S)] === 6. Smoke-testing sol-execbench + pi (Vertex ADC) on RTX PRO 6000 ==="
sudo docker run --rm --network=host --gpus all --ipc=host --privileged --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /opt/swarm_lab/SOL-ExecBench:/sol-execbench \
  -v /opt/swarm_lab/code:/opt/swarm_lab/code:ro \
  -e FLASHINFER_TRACE_DIR=/sol-execbench/data/flashinfer-trace \
  -e GOOGLE_API_USE_CLIENT_CERTIFICATE=false \
  -e GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT:?Set GOOGLE_CLOUD_PROJECT}" \
  -e GOOGLE_CLOUD_LOCATION=global \
  -w /sol-execbench \
  swarm-pi:latest \
  bash -c 'pi --version && python3 -c "import sys; sys.path.insert(0,\"/opt/swarm_lab/code\"); import run_agent; run_agent._install_models_json()" && pi -p --no-session --provider google-vertex --model gemini-4-neon --thinking low "Reply with exactly: PI_GCE_ADC_OK" | grep -q "PI_GCE_ADC_OK" && echo "PI_VERTEX_ADC_VERIFIED" && sol-execbench examples/triton/rmsnorm --solution examples/triton/rmsnorm/solution_triton.json --json | tail -n 5'

echo "[$(date -u +%H:%M:%S)] === BOOTSTRAP COMPLETE ==="
