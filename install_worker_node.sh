#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -f "hash256_pool_worker_node.py" ]]; then
  echo "run this script inside the mint worker directory" >&2
  exit 1
fi

if [[ ! -f ".env" ]]; then
  cat >&2 <<'EOF'
missing .env

Worker .env should contain only:
HASH256_POOL_SERVER=http://<local-tailscale-ip>:8787
HASH256_POOL_TOKEN=<same token as pool server>
HASH256_POOL_SOCKS_PROXY=localhost:1055
HASH256_POOL_DEVICES=<optional, auto-detected if omitted>
TAILSCALE_AUTHKEY=<optional reusable/ephemeral auth key>
EOF
  exit 1
fi

set -a
# shellcheck disable=SC1091
source .env
set +a

apt_get() {
  if command -v apt-get >/dev/null 2>&1; then
    DEBIAN_FRONTEND=noninteractive apt-get "$@"
  else
    echo "apt-get not found; install python3-venv, curl, ca-certificates manually" >&2
    return 1
  fi
}

echo "[install] installing base packages"
apt_get update
apt_get install -y ca-certificates curl python3 python3-venv python3-dev build-essential

if ! python3 -m venv .venv >/tmp/hash256_venv.log 2>&1; then
  PY_MINOR="$(python3 - <<'PY'
import sys
print(f"python{sys.version_info.major}.{sys.version_info.minor}-venv")
PY
)"
  echo "[install] venv failed; trying package $PY_MINOR"
  apt_get install -y "$PY_MINOR"
  rm -rf .venv
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "[install] python: $(python --version)"
python -m pip install -U pip setuptools wheel

REQ_FILE="/tmp/hash256-worker-requirements.txt"
cp requirements.txt "$REQ_FILE"

PY_VER="$(python - <<'PY'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}")
PY
)"

case "$PY_VER" in
  3.8)
    sed -i 's/^cupy-cuda12x>=13.0.0/cupy-cuda12x==12.3.0/' "$REQ_FILE"
    ;;
esac

echo "[install] installing python packages"
python -m pip install -r "$REQ_FILE"
python -m pip install -U \
  PySocks \
  nvidia-cuda-runtime-cu12 \
  nvidia-cuda-nvrtc-cu12 \
  nvidia-cublas-cu12 \
  nvidia-cufft-cu12 \
  nvidia-curand-cu12 \
  nvidia-cusolver-cu12 \
  nvidia-cusparse-cu12

PY_SITE="$(python - <<'PY'
import site
print(site.getsitepackages()[0])
PY
)"

cat > env_runtime.sh <<EOF
export CUDA_PATH="$PY_SITE/nvidia/cuda_nvrtc"
export LD_LIBRARY_PATH="\$(find "$PY_SITE/nvidia" -type d -name lib 2>/dev/null | paste -sd: -):\${LD_LIBRARY_PATH:-}"
EOF
chmod +x env_runtime.sh run_node_worker_10gpu.sh

echo "[install] checking CUDA/CuPy"
# shellcheck disable=SC1091
source ./env_runtime.sh
python - <<'PY'
import cupy as cp
print("cupy", cp.__version__)
print("device_count", cp.cuda.runtime.getDeviceCount())
for i in range(cp.cuda.runtime.getDeviceCount()):
    props = cp.cuda.runtime.getDeviceProperties(i)
    name = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
    print(i, name)
PY

if ! command -v tailscale >/dev/null 2>&1; then
  echo "[install] installing tailscale"
  curl -fsSL https://tailscale.com/install.sh | sh
fi

if [[ -n "${TAILSCALE_AUTHKEY:-}" ]]; then
  echo "[install] starting tailscale userspace daemon"
  if ! pgrep -x tailscaled >/dev/null 2>&1; then
    nohup tailscaled --tun=userspace-networking --socks5-server=localhost:1055 > /tmp/tailscaled.log 2>&1 &
    sleep 2
  fi
  tailscale up --auth-key "$TAILSCALE_AUTHKEY" --hostname "${HASH256_WORKER_NAME:-$(hostname)}"
fi

echo
echo "done."
echo
echo "Next, if tailscale is not logged in on this machine and no TAILSCALE_AUTHKEY was provided:"
echo "  nohup tailscaled --tun=userspace-networking --socks5-server=localhost:1055 > /tmp/tailscaled.log 2>&1 &"
echo "  tailscale up"
echo
echo "Test pool connectivity:"
echo "  set -a; source .env; set +a"
echo "  curl --max-time 60 --socks5-hostname localhost:1055 -H \"Authorization: Bearer \$HASH256_POOL_TOKEN\" \"\$HASH256_POOL_SERVER/job\""
echo
echo "Start worker:"
echo "  nohup bash run_node_worker_10gpu.sh > logs/node-worker.log 2>&1 &"
