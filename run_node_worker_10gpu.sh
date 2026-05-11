#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

PY_SITE="$("$PWD/.venv/bin/python" - <<'PY'
import site
print(site.getsitepackages()[0])
PY
)"

export CUDA_PATH="${CUDA_PATH:-$PY_SITE/nvidia/cuda_nvrtc}"
export LD_LIBRARY_PATH="$(find "$PY_SITE/nvidia" -type d -name lib 2>/dev/null | paste -sd: -):${LD_LIBRARY_PATH:-}"

mkdir -p logs

detect_devices() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    local count
    count="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
    if [[ "$count" =~ ^[0-9]+$ ]] && (( count > 0 )); then
      seq -s, 0 $((count - 1))
      return 0
    fi
  fi

  echo "0"
}

DEVICES="${HASH256_POOL_DEVICES:-$(detect_devices)}"

cmd=(
  python -u hash256_pool_worker_node.py
  --server "${HASH256_POOL_SERVER:?missing HASH256_POOL_SERVER}"
  --devices "$DEVICES"
  --worker "${HASH256_WORKER_NAME:-$(hostname)}"
  --token "${HASH256_POOL_TOKEN:?missing HASH256_POOL_TOKEN}"
)

if [[ -n "${HASH256_POOL_SOCKS_PROXY:-}" ]]; then
  cmd+=(--socks-proxy "$HASH256_POOL_SOCKS_PROXY")
fi

exec "${cmd[@]}" "$@"
