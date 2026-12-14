#!/bin/env bash

#SBATCH --job-name=churroless_churro
#SBATCH --output=runs/churroless_churro_%j.out
#SBATCH --mail-type=ALL
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00-04:00:00

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

set -xefaou pipefail

source "${CHURROLESS_ENV_FILE:-.env}"

set +eu
TEMP_ARGS=("$@")
GROUPED_RUN=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --run-group-id)
      GROUPED_RUN=1
      if [[ -n "$2" ]]; then
        shift 2
      else
        shift 1
      fi
      ;;
    --run-group-id=*)
      GROUPED_RUN=1
      shift 1
      ;;
    -c|--concurrency)
      if [[ -n "$2" ]]; then
        CHURROLESS_CONCURRENCY="$2"
        shift 2
      else
        shift 1
      fi
      ;;
    --concurrency=*)
      CHURROLESS_CONCURRENCY="${1#*=}"
      shift 1
      ;;
    -m|--model)
      if [[ -n "$2" ]]; then
        CHURROLESS_MODEL="$2"
        shift 2
      else
        shift 1
      fi
      ;;
    --model=*)
      CHURROLESS_MODEL="${1#*=}"
      shift 1
      ;;
    *)
      shift 1
      ;;
  esac
done
set -eu
set -- "${TEMP_ARGS[@]}"

module purge

set +e

module load cuda/13.0
module load cudnn/9.17/cuda13
module load python/3.12.10

set -e

JOB_ID=${SLURM_JOB_ID:-${SLURM_JOBID:-$$}}

cd $CHURROLESS_REPO_PATH

if [ ! -d ".venv" ]; then
    uv venv
    uv add --dev .
fi

uv sync

export GGML_CUDA_P2P=1

SERVER_PORT=9931
PORT_LOCK_FILE=""
if (( GROUPED_RUN )); then
    command -v flock >/dev/null || { echo "flock is required for grouped runs" >&2; exit 1; }
    mkdir -p runs
    PORT_LOCKED=0
    for attempt in {1..100}; do
        SERVER_PORT=$(.venv/bin/python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
        PORT_LOCK_FILE="runs/.churroless_port_${SERVER_PORT}.lock"
        exec {PORT_LOCK_FD}>"$PORT_LOCK_FILE"
        if flock -n "$PORT_LOCK_FD"; then
            PORT_LOCKED=1
            break
        fi
        exec {PORT_LOCK_FD}>&-
        PORT_LOCK_FILE=""
    done
    if (( ! PORT_LOCKED )); then
        echo "Unable to reserve a local server port" >&2
        exit 1
    fi
    set -- "$@" --host-url "http://127.0.0.1:${SERVER_PORT}"
fi

command -v llama-server >/dev/null || { echo "llama-server not found, PATH=$PATH" >&2; exit 1; }

#    --split-mode tensor \
llama-server \
    --port "$SERVER_PORT" \
    --no-ui \
    --parallel "$CHURROLESS_CONCURRENCY" \
    -hf "$CHURROLESS_MODEL" \
    > runs/llama-server_${JOB_ID}.log 2>&1 \
    &

LLAMA_PID=$!

trap 'kill "$LLAMA_PID" 2>/dev/null || true; [[ -n "${PORT_LOCK_FILE:-}" ]] && rm -f "$PORT_LOCK_FILE"' EXIT


uv run churroless_churro.py "$@"

exit 0