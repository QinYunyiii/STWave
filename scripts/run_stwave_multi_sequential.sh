#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/STWave}"
CONDA_BIN="${CONDA_BIN:-/root/miniconda3/bin/conda}"
ENV_NAME="${ENV_NAME:-stwave}"
GPU_ID="${GPU_ID:-6}"
DATASET_CSV="${DATASETS:-PEMS-BAY,METR-LA}"

usage() {
  cat <<'USAGE'
Usage: run_stwave_multi_sequential.sh [options]

Options:
  --gpu <id>         Single GPU id for all datasets (default 6)
  --datasets <csv>   Dataset order, default: PEMS-BAY,METR-LA
  -h, --help         show help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      GPU_ID="$2"
      shift 2
      ;;
    --datasets)
      DATASET_CSV="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

IFS=',' read -r -a DATASETS <<< "$DATASET_CSV"

mkdir -p "$ROOT_DIR/log/sequential"
MASTER_LOG="$ROOT_DIR/log/sequential/queue_gpu${GPU_ID}_$(date +%Y%m%d_%H%M%S).log"

exec > >(tee -a "$MASTER_LOG") 2>&1

echo "[queue] started at $(date '+%F %T')"
echo "[queue] gpu=$GPU_ID"
echo "[queue] datasets=$DATASET_CSV"

# Prepare generated configs + adjacency files but do not launch parallel jobs.
"$ROOT_DIR/scripts/run_stwave_multi_background.sh" --dry-run --gpus "$GPU_ID" --datasets "$DATASET_CSV" || true

for ds in "${DATASETS[@]}"; do
  ds="${ds// /}"
  [[ -z "$ds" ]] && continue

  cfg="$ROOT_DIR/config/generated/${ds}.conf"
  run_log="$ROOT_DIR/log/${ds}/run.out"

  if [[ ! -f "$cfg" ]]; then
    echo "[queue][$ds] missing config: $cfg, skip"
    continue
  fi

  echo "[queue][$ds] patch cuda -> $GPU_ID"
  sed -i "s#^cuda = .*#cuda = $GPU_ID#" "$cfg"

  echo "[queue][$ds] START $(date '+%F %T')"
  set +e
  (
    cd "$ROOT_DIR"
    "$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" python -u main.py --config "$cfg" > "$run_log" 2>&1
  )
  status=$?
  set -e
  echo "[queue][$ds] END $(date '+%F %T') status=$status log=$run_log"

done

echo "[queue] finished at $(date '+%F %T')"
echo "[queue] master_log=$MASTER_LOG"
