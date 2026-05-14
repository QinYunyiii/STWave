#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/mnt/STWave}"
DATA_ROOT="${DATA_ROOT:-/mnt/BasicTS/datasets}"
CONDA_BIN="${CONDA_BIN:-/root/miniconda3/bin/conda}"
ENV_NAME="${ENV_NAME:-stwave}"
MAX_EPOCH="${MAX_EPOCH:-200}"
GPU_CSV="${GPU_LIST:-3,5,6,7,0}"
DATASET_CSV="${DATASETS:-PEMS-BAY,METR-LA}"
DRY_RUN=0

usage() {
  cat <<'USAGE'
Usage: run_stwave_multi_background.sh [options]

Options:
  --gpus <csv>       GPU list, e.g. 3,5,6,7,0
  --datasets <csv>   Dataset list, default: PEMS-BAY,METR-LA
  --max-epoch <int>  max_epoch in generated configs (default 200)
  --dry-run          print launch plan without starting training jobs
  -h, --help         show this help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus)
      GPU_CSV="$2"
      shift 2
      ;;
    --datasets)
      DATASET_CSV="$2"
      shift 2
      ;;
    --max-epoch)
      MAX_EPOCH="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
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

IFS=',' read -r -a GPUS <<< "$GPU_CSV"
IFS=',' read -r -a DATASETS <<< "$DATASET_CSV"

if [[ ${#GPUS[@]} -eq 0 ]]; then
  echo "GPU list is empty" >&2
  exit 1
fi

mkdir -p "$ROOT_DIR/config/generated" "$ROOT_DIR/scripts"

meta_for_dataset() {
  local ds="$1"
  case "$ds" in
    PEMS03)
      echo "170|sym2|64|$DATA_ROOT/PEMS03.npz|$ROOT_DIR/data/PeMSD3/adj.npy||"
      ;;
    PEMS04)
      echo "307|db1|64|$DATA_ROOT/PEMS04.npz|$ROOT_DIR/data/PeMSD4/adj.npy||"
      ;;
    PEMS07)
      echo "883|db1|32|$DATA_ROOT/PEMS07.npz|$ROOT_DIR/data/PeMSD7/adj.npy||"
      ;;
    PEMS-BAY)
      echo "325|db1|16|$DATA_ROOT/PEMS-BAY.npz|$ROOT_DIR/data/PEMSBAY/adj.npy|$DATA_ROOT/PEMS-BAY/distances_bay_2017.csv|/mnt/BasicTS/.codex_tmp/ST-SSDL/PEMSBAY/adj_mx_bay.pkl"
      ;;
    METR-LA)
      echo "207|db1|32|$DATA_ROOT/METR-LA.npz|$ROOT_DIR/data/METRLA/adj.npy|$DATA_ROOT/METR-LA/distances_la_2012.csv|/mnt/BasicTS/.codex_tmp/ST-SSDL/METRLA/adj_mx.pkl"
      ;;
    *)
      return 1
      ;;
  esac
}

ratio_for_dataset() {
  local ds="$1"
  case "$ds" in
    PEMS-BAY|METR-LA)
      echo "0.7|0.1|0.2"
      ;;
    *)
      echo "0.6|0.2|0.2"
      ;;
  esac
}

build_adj_if_needed() {
  local ds="$1"
  local nodes="$2"
  local adj_path="$3"
  local dist_csv="$4"
  local legacy_pkl="$5"

  if [[ -f "$adj_path" ]]; then
    echo "[$ds] adj exists: $adj_path"
    return 0
  fi

  mkdir -p "$(dirname "$adj_path")"

  if [[ -n "$dist_csv" && -f "$dist_csv" ]]; then
    echo "[$ds] building adj from csv: $dist_csv"
    if "$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" python "$ROOT_DIR/scripts/build_adj_from_distance_csv.py" \
      --csv "$dist_csv" \
      --num-nodes "$nodes" \
      --output "$adj_path" \
      --epsilon 0.1; then
      return 0
    fi
    echo "[$ds] csv build failed, will try legacy pkl fallback if available"
  fi

  if [[ -n "$legacy_pkl" && -f "$legacy_pkl" ]]; then
    echo "[$ds] building adj from legacy pkl: $legacy_pkl"
    "$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" python "$ROOT_DIR/scripts/build_adj_from_legacy_pickle.py" \
      --pkl "$legacy_pkl" \
      --num-nodes "$nodes" \
      --output "$adj_path"
    return 0
  fi

  echo "[$ds] failed to prepare adjacency. Missing/invalid csv and no usable pkl fallback." >&2
  return 1
}

write_config() {
  local ds="$1"
  local gpu="$2"
  local wave="$3"
  local batch="$4"
  local traffic="$5"
  local adj="$6"
  local temadj="$7"
  local model="$8"
  local log_file="$9"
  local cfg_path="${10}"
  local train_ratio="${11}"
  local val_ratio="${12}"
  local test_ratio="${13}"

  cat > "$cfg_path" <<EOF
[file]
traffic = $traffic
adj = $adj
temadj = $temadj
model = $model
log = $log_file

[data]
input_len = 12
output_len = 12
train_ratio = $train_ratio
val_ratio = $val_ratio
test_ratio = $test_ratio

[train]
cuda = $gpu
max_epoch = $MAX_EPOCH
batch_size = $batch
learning_rate = 0.001
seed = 1

[param]
layers = 2
heads = 8
dims = 16
samples = 1
wave = $wave
level = 1
EOF
}

launch_one() {
  local ds="$1"
  local cfg_path="$2"
  local run_log="$3"
  local pid_file="$4"

  if pgrep -f "main.py --config $cfg_path" >/dev/null 2>&1; then
    echo "[$ds] already running with config: $cfg_path"
    return 0
  fi

  local cmd=("$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" python -u main.py --config "$cfg_path")

  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN][$ds] ${cmd[*]} > $run_log 2>&1"
    return 0
  fi

  (
    cd "$ROOT_DIR"
    nohup "${cmd[@]}" > "$run_log" 2>&1 < /dev/null &
    echo $! > "$pid_file"
  )

  echo "[$ds] launched pid $(cat "$pid_file")"
  echo "[$ds] log: $run_log"
}

idx=0
for ds in "${DATASETS[@]}"; do
  ds="${ds// /}"
  [[ -z "$ds" ]] && continue

  if ! meta=$(meta_for_dataset "$ds"); then
    echo "Skip unsupported dataset: $ds" >&2
    continue
  fi

  IFS='|' read -r nodes wave batch traffic adj dist_csv legacy_pkl <<< "$meta"
  IFS='|' read -r train_ratio val_ratio test_ratio <<< "$(ratio_for_dataset "$ds")"
  temadj="$(dirname "$adj")/temadj.npy"

  if [[ ! -f "$traffic" ]]; then
    echo "[$ds] traffic file missing: $traffic" >&2
    continue
  fi

  mkdir -p "$ROOT_DIR/log/$ds" "$ROOT_DIR/cpt/$ds"

  if ! build_adj_if_needed "$ds" "$nodes" "$adj" "$dist_csv" "$legacy_pkl"; then
    continue
  fi

  gpu="${GPUS[$((idx % ${#GPUS[@]}))]}"
  idx=$((idx + 1))

  cfg_path="$ROOT_DIR/config/generated/${ds}.conf"
  model_path="$ROOT_DIR/cpt/$ds/saved_model"
  log_file="$ROOT_DIR/log/$ds/log"
  run_log="$ROOT_DIR/log/$ds/run.out"
  pid_file="$ROOT_DIR/log/$ds/run.pid"

  write_config "$ds" "$gpu" "$wave" "$batch" "$traffic" "$adj" "$temadj" "$model_path" "$log_file" "$cfg_path" "$train_ratio" "$val_ratio" "$test_ratio"
  launch_one "$ds" "$cfg_path" "$run_log" "$pid_file"
done

echo "All requested datasets processed."
echo "Check logs with: tail -f $ROOT_DIR/log/<DATASET>/run.out"
