#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/BasicTS/bin/python}"
THREADS="${THREADS:-8}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${THREADS}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${THREADS}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${THREADS}}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-${THREADS}}"

mkdir -p cpt/PeMSD8 cpt/PeMSD4 log/PeMSD8 log/PeMSD4 result

run_one() {
  local dataset="$1"
  local config="$2"
  local seed="$3"
  local gpu="$4"
  local cpt_dir="cpt/${dataset}"
  local log_dir="log/${dataset}"
  local model_file="${cpt_dir}/split_saved_model_seed${seed}"
  local log_file="${log_dir}/split_seed${seed}.log"
  local result_file="result/STWave_${dataset}_split_seed${seed}_preds_trues.npz"

  echo "[$(date '+%F %T')] start dataset=${dataset} seed=${seed} gpu=${gpu} threads=${THREADS}"
  "${PYTHON_BIN}" -u main.py \
    --config "${config}" \
    --cuda "${gpu}" \
    --seed "${seed}" \
    --model_file "${model_file}" \
    --log_file "${log_file}" \
    --result_file "${result_file}"
  echo "[$(date '+%F %T')] done dataset=${dataset} seed=${seed}"
}

run_dataset() {
  local dataset="$1"
  local config="$2"
  local gpu="$3"
  for seed in 0 1 2; do
    run_one "${dataset}" "${config}" "${seed}" "${gpu}"
  done
}

run_dataset "PeMSD8" "config/PeMSD8.conf" "0" &
pid_pemsd8=$!
run_dataset "PeMSD4" "config/PeMSD4.conf" "7" &
pid_pemsd4=$!

wait "${pid_pemsd8}"
wait "${pid_pemsd4}"
