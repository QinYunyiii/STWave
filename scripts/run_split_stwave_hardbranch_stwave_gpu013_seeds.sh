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
  local model_file="cpt/${dataset}/split_hardstwave_saved_model_seed${seed}"
  local log_file="log/${dataset}/split_hardstwave_seed${seed}.log"
  local result_file="result/STWave_${dataset}_split_hardstwave_seed${seed}_preds_trues.npz"

  echo "[$(date '+%F %T')] start dataset=${dataset} seed=${seed} gpu=${gpu} hard_branch=stwave threads=${THREADS}"
  "${PYTHON_BIN}" -u main.py \
    --config "${config}" \
    --cuda "${gpu}" \
    --seed "${seed}" \
    --hard_branch stwave \
    --model_file "${model_file}" \
    --log_file "${log_file}" \
    --result_file "${result_file}"
  echo "[$(date '+%F %T')] done dataset=${dataset} seed=${seed} gpu=${gpu} hard_branch=stwave"
}

run_seed_pair() {
  local seed="$1"
  local gpu="$2"
  run_one "PeMSD4" "config/PeMSD4.conf" "${seed}" "${gpu}"
  run_one "PeMSD8" "config/PeMSD8.conf" "${seed}" "${gpu}"
}

run_seed_pair 0 0 &
pid_seed0=$!
run_seed_pair 1 1 &
pid_seed1=$!
run_seed_pair 2 3 &
pid_seed2=$!

wait "${pid_seed0}"
wait "${pid_seed1}"
wait "${pid_seed2}"
