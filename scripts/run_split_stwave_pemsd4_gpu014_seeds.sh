#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/BasicTS/bin/python}"
THREADS="${THREADS:-8}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${THREADS}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${THREADS}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${THREADS}}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-${THREADS}}"

mkdir -p cpt/PeMSD4 log/PeMSD4 result

run_one() {
  local seed="$1"
  local gpu="$2"
  local model_file="cpt/PeMSD4/split_saved_model_seed${seed}"
  local log_file="log/PeMSD4/split_seed${seed}.log"
  local result_file="result/STWave_PeMSD4_split_seed${seed}_preds_trues.npz"

  echo "[$(date '+%F %T')] start dataset=PeMSD4 seed=${seed} gpu=${gpu} threads=${THREADS}"
  "${PYTHON_BIN}" -u main.py \
    --config config/PeMSD4.conf \
    --cuda "${gpu}" \
    --seed "${seed}" \
    --model_file "${model_file}" \
    --log_file "${log_file}" \
    --result_file "${result_file}"
  echo "[$(date '+%F %T')] done dataset=PeMSD4 seed=${seed} gpu=${gpu}"
}

run_one 0 0 &
pid_seed0=$!
run_one 1 1 &
pid_seed1=$!
run_one 2 4 &
pid_seed2=$!

wait "${pid_seed0}"
wait "${pid_seed1}"
wait "${pid_seed2}"
