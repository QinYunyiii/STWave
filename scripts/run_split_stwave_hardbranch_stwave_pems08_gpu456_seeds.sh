#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/BasicTS/bin/python}"
THREADS="${THREADS:-8}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${THREADS}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${THREADS}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${THREADS}}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-${THREADS}}"

mkdir -p cpt/PeMSD8 log/PeMSD8 result

run_one() {
  local seed="$1"
  local gpu="$2"
  local model_file="cpt/PeMSD8/split_hardstwave_saved_model_seed${seed}"
  local log_file="log/PeMSD8/split_hardstwave_seed${seed}.log"
  local result_file="result/STWave_PeMSD8_split_hardstwave_seed${seed}_preds_trues.npz"

  echo "[$(date '+%F %T')] start dataset=PeMSD8 seed=${seed} gpu=${gpu} hard_branch=stwave threads=${THREADS}"
  "${PYTHON_BIN}" -u main.py \
    --config config/PeMSD8.conf \
    --cuda "${gpu}" \
    --seed "${seed}" \
    --hard_branch stwave \
    --model_file "${model_file}" \
    --log_file "${log_file}" \
    --result_file "${result_file}"
  echo "[$(date '+%F %T')] done dataset=PeMSD8 seed=${seed} gpu=${gpu} hard_branch=stwave"
}

run_one 0 4 &
pid_seed0=$!
run_one 1 5 &
pid_seed1=$!
run_one 2 6 &
pid_seed2=$!

wait "${pid_seed0}"
wait "${pid_seed1}"
wait "${pid_seed2}"
