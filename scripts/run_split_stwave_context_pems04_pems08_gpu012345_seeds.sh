#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/BasicTS/bin/python}"
THREADS="${THREADS:-8}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${THREADS}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${THREADS}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${THREADS}}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-${THREADS}}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-${THREADS}}"
export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-${THREADS}}"

mkdir -p cpt/PeMSD4 cpt/PeMSD8 log/PeMSD4 log/PeMSD8 result

run_one() {
  local dataset="$1"
  local config="$2"
  local seed="$3"
  local gpu="$4"
  local cpu_set="$5"
  local branch="stwave_context"
  local model_file="cpt/${dataset}/split_${branch}_seed${seed}"
  local log_file="log/${dataset}/split_${branch}_seed${seed}.log"
  local result_file="result/STWave_${dataset}_split_${branch}_seed${seed}_preds_trues.npz"

  echo "[$(date '+%F %T')] start dataset=${dataset} seed=${seed} gpu=${gpu} cpu_set=${cpu_set} hard_branch=${branch} threads=${THREADS}"
  taskset -c "${cpu_set}" "${PYTHON_BIN}" -u main.py \
    --config "${config}" \
    --cuda "${gpu}" \
    --seed "${seed}" \
    --hard_branch "${branch}" \
    --hard_loss_alpha 0.0 \
    --model_file "${model_file}" \
    --log_file "${log_file}" \
    --result_file "${result_file}"
  echo "[$(date '+%F %T')] done dataset=${dataset} seed=${seed} gpu=${gpu} hard_branch=${branch}"
}

run_one "PeMSD4" "config/PeMSD4.conf" 0 0 "0-7" &
pid_pems04_seed0=$!
run_one "PeMSD4" "config/PeMSD4.conf" 1 1 "8-15" &
pid_pems04_seed1=$!
run_one "PeMSD4" "config/PeMSD4.conf" 2 2 "16-23" &
pid_pems04_seed2=$!

run_one "PeMSD8" "config/PeMSD8.conf" 0 3 "24-31" &
pid_pems08_seed0=$!
run_one "PeMSD8" "config/PeMSD8.conf" 1 4 "32-39" &
pid_pems08_seed1=$!
run_one "PeMSD8" "config/PeMSD8.conf" 2 5 "40-47" &
pid_pems08_seed2=$!

wait "${pid_pems04_seed0}"
wait "${pid_pems04_seed1}"
wait "${pid_pems04_seed2}"
wait "${pid_pems08_seed0}"
wait "${pid_pems08_seed1}"
wait "${pid_pems08_seed2}"
