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
  local alpha="$3"
  local seed="$4"
  local gpu="$5"
  local cpu_set="$6"
  local alpha_tag="${alpha/./p}"
  local branch="stwave_context"
  local model_file="cpt/${dataset}/split_${branch}_alpha${alpha_tag}_seed${seed}"
  local log_file="log/${dataset}/split_${branch}_alpha${alpha_tag}_seed${seed}.log"
  local result_file="result/STWave_${dataset}_split_${branch}_alpha${alpha_tag}_seed${seed}_preds_trues.npz"

  echo "[$(date '+%F %T')] start dataset=${dataset} alpha=${alpha} seed=${seed} gpu=${gpu} cpu_set=${cpu_set} hard_branch=${branch} threads=${THREADS}"
  taskset -c "${cpu_set}" "${PYTHON_BIN}" -u main.py \
    --config "${config}" \
    --cuda "${gpu}" \
    --seed "${seed}" \
    --hard_branch "${branch}" \
    --hard_loss_alpha "${alpha}" \
    --model_file "${model_file}" \
    --log_file "${log_file}" \
    --result_file "${result_file}"
  echo "[$(date '+%F %T')] done dataset=${dataset} alpha=${alpha} seed=${seed} gpu=${gpu} hard_branch=${branch}"
}

queue_gpu0() {
  run_one "PeMSD4" "config/PeMSD4.conf" "0.05" "0" "0" "0-7"
  run_one "PeMSD4" "config/PeMSD4.conf" "0.2" "0" "0" "0-7"
  run_one "PeMSD8" "config/PeMSD8.conf" "0.1" "0" "0" "0-7"
}

queue_gpu1() {
  run_one "PeMSD4" "config/PeMSD4.conf" "0.05" "1" "1" "8-15"
  run_one "PeMSD4" "config/PeMSD4.conf" "0.2" "1" "1" "8-15"
  run_one "PeMSD8" "config/PeMSD8.conf" "0.1" "1" "1" "8-15"
}

queue_gpu2() {
  run_one "PeMSD4" "config/PeMSD4.conf" "0.05" "2" "2" "16-23"
  run_one "PeMSD4" "config/PeMSD4.conf" "0.2" "2" "2" "16-23"
  run_one "PeMSD8" "config/PeMSD8.conf" "0.1" "2" "2" "16-23"
}

queue_gpu3() {
  run_one "PeMSD4" "config/PeMSD4.conf" "0.1" "0" "3" "24-31"
  run_one "PeMSD8" "config/PeMSD8.conf" "0.05" "0" "3" "24-31"
  run_one "PeMSD8" "config/PeMSD8.conf" "0.2" "0" "3" "24-31"
}

queue_gpu4() {
  run_one "PeMSD4" "config/PeMSD4.conf" "0.1" "1" "4" "32-39"
  run_one "PeMSD8" "config/PeMSD8.conf" "0.05" "1" "4" "32-39"
  run_one "PeMSD8" "config/PeMSD8.conf" "0.2" "1" "4" "32-39"
}

queue_gpu5() {
  run_one "PeMSD4" "config/PeMSD4.conf" "0.1" "2" "5" "40-47"
  run_one "PeMSD8" "config/PeMSD8.conf" "0.05" "2" "5" "40-47"
  run_one "PeMSD8" "config/PeMSD8.conf" "0.2" "2" "5" "40-47"
}

queue_gpu0 &
pid_gpu0=$!
queue_gpu1 &
pid_gpu1=$!
queue_gpu2 &
pid_gpu2=$!
queue_gpu3 &
pid_gpu3=$!
queue_gpu4 &
pid_gpu4=$!
queue_gpu5 &
pid_gpu5=$!

wait "${pid_gpu0}"
wait "${pid_gpu1}"
wait "${pid_gpu2}"
wait "${pid_gpu3}"
wait "${pid_gpu4}"
wait "${pid_gpu5}"
