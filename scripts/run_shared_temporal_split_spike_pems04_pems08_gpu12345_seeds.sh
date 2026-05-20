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
  local tag="shared_temporal_split_context_branchspike_beta1_spike0p1_ckptmean_seed${seed}"
  local model_file="cpt/${dataset}/${tag}"
  local log_file="log/${dataset}/${tag}.log"
  local result_file="result/STWave_${dataset}_${tag}_preds_trues.npz"

  echo "[$(date "+%F %T")] start dataset=${dataset} seed=${seed} gpu=${gpu} cpu_set=${cpu_set} tag=${tag} threads=${THREADS}"
  taskset -c "${cpu_set}" "${PYTHON_BIN}" -u main.py \
    --config "${config}" \
    --cuda "${gpu}" \
    --seed "${seed}" \
    --model_type shared_temporal_split_stwave \
    --hard_branch stwave_context \
    --loss_mode branch_separate_spike \
    --hard_loss_beta 1.0 \
    --hard_spike_alpha 0.1 \
    --checkpoint_metric mean_easy_hard \
    --checkpoint_hard_weight 1.0 \
    --hard_loss_alpha 0.0 \
    --model_file "${model_file}" \
    --log_file "${log_file}" \
    --result_file "${result_file}"
  echo "[$(date "+%F %T")] done dataset=${dataset} seed=${seed} gpu=${gpu} tag=${tag}"
}

case "${1:?usage: $0 gpu1|gpu2|gpu3|gpu4|gpu5}" in
  gpu1)
    run_one "PeMSD4" "config/PeMSD4.conf" "0" "1" "8-15"
    ;;
  gpu2)
    run_one "PeMSD4" "config/PeMSD4.conf" "1" "2" "16-23"
    ;;
  gpu3)
    run_one "PeMSD4" "config/PeMSD4.conf" "2" "3" "24-31"
    ;;
  gpu4)
    run_one "PeMSD8" "config/PeMSD8.conf" "0" "4" "32-39"
    run_one "PeMSD8" "config/PeMSD8.conf" "2" "4" "32-39"
    ;;
  gpu5)
    run_one "PeMSD8" "config/PeMSD8.conf" "1" "5" "40-47"
    ;;
esac
