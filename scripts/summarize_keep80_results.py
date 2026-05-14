#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np


def masked_metrics(pred, true):
    with np.errstate(divide="ignore", invalid="ignore"):
        mask = np.not_equal(true, 0).astype(np.float32)
        mask /= np.mean(mask)
        mae = np.abs(pred - true).astype(np.float32)
        rmse = np.square(mae)
        mape = np.divide(mae, true)
        mae = np.nan_to_num(mae * mask).mean()
        rmse = np.sqrt(np.nan_to_num(rmse * mask).mean())
        mape = np.nan_to_num(mape * mask).mean()
    return {"mae": float(mae), "rmse": float(rmse), "mape": float(mape)}


def summarize(root, dataset):
    summary_path = root / "data" / f"{dataset}_keep80" / "summary.json"
    pred_path = root / f"STWave_{dataset}_keep80.npz"
    summary = json.loads(summary_path.read_text())
    baseline = summary["baseline_keep_nodes"]
    row = {
        "dataset": dataset,
        "kept_nodes": summary["num_nodes_kept"],
        "removed_nodes": summary["num_nodes_removed"],
        "baseline_keep80": baseline,
        "result_file": str(pred_path),
        "status": "missing_result_npz",
    }
    if pred_path.exists():
        z = np.load(pred_path)
        result = masked_metrics(z["preds"], z["trues"])
        row["status"] = "complete"
        row["keep80_train_result"] = result
        row["delta_vs_baseline_keep80"] = {
            metric: result[metric] - baseline[metric] for metric in ("mae", "rmse", "mape")
        }
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["PEMS04", "PEMS08"])
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    for dataset in args.datasets:
        row = summarize(root, dataset)
        print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
