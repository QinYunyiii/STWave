import argparse
import csv
import glob
import os
import re

import numpy as np


def load_hard_nodes(path, num_nodes):
    with open(path) as f:
        rows = list(csv.reader(f))
    start = 1 if rows and rows[0] and not rows[0][0].strip().lstrip("-").isdigit() else 0
    hard = []
    for row in rows[start:]:
        for item in row:
            item = item.strip()
            if item:
                hard.append(int(float(item)))
    hard = np.array(sorted(set(hard)), dtype=int)
    hard_set = set(hard.tolist())
    easy = np.array([idx for idx in range(num_nodes) if idx not in hard_set], dtype=int)
    return easy, hard


def load_npz(path):
    data = np.load(path)
    pred_key = "preds" if "preds" in data.files else "prediction"
    true_key = "trues" if "trues" in data.files else "truth"
    return data[pred_key], data[true_key]


def metric(pred, label):
    with np.errstate(divide="ignore", invalid="ignore"):
        mask = (label != 0).astype(np.float32)
        mask /= np.mean(mask)
        mae_raw = np.abs(pred - label).astype(np.float32)
        mae = np.nan_to_num(mae_raw * mask).mean()
        rmse = np.sqrt(np.nan_to_num(np.square(mae_raw) * mask).mean())
        mape = np.nan_to_num((mae_raw / label) * mask).mean()
    return mae, rmse, mape


def seed_from_path(path):
    match = re.search(r"seed(\d+)", path)
    return match.group(1) if match else "baseline"


def model_files(dataset):
    baseline = "STWave_PEMS08.npz" if dataset == "PeMSD8" else "STWave_PEMS04.npz"
    return {
        "baseline": [baseline] if os.path.exists(baseline) else [],
        "temporal_only": sorted(glob.glob(f"result/STWave_{dataset}_split_seed*_preds_trues.npz")),
        "hard_subgraph": sorted(glob.glob(f"result/STWave_{dataset}_split_hardstwave_seed*_preds_trues.npz")),
        "stwave_context": sorted(glob.glob(f"result/STWave_{dataset}_split_stwave_context_seed*_preds_trues.npz")),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["PeMSD8", "PeMSD4"])
    parser.add_argument("--output", default="analysis/horizon_metrics.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    rows = []

    for dataset in args.datasets:
        files_by_model = model_files(dataset)
        for model_name, files in files_by_model.items():
            if not files:
                print(f"MISSING {dataset} {model_name}")
                continue
            first_pred, _ = load_npz(files[0])
            easy, hard = load_hard_nodes(f"data/{dataset}/hard_nodes.csv", first_pred.shape[2])

            for path in files:
                pred, true = load_npz(path)
                seed = seed_from_path(path)
                for horizon in range(pred.shape[1]):
                    group_data = {
                        "All": (pred[:, horizon : horizon + 1, :, :], true[:, horizon : horizon + 1, :, :]),
                        "Easy": (
                            pred[:, horizon : horizon + 1, easy, :],
                            true[:, horizon : horizon + 1, easy, :],
                        ),
                        "Hard": (
                            pred[:, horizon : horizon + 1, hard, :],
                            true[:, horizon : horizon + 1, hard, :],
                        ),
                    }
                    for group, (group_pred, group_true) in group_data.items():
                        mae, rmse, mape = metric(group_pred, group_true)
                        rows.append(
                            {
                                "dataset": dataset,
                                "model": model_name,
                                "seed": seed,
                                "horizon": horizon + 1,
                                "group": group,
                                "mae": mae,
                                "rmse": rmse,
                                "mape": mape,
                            }
                        )

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["dataset", "model", "seed", "horizon", "group", "mae", "rmse", "mape"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {args.output} rows={len(rows)}")
    for dataset in args.datasets:
        print(f"\n## {dataset}")
        for model_name in sorted({row["model"] for row in rows if row["dataset"] == dataset}):
            for group in ("All", "Hard"):
                selected = [row for row in rows if row["dataset"] == dataset and row["model"] == model_name and row["group"] == group]
                if not selected:
                    continue
                h1 = np.mean([row["mae"] for row in selected if row["horizon"] == 1])
                h6 = np.mean([row["mae"] for row in selected if row["horizon"] == 6])
                h12 = np.mean([row["mae"] for row in selected if row["horizon"] == 12])
                avg = np.mean([row["mae"] for row in selected])
                print(f"{model_name:16s} {group:4s} MAE avg={avg:.4f} h1={h1:.4f} h6={h6:.4f} h12={h12:.4f}")


if __name__ == "__main__":
    main()
