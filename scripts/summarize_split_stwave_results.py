import glob
import os
import re

import numpy as np


def load_hard_nodes(path, num_nodes):
    with open(path) as f:
        first = f.readline().strip()
        rest = f.read().strip().replace(",", "\n").splitlines()
    if first and first.lower() not in ("node", "node_id"):
        rest = [first] + rest
    hard = np.array(sorted({int(float(x.strip())) for x in rest if x.strip()}), dtype=int)
    hard_set = set(hard.tolist())
    easy = np.array([idx for idx in range(num_nodes) if idx not in hard_set], dtype=int)
    return easy, hard


def metric(pred, label):
    with np.errstate(divide="ignore", invalid="ignore"):
        mask = (label != 0).astype(np.float32)
        mask /= np.mean(mask)
        mae_raw = np.abs(pred - label).astype(np.float32)
        rmse_raw = np.square(mae_raw)
        mape_raw = mae_raw / label
        mae = np.nan_to_num(mae_raw * mask).mean()
        rmse = np.sqrt(np.nan_to_num(rmse_raw * mask).mean())
        mape = np.nan_to_num(mape_raw * mask).mean()
    return np.array([mae, rmse, mape], dtype=float)


def load_npz(path):
    data = np.load(path)
    keys = set(data.files)
    pred_key = "preds" if "preds" in keys else "prediction"
    true_key = "trues" if "trues" in keys else "truth"
    return data[pred_key], data[true_key]


def eval_file(path, easy_idx, hard_idx):
    pred, true = load_npz(path)
    return {
        "All": metric(pred, true),
        "Easy": metric(pred[:, :, easy_idx, :], true[:, :, easy_idx, :]),
        "Hard": metric(pred[:, :, hard_idx, :], true[:, :, hard_idx, :]),
    }


def fmt(values):
    return f"{values[0]:.4f}/{values[1]:.4f}/{values[2]:.4f}"


def fmt_mean_std(values):
    arr = np.stack(values)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0, ddof=0)
    return f"{fmt(mean)} +/- {std[0]:.4f}/{std[1]:.4f}/{std[2]:.4f}"


def main():
    configs = [
        ("PeMSD8", "Baseline STWave", "STWave_PEMS08.npz", "data/PeMSD8/hard_nodes.csv"),
        (
            "PeMSD8",
            "Split temporal_only",
            "result/STWave_PeMSD8_split_seed*_preds_trues.npz",
            "data/PeMSD8/hard_nodes.csv",
        ),
        (
            "PeMSD8",
            "Split hard_subgraph_STWave",
            "result/STWave_PeMSD8_split_hardstwave_seed*_preds_trues.npz",
            "data/PeMSD8/hard_nodes.csv",
        ),
        ("PeMSD4", "Baseline STWave", "STWave_PEMS04.npz", "data/PeMSD4/hard_nodes.csv"),
        (
            "PeMSD4",
            "Split temporal_only",
            "result/STWave_PeMSD4_split_seed*_preds_trues.npz",
            "data/PeMSD4/hard_nodes.csv",
        ),
        (
            "PeMSD4",
            "Split hard_subgraph_STWave",
            "result/STWave_PeMSD4_split_hardstwave_seed*_preds_trues.npz",
            "data/PeMSD4/hard_nodes.csv",
        ),
    ]

    for dataset, name, pattern, hard_file in configs:
        files = sorted(glob.glob(pattern)) if "*" in pattern else ([pattern] if os.path.exists(pattern) else [])
        if not files:
            print(f"\n## {dataset} | {name} | MISSING: {pattern}")
            continue

        pred, _ = load_npz(files[0])
        easy_idx, hard_idx = load_hard_nodes(hard_file, pred.shape[2])
        print(
            f"\n## {dataset} | {name} | files={len(files)} | "
            f"N={pred.shape[2]} easy={len(easy_idx)} hard={len(hard_idx)}"
        )

        metrics_by_group = {"All": [], "Easy": [], "Hard": []}
        for path in files:
            metrics = eval_file(path, easy_idx, hard_idx)
            match = re.search(r"seed(\d+)", path)
            seed = match.group(1) if match else "-"
            print(
                f"seed {seed}: "
                f"All {fmt(metrics['All'])} | "
                f"Easy {fmt(metrics['Easy'])} | "
                f"Hard {fmt(metrics['Hard'])}"
            )
            for group in metrics_by_group:
                metrics_by_group[group].append(metrics[group])

        for group in ("All", "Easy", "Hard"):
            print(f"{group} mean: {fmt_mean_std(metrics_by_group[group])}")


if __name__ == "__main__":
    main()
