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


def load_npz(path):
    data = np.load(path)
    keys = set(data.files)
    pred_key = "preds" if "preds" in keys else "prediction"
    true_key = "trues" if "trues" in keys else "truth"
    return data[pred_key], data[true_key]


def metric(pred, label):
    with np.errstate(divide="ignore", invalid="ignore"):
        mask = (label != 0).astype(np.float32)
        mask /= np.mean(mask)
        mae_raw = np.abs(pred - label).astype(np.float32)
        mae = np.nan_to_num(mae_raw * mask).mean()
        rmse = np.sqrt(np.nan_to_num(np.square(mae_raw) * mask).mean())
        mape = np.nan_to_num((mae_raw / label) * mask).mean()
    return np.array([mae, rmse, mape], dtype=float)


def eval_file(path, easy, hard):
    pred, true = load_npz(path)
    return {
        "All": metric(pred, true),
        "Easy": metric(pred[:, :, easy, :], true[:, :, easy, :]),
        "Hard": metric(pred[:, :, hard, :], true[:, :, hard, :]),
    }


def fmt(arr):
    return f"{arr[0]:.4f}/{arr[1]:.4f}/{arr[2]:.4f}"


def fmt_mean_std(values):
    values = np.stack(values)
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=0)
    return mean, std, f"{fmt(mean)} +/- {std[0]:.4f}/{std[1]:.4f}/{std[2]:.4f}"


def summarize_group(dataset, name, files, hard_file):
    if not files:
        return None
    pred, _ = load_npz(files[0])
    easy, hard = load_hard_nodes(hard_file, pred.shape[2])
    by_group = {"All": [], "Easy": [], "Hard": []}
    seed_rows = []
    for path in files:
        values = eval_file(path, easy, hard)
        seed_match = re.search(r"seed(\d+)", path)
        seed = seed_match.group(1) if seed_match else "-"
        seed_rows.append((seed, values))
        for group in by_group:
            by_group[group].append(values[group])
    summary = {}
    for group in by_group:
        mean, std, text = fmt_mean_std(by_group[group])
        summary[group] = {"mean": mean, "std": std, "text": text}
    return {"dataset": dataset, "name": name, "files": files, "summary": summary, "seeds": seed_rows}


def main():
    configs = []
    for dataset, baseline, hard_file in [
        ("PeMSD8", "STWave_PEMS08.npz", "data/PeMSD8/hard_nodes.csv"),
        ("PeMSD4", "STWave_PEMS04.npz", "data/PeMSD4/hard_nodes.csv"),
    ]:
        configs.append((dataset, "baseline", [baseline], hard_file))
        configs.append(
            (
                dataset,
                "temporal_only",
                sorted(glob.glob(f"result/STWave_{dataset}_split_seed*_preds_trues.npz")),
                hard_file,
            )
        )
        configs.append(
            (
                dataset,
                "hard_stwave_alpha0",
                sorted(glob.glob(f"result/STWave_{dataset}_split_hardstwave_seed*_preds_trues.npz")),
                hard_file,
            )
        )
        for alpha_tag in ("0p1", "0p3", "0p5"):
            configs.append(
                (
                    dataset,
                    f"hard_stwave_alpha{alpha_tag}",
                    sorted(
                        glob.glob(
                            f"result/STWave_{dataset}_split_hardstwave_alpha{alpha_tag}_seed*_preds_trues.npz"
                        )
                    ),
                    hard_file,
                )
            )

    all_results = []
    for dataset, name, files, hard_file in configs:
        result = summarize_group(dataset, name, files, hard_file)
        if result is None:
            print(f"MISSING {dataset} {name}")
            continue
        all_results.append(result)
        print(f"\n## {dataset} | {name} | n={len(files)}")
        for group in ("All", "Easy", "Hard"):
            print(f"{group}: {result['summary'][group]['text']}")

    print("\n## compact")
    for dataset in ("PeMSD8", "PeMSD4"):
        print(f"\n{dataset}")
        for result in [r for r in all_results if r["dataset"] == dataset]:
            all_mae = result["summary"]["All"]["mean"][0]
            easy_mae = result["summary"]["Easy"]["mean"][0]
            hard_mae = result["summary"]["Hard"]["mean"][0]
            all_rmse = result["summary"]["All"]["mean"][1]
            hard_rmse = result["summary"]["Hard"]["mean"][1]
            print(
                f"{result['name']}: "
                f"AllMAE={all_mae:.4f}, EasyMAE={easy_mae:.4f}, "
                f"HardMAE={hard_mae:.4f}, AllRMSE={all_rmse:.4f}, HardRMSE={hard_rmse:.4f}"
            )


if __name__ == "__main__":
    main()
