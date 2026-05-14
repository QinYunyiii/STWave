#!/usr/bin/env python3
import argparse
import configparser
import json
import math
from pathlib import Path

import numpy as np


DATASETS = {
    "PEMS04": {
        "traffic": "/mnt/BasicTS/datasets/PEMS/PEMS04.npz",
        "adj": "data/PeMSD4/adj.npy",
        "temadj": "data/PeMSD4/temadj.npy",
        "baseline": "STWave_PEMS04.npz",
        "wave": "db1",
    },
    "PEMS08": {
        "traffic": "/mnt/BasicTS/datasets/PEMS/PEMS08.npz",
        "adj": "data/PeMSD8/adj.npy",
        "temadj": "data/PeMSD8/temadj.npy",
        "baseline": "STWave_PEMS08.npz",
        "wave": "coif1",
    },
}


def masked_metrics(pred, true):
    mask = true != 0
    mask = mask.astype(np.float32)
    mask_mean = mask.mean()
    if mask_mean == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan")}
    scaled_mask = mask / mask_mean
    abs_err = np.abs(pred - true).astype(np.float32)
    mae = np.nan_to_num(abs_err * scaled_mask).mean()
    rmse = np.sqrt(np.nan_to_num(np.square(abs_err) * scaled_mask).mean())
    mape = np.nan_to_num((abs_err / true) * scaled_mask).mean()
    return {"mae": float(mae), "rmse": float(rmse), "mape": float(mape)}


def node_mae(pred, true):
    axes = tuple(axis for axis in range(pred.ndim) if axis != 2)
    mask = (true != 0).astype(np.float32)
    abs_err = np.abs(pred - true).astype(np.float32) * mask
    denom = mask.sum(axis=axes)
    numer = abs_err.sum(axis=axes)
    mae = np.divide(numer, denom, out=np.full_like(numer, np.inf), where=denom != 0)
    return np.squeeze(mae)


def write_config(path, dataset_name, cuda, max_epoch):
    data_dir = Path("/mnt/STWave") / "data" / f"{dataset_name}_keep80"
    cpt_dir = Path("/mnt/STWave") / "cpt" / f"{dataset_name}_keep80"
    log_dir = Path("/mnt/STWave") / "log" / f"{dataset_name}_keep80"
    cpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    cfg = configparser.ConfigParser()
    cfg["file"] = {
        "traffic": str(data_dir / f"{dataset_name}_keep80.npz"),
        "adj": str(data_dir / "adj.npy"),
        "temadj": str(data_dir / "temadj.npy"),
        "model": str(cpt_dir / "saved_model"),
        "log": str(log_dir / "log"),
    }
    cfg["data"] = {
        "input_len": "12",
        "output_len": "12",
        "train_ratio": "0.6",
        "val_ratio": "0.2",
        "test_ratio": "0.2",
    }
    cfg["train"] = {
        "cuda": str(cuda),
        "max_epoch": str(max_epoch),
        "batch_size": "64",
        "learning_rate": "0.001",
        "seed": "1",
        "early_stop_patience": "30",
        "early_stop_min_delta": "0.0",
    }
    cfg["param"] = {
        "layers": "2",
        "heads": "8",
        "dims": "16",
        "samples": "1",
        "wave": DATASETS[dataset_name]["wave"],
        "level": "1",
    }
    with path.open("w") as f:
        cfg.write(f)


def prepare_dataset(root, dataset_name, cuda, max_epoch, remove_ratio):
    spec = DATASETS[dataset_name]
    baseline = np.load(root / spec["baseline"])
    preds = baseline["preds"]
    trues = baseline["trues"]
    per_node_mae = node_mae(preds, trues)

    num_nodes = per_node_mae.shape[0]
    remove_count = int(round(num_nodes * remove_ratio))
    worst_indices = np.argsort(-per_node_mae)[:remove_count]
    keep_indices = np.setdiff1d(np.arange(num_nodes), worst_indices)

    traffic_path = Path(spec["traffic"])
    traffic = np.load(traffic_path)["data"]
    adj = np.load(root / spec["adj"])
    temadj = np.load(root / spec["temadj"])

    if traffic.shape[1] != num_nodes:
        raise ValueError(f"{dataset_name}: traffic nodes {traffic.shape[1]} != baseline nodes {num_nodes}")

    out_dir = root / "data" / f"{dataset_name}_keep80"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{dataset_name}_keep80.npz", data=traffic[:, keep_indices, :])
    np.save(out_dir / "adj.npy", adj[np.ix_(keep_indices, keep_indices)])
    np.save(out_dir / "temadj.npy", temadj[np.ix_(keep_indices, keep_indices)])
    np.save(out_dir / "keep_indices.npy", keep_indices.astype(np.int64))
    np.save(out_dir / "removed_indices.npy", np.sort(worst_indices).astype(np.int64))
    np.save(out_dir / "baseline_node_mae.npy", per_node_mae.astype(np.float32))

    baseline_all = masked_metrics(preds, trues)
    baseline_keep = masked_metrics(preds[:, :, keep_indices, :], trues[:, :, keep_indices, :])
    baseline_removed = masked_metrics(preds[:, :, worst_indices, :], trues[:, :, worst_indices, :])
    summary = {
        "dataset": dataset_name,
        "source_traffic": str(traffic_path),
        "baseline_npz": str(root / spec["baseline"]),
        "remove_ratio": remove_ratio,
        "num_nodes_original": int(num_nodes),
        "num_nodes_removed": int(remove_count),
        "num_nodes_kept": int(keep_indices.size),
        "kept_fraction": float(keep_indices.size / num_nodes),
        "removed_indices": np.sort(worst_indices).astype(int).tolist(),
        "worst_nodes_desc": [
            {"node": int(idx), "mae": float(per_node_mae[idx])}
            for idx in np.argsort(-per_node_mae)[: min(20, remove_count)]
        ],
        "baseline_all_nodes": baseline_all,
        "baseline_keep_nodes": baseline_keep,
        "baseline_removed_nodes": baseline_removed,
    }
    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    config_path = root / "config" / "generated" / f"{dataset_name}_keep80.conf"
    write_config(config_path, dataset_name, cuda, max_epoch)
    return summary, config_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["PEMS04", "PEMS08"], choices=sorted(DATASETS))
    parser.add_argument("--remove-ratio", type=float, default=0.2)
    parser.add_argument("--max-epoch", type=int, default=200)
    parser.add_argument("--cuda-pems04", type=int, default=5)
    parser.add_argument("--cuda-pems08", type=int, default=6)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cuda_map = {"PEMS04": args.cuda_pems04, "PEMS08": args.cuda_pems08}
    for dataset_name in args.datasets:
        summary, config_path = prepare_dataset(
            root=root,
            dataset_name=dataset_name,
            cuda=cuda_map[dataset_name],
            max_epoch=args.max_epoch,
            remove_ratio=args.remove_ratio,
        )
        print(
            f"{dataset_name}: kept {summary['num_nodes_kept']}/"
            f"{summary['num_nodes_original']} nodes; config={config_path}"
        )
        print(
            "  baseline all MAE={:.4f}, keep80 MAE={:.4f}, removed MAE={:.4f}".format(
                summary["baseline_all_nodes"]["mae"],
                summary["baseline_keep_nodes"]["mae"],
                summary["baseline_removed_nodes"]["mae"],
            )
        )


if __name__ == "__main__":
    main()
