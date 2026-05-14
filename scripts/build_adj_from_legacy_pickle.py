#!/usr/bin/env python3
import argparse
import pickle
from pathlib import Path

import numpy as np


def load_legacy_pickle(path: Path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    try:
        return pickle.loads(raw, encoding="latin1")
    except TypeError:
        return pickle.loads(raw)


def extract_adj(obj):
    if isinstance(obj, (list, tuple)):
        if len(obj) >= 3:
            cand = np.asarray(obj[2])
            if cand.ndim == 2 and cand.shape[0] == cand.shape[1]:
                return cand
        for x in obj:
            cand = np.asarray(x)
            if cand.ndim == 2 and cand.shape[0] == cand.shape[1]:
                return cand
    cand = np.asarray(obj)
    if cand.ndim == 2 and cand.shape[0] == cand.shape[1]:
        return cand
    raise ValueError("Cannot extract square adjacency matrix from pickle object")


def main():
    parser = argparse.ArgumentParser(description="Convert legacy adj pkl to adj.npy")
    parser.add_argument("--pkl", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-nodes", type=int, default=0)
    args = parser.parse_args()

    obj = load_legacy_pickle(args.pkl)
    adj = extract_adj(obj).astype(np.float32)

    if args.num_nodes > 0 and adj.shape != (args.num_nodes, args.num_nodes):
        raise ValueError(f"adj shape {adj.shape} != ({args.num_nodes}, {args.num_nodes})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, adj)

    nonzero = int(np.count_nonzero(adj))
    total = int(adj.size)
    print(f"saved: {args.output}")
    print(f"shape: {adj.shape}, nnz: {nonzero}/{total}, density: {nonzero / total:.6f}")


if __name__ == "__main__":
    main()
