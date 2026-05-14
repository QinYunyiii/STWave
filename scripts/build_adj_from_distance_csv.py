#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path

import numpy as np


def _try_parse_int(value: str):
    value = value.strip()
    if value == "":
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return int(float(value))
        except ValueError:
            return None


def _try_parse_float(value: str):
    value = value.strip()
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_edges(csv_path: Path):
    edges = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if first is None:
            return edges

        def parse_row(row):
            if len(row) < 3:
                return None
            src = _try_parse_int(row[0])
            dst = _try_parse_int(row[1])
            dist = _try_parse_float(row[2])
            if src is None or dst is None or dist is None:
                return None
            return src, dst, float(dist)

        parsed = parse_row(first)
        if parsed is not None:
            edges.append(parsed)

        for row in reader:
            parsed = parse_row(row)
            if parsed is not None:
                edges.append(parsed)
    return edges


def build_adj(edges, num_nodes: int, epsilon: float, undirected: bool):
    if not edges:
        raise ValueError("No valid edges parsed from csv")

    ids = set()
    for s, d, _ in edges:
        ids.add(s)
        ids.add(d)

    id_list = sorted(ids)
    if len(id_list) > num_nodes:
        raise ValueError(f"Unique sensor ids ({len(id_list)}) > num_nodes ({num_nodes})")

    if len(id_list) < num_nodes:
        max_id = max(id_list)
        min_id = min(id_list)
        if min_id >= 0 and max_id < num_nodes:
            id_list = list(range(num_nodes))
        else:
            raise ValueError(
                f"Unique sensor ids ({len(id_list)}) < num_nodes ({num_nodes}) and cannot infer missing ids"
            )

    id_to_idx = {sid: i for i, sid in enumerate(id_list)}

    dist_mx = np.full((num_nodes, num_nodes), np.inf, dtype=np.float64)
    np.fill_diagonal(dist_mx, 0.0)

    for s, d, c in edges:
        if s not in id_to_idx or d not in id_to_idx:
            continue
        i, j = id_to_idx[s], id_to_idx[d]
        if c < dist_mx[i, j]:
            dist_mx[i, j] = c

    if undirected:
        dist_mx = np.minimum(dist_mx, dist_mx.T)

    valid = np.isfinite(dist_mx) & (dist_mx > 0)
    if not np.any(valid):
        raise ValueError("No positive finite distance entries found")

    sigma = np.std(dist_mx[valid])
    if not math.isfinite(sigma) or sigma <= 0:
        sigma = np.mean(dist_mx[valid])
    if not math.isfinite(sigma) or sigma <= 0:
        sigma = 1.0

    adj = np.exp(-np.square(dist_mx / sigma))
    adj[~np.isfinite(adj)] = 0.0
    adj[adj < epsilon] = 0.0
    np.fill_diagonal(adj, 0.0)

    return adj.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Build adjacency matrix from node distance csv")
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--num-nodes", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--directed", action="store_true", help="Keep direction; default builds undirected adjacency")
    args = parser.parse_args()

    edges = load_edges(args.csv)
    adj = build_adj(
        edges=edges,
        num_nodes=args.num_nodes,
        epsilon=args.epsilon,
        undirected=(not args.directed),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, adj)

    nonzero = int(np.count_nonzero(adj))
    total = int(adj.size)
    print(f"saved: {args.output}")
    print(f"shape: {adj.shape}, nnz: {nonzero}/{total}, density: {nonzero / total:.6f}")


if __name__ == "__main__":
    main()
