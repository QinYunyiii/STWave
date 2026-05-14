#!/usr/bin/env python3
import argparse
import os
from typing import Dict, List, Optional, Tuple

import numpy as np


DATASET_DIR_MAP: Dict[str, str] = {
    "PEMS03": "PeMSD3",
    "PEMS04": "PeMSD4",
    "PEMS07": "PeMSD7",
    "PEMS08": "PeMSD8",
    "PEMS-BAY": "PEMSBAY",
    "METR-LA": "METRLA",
}

PREFERRED_KEYS: Tuple[str, ...] = (
    "data",
    "x",
    "X",
    "traffic",
    "flow",
    "values",
)


def parse_datasets(value: str) -> List[str]:
    items = [x.strip() for x in value.split(",") if x.strip()]
    if not items:
        raise ValueError("Empty datasets list")
    return items


def find_source_npz(ds: str, src_pems: str, src_root: str) -> Optional[str]:
    candidates = [
        os.path.join(src_pems, f"{ds}.npz"),
        os.path.join(src_root, f"{ds}.npz"),
        os.path.join(src_root, "PEMS", f"{ds}.npz"),
    ]
    seen = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if os.path.isfile(path):
            return path
    return None


def pick_array(npz_obj: np.lib.npyio.NpzFile) -> Tuple[np.ndarray, str]:
    for key in PREFERRED_KEYS:
        if key in npz_obj.files:
            return npz_obj[key], key

    for key in npz_obj.files:
        arr = npz_obj[key]
        if isinstance(arr, np.ndarray) and arr.ndim >= 2:
            return arr, key

    key = npz_obj.files[0]
    return npz_obj[key], key


def normalize_array(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.ndim == 2:
        arr = arr[..., None]

    if arr.ndim > 3:
        arr = arr.reshape(arr.shape[0], arr.shape[1], -1)

    if arr.ndim != 3:
        raise ValueError(f"Expected final ndim=3, got shape={arr.shape}")

    return arr.astype(np.float32, copy=False)


def convert_one(
    ds: str, src_path: str, target_root: str, force: bool, dry_run: bool
) -> Tuple[str, str, Tuple[int, ...]]:
    subdir = DATASET_DIR_MAP.get(ds, ds)
    out_dir = os.path.join(target_root, subdir)
    out_path = os.path.join(out_dir, "data.npz")

    if not dry_run:
        os.makedirs(out_dir, exist_ok=True)

    if (not force) and os.path.isfile(out_path) and (
        os.path.getmtime(out_path) >= os.path.getmtime(src_path)
    ):
        try:
            with np.load(out_path) as out_npz:
                out_shape = tuple(out_npz["data"].shape) if "data" in out_npz.files else tuple()
            return out_path, "skip_up_to_date", out_shape
        except Exception:
            # Existing output is unreadable/corrupted; rebuild from source.
            pass

    with np.load(src_path) as npz_obj:
        arr, src_key = pick_array(npz_obj)
    arr = normalize_array(arr)

    if not dry_run:
        np.savez_compressed(out_path, data=arr)

    return out_path, src_key, tuple(arr.shape)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert npz files into STWave data/<dataset>/data.npz format"
    )
    parser.add_argument(
        "--datasets",
        default="PEMS07,PEMS04,PEMS03,PEMS-BAY,METR-LA",
        help="Comma-separated datasets, e.g. PEMS07,PEMS04,PEMS03,PEMS-BAY,METR-LA",
    )
    parser.add_argument(
        "--src-pems", default="/mnt/BasicTS/datasets/PEMS", help="Primary npz directory"
    )
    parser.add_argument(
        "--src-root", default="/mnt/BasicTS/datasets", help="Fallback npz directory"
    )
    parser.add_argument("--target-root", default="/mnt/STWave/data", help="STWave data root")
    parser.add_argument(
        "--force", action="store_true", help="Force overwrite even if output is newer"
    )
    parser.add_argument("--dry-run", action="store_true", help="Only print planned actions")
    args = parser.parse_args()

    datasets = parse_datasets(args.datasets)

    ok = 0
    skipped = 0
    missing = []

    print(f"[convert] src_pems={args.src_pems}")
    print(f"[convert] src_root={args.src_root}")
    print(f"[convert] target_root={args.target_root}")
    print(f"[convert] datasets={','.join(datasets)}")

    for ds in datasets:
        src = find_source_npz(ds, args.src_pems, args.src_root)
        if src is None:
            missing.append(ds)
            print(f"[MISS] {ds}: not found in {args.src_pems} or {args.src_root}")
            continue

        try:
            out, src_key, shape = convert_one(ds, src, args.target_root, args.force, args.dry_run)
        except Exception as exc:
            print(f"[FAIL] {ds}: {exc}")
            continue

        if src_key == "skip_up_to_date":
            skipped += 1
            print(f"[SKIP] {ds}: up-to-date -> {out} shape={shape}")
        else:
            ok += 1
            print(f"[OK]   {ds}: {src} (key={src_key}) -> {out} shape={shape}")

    print(f"[summary] converted={ok}, skipped={skipped}, missing={len(missing)}")
    if missing:
        print(f"[summary] missing datasets: {','.join(missing)}")


if __name__ == "__main__":
    main()
