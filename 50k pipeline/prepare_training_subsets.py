#!/usr/bin/env python3
"""Create deterministic, mutually-disjoint GT anchor subsets.

Default split:
  * 50,000 anchors for bi-encoder training
  * 50,000 DIFFERENT anchors for cross-encoder training
  * 5,000 anchors for model-selection validation
  * 5,000 anchors for final F0.5 threshold calibration

Only anchors with at least one non-empty GT match are eligible.  The two 50k
training sets are guaranteed disjoint, and neither overlaps validation/calibration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from split_utils import save_id_list


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--output-dir", default="checkpoints/subsets")
    p.add_argument("--bi-size", type=int, default=50_000)
    p.add_argument("--ce-size", type=int, default=50_000)
    p.add_argument("--validation-size", type=int, default=5_000)
    p.add_argument("--calibration-size", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    gt_path = Path(args.data_dir) / "train_ground_truth.tsv"
    gt = pd.read_csv(gt_path, sep="\t", dtype=str).fillna("")
    gt.columns = gt.columns.str.strip()
    needed = {"source1_entity_id", "matched_entity_ids"}
    if not needed.issubset(gt.columns):
        raise ValueError(f"Ground truth must contain {sorted(needed)}")

    eligible = []
    for _, row in gt.iterrows():
        aid = str(row["source1_entity_id"]).strip()
        mids = [x.strip() for x in str(row["matched_entity_ids"]).split(",") if x.strip()]
        if aid and mids:
            eligible.append(aid)
    # Defensive de-duplication while preserving deterministic base order.
    eligible = sorted(set(eligible))

    total_requested = args.bi_size + args.ce_size + args.validation_size + args.calibration_size
    if len(eligible) < total_requested:
        raise RuntimeError(
            f"Need at least {total_requested:,} eligible GT anchors for the requested disjoint split, "
            f"but found {len(eligible):,}. Reduce one or more split sizes explicitly."
        )

    rng = np.random.RandomState(args.seed)
    rng.shuffle(eligible)
    i = 0
    bi = eligible[i:i + args.bi_size]; i += args.bi_size
    ce = eligible[i:i + args.ce_size]; i += args.ce_size
    val = eligible[i:i + args.validation_size]; i += args.validation_size
    calib = eligible[i:i + args.calibration_size]; i += args.calibration_size

    # Hard assertions against accidental leakage.
    sets = {"bi_train": set(bi), "ce_train": set(ce), "validation": set(val), "calibration": set(calib)}
    names = list(sets)
    for a_idx, a in enumerate(names):
        for b in names[a_idx + 1:]:
            overlap = sets[a] & sets[b]
            if overlap:
                raise AssertionError(f"Subset leak between {a} and {b}: {len(overlap)} anchors")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "bi_train": out / "bi_train_ids.json",
        "ce_train": out / "ce_train_ids.json",
        "validation": out / "validation_ids.json",
        "calibration": out / "calibration_ids.json",
    }
    save_id_list(paths["bi_train"], bi)
    save_id_list(paths["ce_train"], ce)
    save_id_list(paths["validation"], val)
    save_id_list(paths["calibration"], calib)

    h = hashlib.sha256()
    for aid in bi + ce + val + calib:
        h.update(aid.encode("utf-8")); h.update(b"\n")

    manifest = {
        "seed": args.seed,
        "eligible_gt_anchors": len(eligible),
        "bi_train_size": len(bi),
        "ce_train_size": len(ce),
        "validation_size": len(val),
        "calibration_size": len(calib),
        "disjoint": True,
        "fingerprint_sha256": h.hexdigest(),
        "paths": {k: str(v.resolve()) for k, v in paths.items()},
    }
    tmp = out / "subset_manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(out / "subset_manifest.json")

    print("Prepared deterministic disjoint GT subsets:")
    print(f"  bi train:     {len(bi):,}")
    print(f"  cross train:  {len(ce):,}")
    print(f"  validation:   {len(val):,}")
    print(f"  calibration:  {len(calib):,}")
    print(f"  manifest:     {(out / 'subset_manifest.json').resolve()}")


if __name__ == "__main__":
    main()
