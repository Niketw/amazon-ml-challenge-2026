#!/usr/bin/env python3
"""Tune the final cross-encoder decision threshold on held-out anchors by F0.5.

Unlike ordinary pair-classification tuning, this counts GT matches that never
entered the bi-encoder top-K as false negatives.  The calibrated score therefore
reflects the complete retrieval+rereanking pipeline rather than only the pairs
that happened to be retrieved.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from split_utils import load_id_list

from cross_encoder_finetuning import (
    CorpusLoader,
    CrossEncoderConfig,
    CrossEncoderInference,
    setup_logging,
)


def fbeta_counts(tp: int, fp: int, fn: int, beta: float = 0.5):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    b2 = beta * beta
    f = (1 + b2) * p * r / (b2 * p + r) if (b2 * p + r) else 0.0
    return p, r, f


def tune_exact_threshold(scores: np.ndarray, labels: np.ndarray, total_gt_positives: int):
    """Exact sweep over unique score values using >= threshold decisions."""
    if len(scores) == 0:
        raise ValueError("No validation candidate scores available for threshold tuning.")
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order].astype(np.int64)

    tp = fp = 0
    best = {
        "threshold": 1.0,
        "precision": 0.0,
        "recall": 0.0,
        "f0.5": 0.0,
        "tp": 0,
        "fp": 0,
        "fn": total_gt_positives,
    }
    i = 0
    n = len(s)
    while i < n:
        threshold = float(s[i])
        j = i
        group_tp = group_fp = 0
        while j < n and s[j] == s[i]:
            if y[j] == 1:
                group_tp += 1
            else:
                group_fp += 1
            j += 1
        tp += group_tp
        fp += group_fp
        fn = max(total_gt_positives - tp, 0)
        p, r, f = fbeta_counts(tp, fp, fn, beta=0.5)
        candidate = {
            "threshold": threshold,
            "precision": p,
            "recall": r,
            "f0.5": f,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        # Tie-break toward precision, then the stricter/higher threshold.
        if (candidate["f0.5"], candidate["precision"], candidate["threshold"]) > (
            best["f0.5"], best["precision"], best["threshold"]
        ):
            best = candidate
        i = j
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--candidates", default="checkpoints/cross_encoder/candidates.json")
    p.add_argument("--adapter", required=True)
    p.add_argument("--base-model", default="Qwen/Qwen3-Reranker-4B")
    p.add_argument("--output", default="checkpoints/decision_config.json")
    p.add_argument("--scores-output", default="checkpoints/validation_pair_scores.parquet")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--anchor-ids", default=None, help="Explicit held-out calibration anchor IDs")
    p.add_argument("--max-seq-length", type=int, default=512)
    p.add_argument("--candidate-sources", default="source2,source3")
    p.add_argument("--log-file", default="logs/threshold_tuning.log")
    args = p.parse_args()

    logger = setup_logging(args.log_file)
    cfg = CrossEncoderConfig(data_dir=args.data_dir, val_fraction=args.val_fraction)
    corpus = CorpusLoader(cfg, logger)
    corpus.load()
    if args.anchor_ids:
        calibration_ids = load_id_list(args.anchor_ids)
        calibration_gt = {aid: corpus.gt_map[aid] for aid in calibration_ids if aid in corpus.gt_map}
        if not calibration_gt:
            raise RuntimeError("Calibration anchor file produced no usable GT anchors")
        logger.info(
            f"Using explicit calibration subset: {len(calibration_gt):,}/{len(calibration_ids):,} anchors"
        )
    else:
        calibration_gt = corpus.val_gt
    with open(args.candidates, "r", encoding="utf-8") as f:
        candidates = json.load(f)

    allowed_sources = {x.strip() for x in args.candidate_sources.split(",") if x.strip()}
    id_to_source = dict(zip(corpus.corpus_df["entity_id"], corpus.corpus_df["source_tag"]))

    scorer = CrossEncoderInference(
        base_model=args.base_model,
        adapter_path=args.adapter,
        instruction=cfg.reranker_instruction,
        max_seq_length=args.max_seq_length,
    )

    records = []
    pair_buf: list[tuple[str, str]] = []
    meta_buf: list[tuple[str, str, int]] = []
    flush_size = max(args.batch_size * 64, 512)

    def flush():
        nonlocal pair_buf, meta_buf, records
        if not pair_buf:
            return
        vals = scorer.score_pairs(pair_buf, batch_size=args.batch_size)
        for (aid, cid, label), score in zip(meta_buf, vals):
            records.append({
                "source1_entity_id": aid,
                "candidate_entity_id": cid,
                "label": label,
                "score": float(score),
            })
        pair_buf, meta_buf = [], []
        if len(records) % 10000 < flush_size:
            logger.info(f"Scored {len(records):,} validation candidate pairs ...")

    total_gt_positives = 0
    for aid, gt in calibration_gt.items():
        q = corpus.get_text(aid)
        if q is None:
            continue
        valid_gt = {
            x for x in gt
            if x in corpus.id_to_idx and id_to_source.get(x) in allowed_sources
        }
        total_gt_positives += len(valid_gt)
        seen = set()
        for cid in candidates.get(aid, []):
            if cid in seen or id_to_source.get(cid) not in allowed_sources:
                continue
            seen.add(cid)
            d = corpus.get_text(cid)
            if d is None:
                continue
            pair_buf.append((q, d))
            meta_buf.append((aid, cid, int(cid in valid_gt)))
            if len(pair_buf) >= flush_size:
                flush()
    flush()

    df = pd.DataFrame.from_records(records)
    if df.empty:
        raise RuntimeError("No validation pairs were scored. Check candidates and source filters.")
    Path(args.scores_output).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.scores_output, index=False)

    best = tune_exact_threshold(
        df["score"].to_numpy(dtype=np.float64),
        df["label"].to_numpy(dtype=np.int64),
        total_gt_positives=total_gt_positives,
    )
    best.update({
        "beta": 0.5,
        "validation_candidate_pairs": int(len(df)),
        "validation_gt_positive_links": int(total_gt_positives),
        "candidate_sources": sorted(allowed_sources),
        "adapter_path": args.adapter,
        "reranker_model": args.base_model,
        "max_seq_length": args.max_seq_length,
        "calibration_anchor_count": int(len(calibration_gt)),
        "calibration_anchor_ids_path": args.anchor_ids,
    })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)
    os.replace(tmp, args.output)

    logger.info(
        f"BEST THRESHOLD={best['threshold']:.8f}  "
        f"F0.5={best['f0.5']:.4f}  P={best['precision']:.4f}  "
        f"R={best['recall']:.4f}  TP={best['tp']} FP={best['fp']} FN={best['fn']}"
    )
    logger.info(f"Decision config -> {args.output}")


if __name__ == "__main__":
    main()
