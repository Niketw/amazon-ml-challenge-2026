#!/usr/bin/env python3
"""Final test inference: bi-encoder top-K -> cross-encoder -> calibrated threshold -> CSV."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cross_encoder_finetuning import CrossEncoderInference, setup_logging


def load_source(path: str, tag: str) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["entity_id", "text_norm"])
    df["entity_id"] = df["entity_id"].astype(str)
    df["text_norm"] = df["text_norm"].fillna("").astype(str)
    df["source_tag"] = tag
    if df["entity_id"].duplicated().any():
        raise ValueError(f"Duplicate entity_id values inside {path}")
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source1", default="data/processed/test_source1.parquet")
    p.add_argument("--source2", default="data/processed/test_source2.parquet")
    p.add_argument("--source3", default="data/processed/test_source3.parquet")
    p.add_argument("--bi-checkpoint", required=True)
    p.add_argument("--ce-adapter", required=True)
    p.add_argument("--decision-config", default="checkpoints/decision_config.json")
    p.add_argument("--output", default="output.csv")
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--bi-batch-size", type=int, default=512)
    p.add_argument("--ce-batch-size", type=int, default=16)
    p.add_argument("--anchor-chunk-size", type=int, default=512)
    p.add_argument("--bi-max-seq-length", type=int, default=128)
    p.add_argument("--log-file", default="logs/final_inference.log")
    args = p.parse_args()

    logger = setup_logging(args.log_file)
    with open(args.decision_config, "r", encoding="utf-8") as f:
        decision = json.load(f)
    threshold = float(decision["threshold"])
    base_reranker = decision.get("reranker_model", "Qwen/Qwen3-Reranker-4B")
    ce_max_len = int(decision.get("max_seq_length", 512))
    instruction = (
        "Given a business entity query, determine if the candidate document "
        "refers to the same real-world business."
    )

    s1 = load_source(args.source1, "source1")
    s2 = load_source(args.source2, "source2")
    s3 = load_source(args.source3, "source3")
    target = pd.concat([s2, s3], ignore_index=True)
    if target["entity_id"].duplicated().any():
        raise ValueError("entity_id must be unique across source2+source3")
    logger.info(f"Test rows: source1={len(s1):,}, source2={len(s2):,}, source3={len(s3):,}")

    import faiss
    from sentence_transformers import SentenceTransformer

    logger.info(f"Loading bi-encoder {args.bi_checkpoint}")
    bi = SentenceTransformer(args.bi_checkpoint)
    bi.max_seq_length = args.bi_max_seq_length
    prefix = "query: "  # kept identical to the training/retrieval code

    logger.info(f"Encoding {len(target):,} target entities ...")
    target_emb = bi.encode(
        [prefix + x for x in target["text_norm"].tolist()],
        batch_size=args.bi_batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
        precision="float32",
    )
    logger.info(f"Encoding {len(s1):,} source1 anchors ...")
    query_emb = bi.encode(
        [prefix + x for x in s1["text_norm"].tolist()],
        batch_size=args.bi_batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
        precision="float32",
    )

    cpu_index = faiss.IndexFlatIP(target_emb.shape[1])
    index = cpu_index
    gpu_res = None
    if hasattr(faiss, "get_num_gpus") and faiss.get_num_gpus() > 0 and hasattr(faiss, "StandardGpuResources"):
        gpu_res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(gpu_res, 0, cpu_index)
    index.add(target_emb)
    logger.info(f"Retrieving top-{args.top_k} candidates for all source1 anchors ...")
    _, nn = index.search(query_emb, args.top_k)

    # Release bi-encoder resources before loading the 4B reranker.
    del bi, target_emb, query_emb, index, cpu_index
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    target_ids = target["entity_id"].tolist()
    target_texts = target["text_norm"].tolist()
    anchor_ids = s1["entity_id"].tolist()
    anchor_texts = s1["text_norm"].tolist()

    logger.info(f"Loading cross-encoder adapter {args.ce_adapter}")
    ce = CrossEncoderInference(
        base_model=base_reranker,
        adapter_path=args.ce_adapter,
        instruction=instruction,
        max_seq_length=ce_max_len,
    )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["source1_entity_id", "matched_entity_ids"])
        writer.writeheader()

        for start in range(0, len(s1), args.anchor_chunk_size):
            end = min(start + args.anchor_chunk_size, len(s1))
            pairs: list[tuple[str, str]] = []
            meta: list[tuple[int, str]] = []
            for local_i, global_i in enumerate(range(start, end)):
                q = anchor_texts[global_i]
                for j in nn[global_i]:
                    jj = int(j)
                    if jj < 0:
                        continue
                    pairs.append((q, target_texts[jj]))
                    meta.append((local_i, target_ids[jj]))

            scores = ce.score_pairs(pairs, batch_size=args.ce_batch_size)
            chosen: list[list[tuple[float, str]]] = [[] for _ in range(end - start)]
            for (local_i, cid), score in zip(meta, scores):
                if score >= threshold:
                    chosen[local_i].append((float(score), cid))

            for local_i, global_i in enumerate(range(start, end)):
                chosen[local_i].sort(key=lambda x: (-x[0], x[1]))
                writer.writerow({
                    "source1_entity_id": anchor_ids[global_i],
                    "matched_entity_ids": ",".join(cid for _, cid in chosen[local_i]),
                })
            f.flush()
            logger.info(
                f"Final inference: {end:,}/{len(s1):,} anchors "
                f"({100*end/max(len(s1),1):.1f}%)"
            )

    logger.info(f"FINAL OUTPUT -> {args.output}")
    logger.info(f"Calibrated threshold = {threshold:.8f}")


if __name__ == "__main__":
    main()
