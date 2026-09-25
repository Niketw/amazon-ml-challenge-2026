#!/usr/bin/env python3
"""
Iterative Hard-Negative Mining & Bi-Encoder Fine-Tuning Pipeline
=================================================================
Entity resolution via contrastive learning on multilingual business data.

Architecture:
  For each round t = 1 … MAX_ROUNDS:
    1. Encode full corpus → FAISS ANN index
    2. Mine hard negatives using ground-truth TSV
    3. Free GPU/CPU memory (index + embeddings)
    4. Fine-tune bi-encoder with MultipleNegativesRankingLoss
    5. Validate Recall@K → early-stop on saturation
    6. Reload checkpoint for next round

Data contract (see datasetdata.md):
  - 3 Parquet source files with `entity_id` and `text_norm`
  - 1 TSV ground-truth file: source1_entity_id → matched_entity_ids (comma-sep)
"""

from __future__ import annotations

import gc
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from split_utils import load_id_list, subset_gt

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import (
    InputExample,
    SentenceTransformer,
    losses,
)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from torch.utils.data import DataLoader

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    """All tuneable knobs in one place."""

    # Paths
    data_dir: str = "data/processed"
    checkpoint_dir: str = "./checkpoints"
    log_file: str = "pipeline.log"
    state_file: str = "./checkpoints/pipeline_state.json"  # Resume state

    # Source file names (relative to data_dir)
    source_files: list[str] = field(
        default_factory=lambda: [
            "train_source1.parquet",
            "train_source2.parquet",
            "train_source3.parquet",
        ]
    )
    ground_truth_file: str = "train_ground_truth.tsv"

    # Model
    base_model: str = "intfloat/multilingual-e5-large"
    max_seq_length: int = 128
    query_prefix: str = "query: "  # E5 symmetric search prefix

    # Mining
    top_k: int = 30  # Candidates retrieved per anchor
    max_hard_negatives_per_anchor: int = 7  # Cap HN per anchor for balance
    faiss_use_gpu: bool = True  # Use GPU FAISS if available

    # Training
    max_rounds: int = 5
    epochs_per_round: int = 1
    batch_size: int = 64
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    fp16: bool = True
    bf16: bool = False  # Set True on Ampere+ if fp16 is False

    # Encoding
    encode_batch_size: int = 512

    # Validation
    val_fraction: float = 0.05  # Fraction of GT rows held out for validation
    recall_k_values: list[int] = field(default_factory=lambda: [1, 5, 10, 30])
    convergence_threshold: float = 0.005  # 0.5% minimum Recall@10 gain
    primary_recall_k: int = 10  # Which Recall@K drives early stopping

    # Explicit GT subsets. When supplied, these override val_fraction splitting.
    train_anchor_ids_path: Optional[str] = None
    val_anchor_ids_path: Optional[str] = None
    # For the 50k methodology, only anchors in the selected train/validation
    # sets plus their GT positives are encoded/mined during bi-encoder tuning.
    subset_only_corpus: bool = False

    # Reproducibility
    seed: int = 42


# ──────────────────────────────────────────────────────────────────────
# Logging setup
# ──────────────────────────────────────────────────────────────────────

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("hnm_pipeline")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ──────────────────────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────────────────────

class CorpusLoader:
    """
    Loads and joins the multi-file Parquet + TSV architecture.

    Builds:
      - corpus_df: unified DataFrame (entity_id, text_norm, source_tag)
      - id_to_idx / idx_to_id: fast bidirectional lookups
      - gt_map: {anchor_id → set(matched_ids)}
      - train_gt / val_gt: train/val split of ground truth
    """

    def __init__(self, cfg: PipelineConfig, logger: logging.Logger):
        self.cfg = cfg
        self.logger = logger
        self.corpus_df: pd.DataFrame = pd.DataFrame()
        self.id_to_idx: dict[str, int] = {}
        self.idx_to_id: dict[int, str] = {}
        self.gt_map: dict[str, set[str]] = {}
        self.train_gt: dict[str, set[str]] = {}
        self.val_gt: dict[str, set[str]] = {}

    def load(self) -> None:
        t0 = time.perf_counter()
        data_dir = Path(self.cfg.data_dir)

        # Load the full text table on CPU.  With subset_only_corpus=True we
        # immediately reduce it before any GPU encoding takes place.
        frames = []
        for i, fname in enumerate(self.cfg.source_files, start=1):
            path = data_dir / fname
            self.logger.info(f"Loading {path} ...")
            df = pd.read_parquet(path, columns=["entity_id", "text_norm"])
            df["entity_id"] = df["entity_id"].astype(str)
            df["text_norm"] = df["text_norm"].fillna("").astype(str)
            df["source_tag"] = f"source{i}"
            frames.append(df)
            self.logger.info(f"  -> {len(df):,} rows loaded.")
        full_corpus = pd.concat(frames, ignore_index=True)
        if full_corpus["entity_id"].duplicated().any():
            sample = full_corpus.loc[full_corpus["entity_id"].duplicated(keep=False), "entity_id"].head(10).tolist()
            raise ValueError(f"entity_id must be unique across corpus; sample duplicates: {sample}")

        gt_path = data_dir / self.cfg.ground_truth_file
        self.logger.info(f"Loading ground truth from {gt_path} ...")
        gt_df = pd.read_csv(gt_path, sep="\t", dtype=str).fillna("")
        gt_df.columns = gt_df.columns.str.strip()
        required = {"source1_entity_id", "matched_entity_ids"}
        if not required.issubset(gt_df.columns):
            raise ValueError(f"Ground truth must contain columns {sorted(required)}")
        for _, row in gt_df.iterrows():
            aid = str(row["source1_entity_id"]).strip()
            mids = {x.strip() for x in str(row["matched_entity_ids"]).split(",") if x.strip()}
            if aid and mids:
                self.gt_map[aid] = mids

        if self.cfg.train_anchor_ids_path:
            train_ids = load_id_list(self.cfg.train_anchor_ids_path)
            val_ids = load_id_list(self.cfg.val_anchor_ids_path)
            if not val_ids:
                raise ValueError("--train-ids requires a non-empty --val-ids file")
            if set(train_ids) & set(val_ids):
                raise ValueError("Bi-encoder train and validation anchor files overlap")
            self.train_gt = subset_gt(self.gt_map, train_ids)
            self.val_gt = subset_gt(self.gt_map, val_ids)
            missing_train = len(train_ids) - len(self.train_gt)
            missing_val = len(val_ids) - len(self.val_gt)
            if missing_train or missing_val:
                self.logger.warning(
                    f"Requested anchor IDs missing usable GT: train={missing_train:,}, val={missing_val:,}"
                )
            self.logger.info(
                f"Explicit GT subsets -> train={len(self.train_gt):,}, val={len(self.val_gt):,}"
            )
        else:
            self._split_ground_truth()

        if not self.train_gt or not self.val_gt:
            raise RuntimeError("Bi-encoder train/validation GT subsets must both be non-empty")

        if self.cfg.subset_only_corpus:
            active_ids = set(self.train_gt) | set(self.val_gt)
            for mids in self.train_gt.values():
                active_ids.update(mids)
            for mids in self.val_gt.values():
                active_ids.update(mids)
            before = len(full_corpus)
            self.corpus_df = full_corpus[full_corpus["entity_id"].isin(active_ids)].copy().reset_index(drop=True)
            self.logger.info(
                f"Subset-only bi-encoder corpus: {len(self.corpus_df):,}/{before:,} rows "
                f"(selected anchors + their GT positives only)"
            )
        else:
            self.corpus_df = full_corpus.reset_index(drop=True)

        self.id_to_idx = {eid: idx for idx, eid in enumerate(self.corpus_df["entity_id"].tolist())}
        self.idx_to_id = {idx: eid for eid, idx in self.id_to_idx.items()}

        elapsed = time.perf_counter() - t0
        self.logger.info(
            f"Data loading complete in {elapsed:.1f}s; corpus={len(self.corpus_df):,}, "
            f"train anchors={len(self.train_gt):,}, val anchors={len(self.val_gt):,}"
        )

    def _split_ground_truth(self) -> None:
        rng = np.random.RandomState(self.cfg.seed)
        anchor_ids = sorted(self.gt_map.keys())
        rng.shuffle(anchor_ids)
        n_val = max(1, int(len(anchor_ids) * self.cfg.val_fraction))
        self.val_gt = {aid: self.gt_map[aid] for aid in anchor_ids[:n_val]}
        self.train_gt = {aid: self.gt_map[aid] for aid in anchor_ids[n_val:]}
        self.logger.info(
            f"GT split -> train: {len(self.train_gt):,}  val: {len(self.val_gt):,}"
        )

    def get_text(self, entity_id: str) -> Optional[str]:
        """Look up text_norm by entity_id (O(1) via index)."""
        idx = self.id_to_idx.get(entity_id)
        if idx is None:
            return None
        return self.corpus_df.at[idx, "text_norm"]

    def get_texts_batch(self, entity_ids: list[str]) -> list[str]:
        """Vectorized text lookup for a batch of IDs."""
        idxs = [self.id_to_idx[eid] for eid in entity_ids if eid in self.id_to_idx]
        return self.corpus_df.iloc[idxs]["text_norm"].tolist()


# ──────────────────────────────────────────────────────────────────────
# Encoding & FAISS Indexing
# ──────────────────────────────────────────────────────────────────────

class EncoderIndexer:
    """Encode the full corpus and build a FAISS inner-product index."""

    def __init__(self, cfg: PipelineConfig, logger: logging.Logger):
        self.cfg = cfg
        self.logger = logger
        self.embeddings: Optional[np.ndarray] = None
        self.index: Optional[faiss.Index] = None

    def encode_corpus(
        self, model: SentenceTransformer, texts: list[str]
    ) -> np.ndarray:
        """
        Encode all texts with the E5 'query: ' prefix.
        Returns L2-normalized float32 embeddings.
        """
        self.logger.info(f"Encoding {len(texts):,} texts (batch={self.cfg.encode_batch_size}) ...")
        t0 = time.perf_counter()

        # Prepend the required E5 prefix
        prefixed = [f"{self.cfg.query_prefix}{t}" for t in texts]

        # Encode with mixed precision; normalize for cosine/IP search
        self.embeddings = model.encode(
            prefixed,
            batch_size=self.cfg.encode_batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
            precision="float32",  # store as fp32 for FAISS; encoding uses fp16 internally
        )

        elapsed = time.perf_counter() - t0
        self.logger.info(
            f"Encoding done: shape={self.embeddings.shape}  "
            f"({elapsed:.1f}s, {len(texts)/elapsed:.0f} texts/s)"
        )
        return self.embeddings

    def build_index(self) -> faiss.Index:
        """Build a FAISS IndexFlatIP over L2-normalized embeddings (= cosine sim)."""
        assert self.embeddings is not None, "Must encode before building index"
        t0 = time.perf_counter()
        dim = self.embeddings.shape[1]

        self.logger.info(f"Building FAISS IndexFlatIP (dim={dim}) ...")
        cpu_index = faiss.IndexFlatIP(dim)

        # Optionally move to GPU for faster search
        if self.cfg.faiss_use_gpu and faiss.get_num_gpus() > 0:
            self.logger.info(f"  Moving index to GPU ({faiss.get_num_gpus()} GPU(s) available)")
            gpu_res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(gpu_res, 0, cpu_index)
        else:
            self.index = cpu_index

        self.index.add(self.embeddings)

        elapsed = time.perf_counter() - t0
        self.logger.info(
            f"FAISS index built: {self.index.ntotal:,} vectors ({elapsed:.1f}s)"
        )
        return self.index

    def search(
        self, query_embeddings: np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search the index. Returns (distances, indices) arrays."""
        assert self.index is not None, "Index not built"
        return self.index.search(query_embeddings, k)

    def cleanup(self) -> None:
        """Aggressively release all index and embedding memory."""
        self.logger.info("Cleaning up encoder/indexer memory ...")
        if self.index is not None:
            # Move GPU index back to CPU before deletion (avoids GPU mem leak)
            try:
                self.index.reset()
            except Exception:
                pass
            del self.index
            self.index = None

        if self.embeddings is not None:
            del self.embeddings
            self.embeddings = None

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        self.logger.info("  Memory cleanup complete.")


# ──────────────────────────────────────────────────────────────────────
# Hard-Negative Mining
# ──────────────────────────────────────────────────────────────────────

class HardNegativeMiner:
    """
    Given a FAISS index and ground truth, mine hard negatives:
      - Anchor = Source1 entity
      - Positive = a matched entity from GT
      - Hard Negative = top-K retrieved entity that is NOT in GT matches
    """

    def __init__(self, cfg: PipelineConfig, logger: logging.Logger):
        self.cfg = cfg
        self.logger = logger

    def mine(
        self,
        encoder_indexer: EncoderIndexer,
        corpus_loader: CorpusLoader,
        gt_subset: dict[str, set[str]],
    ) -> list[InputExample]:
        """
        Mine hard negatives for a subset of ground-truth anchors.

        Returns a list of InputExample(texts=[anchor, positive, hard_neg]).
        """
        t0 = time.perf_counter()

        # Collect anchor indices and their GT info
        anchor_ids = []
        anchor_idxs = []
        for aid in gt_subset:
            idx = corpus_loader.id_to_idx.get(aid)
            if idx is not None:
                anchor_ids.append(aid)
                anchor_idxs.append(idx)

        self.logger.info(f"Mining hard negatives for {len(anchor_ids):,} anchors ...")

        # Batch retrieve from FAISS
        query_embs = encoder_indexer.embeddings[anchor_idxs]
        distances, faiss_indices = encoder_indexer.search(query_embs, self.cfg.top_k + 1)

        # Build training examples
        examples = []
        stats = {
            "total_anchors": len(anchor_ids),
            "anchors_with_hn": 0,
            "total_triplets": 0,
            "total_hard_negatives_found": 0,
            "skipped_no_positive_text": 0,
            "skipped_no_hard_neg": 0,
        }

        rng = np.random.RandomState(self.cfg.seed)

        for i, anchor_id in enumerate(anchor_ids):
            matched_ids = gt_subset[anchor_id]
            anchor_text = corpus_loader.get_text(anchor_id)
            if anchor_text is None:
                continue

            # ── Collect hard negatives ────────────────────────────────
            hard_neg_texts = []
            for j in range(faiss_indices.shape[1]):
                cand_idx = int(faiss_indices[i, j])
                if cand_idx < 0:
                    continue  # FAISS padding
                cand_id = corpus_loader.idx_to_id.get(cand_idx)
                if cand_id is None:
                    continue
                if cand_id == anchor_id:
                    continue  # Skip self
                if cand_id in matched_ids:
                    continue  # This is a true positive, not a negative

                # This is a hard negative: retrieved but not a match
                cand_text = corpus_loader.get_text(cand_id)
                if cand_text:
                    hard_neg_texts.append(cand_text)

                if len(hard_neg_texts) >= self.cfg.max_hard_negatives_per_anchor:
                    break

            if not hard_neg_texts:
                stats["skipped_no_hard_neg"] += 1
                continue

            stats["total_hard_negatives_found"] += len(hard_neg_texts)
            stats["anchors_with_hn"] += 1

            # ── Pair each hard negative with a random positive ────────
            pos_ids = [pid for pid in matched_ids if pid in corpus_loader.id_to_idx]
            if not pos_ids:
                stats["skipped_no_positive_text"] += 1
                continue

            for hn_text in hard_neg_texts:
                # Randomly pick a positive for this triplet
                pos_id = pos_ids[rng.randint(len(pos_ids))]
                pos_text = corpus_loader.get_text(pos_id)
                if pos_text is None:
                    continue

                examples.append(
                    InputExample(texts=[anchor_text, pos_text, hn_text])
                )
                stats["total_triplets"] += 1

        elapsed = time.perf_counter() - t0
        self.logger.info(
            f"Mining complete in {elapsed:.1f}s:\n"
            f"  Anchors processed:        {stats['total_anchors']:,}\n"
            f"  Anchors with hard negs:    {stats['anchors_with_hn']:,}\n"
            f"  Total triplets generated:  {stats['total_triplets']:,}\n"
            f"  Total hard negatives:      {stats['total_hard_negatives_found']:,}\n"
            f"  Skipped (no positive text): {stats['skipped_no_positive_text']:,}\n"
            f"  Skipped (no hard neg):     {stats['skipped_no_hard_neg']:,}"
        )

        # Shuffle for training
        rng.shuffle(examples)
        return examples


# ──────────────────────────────────────────────────────────────────────
# Validation (Recall@K)
# ──────────────────────────────────────────────────────────────────────

class RecallValidator:
    """Compute Recall@K on the held-out validation ground truth."""

    def __init__(self, cfg: PipelineConfig, logger: logging.Logger):
        self.cfg = cfg
        self.logger = logger

    def evaluate(
        self,
        encoder_indexer: EncoderIndexer,
        corpus_loader: CorpusLoader,
    ) -> dict[int, float]:
        """
        For each validation anchor, check how many of its true matches
        appear in the top-K retrieved results.

        Returns {k: recall_at_k} for each k in cfg.recall_k_values.
        """
        t0 = time.perf_counter()
        val_gt = corpus_loader.val_gt
        max_k = max(self.cfg.recall_k_values)

        # Gather validation anchor indices
        anchor_ids = []
        anchor_idxs = []
        for aid in val_gt:
            idx = corpus_loader.id_to_idx.get(aid)
            if idx is not None:
                anchor_ids.append(aid)
                anchor_idxs.append(idx)

        if not anchor_ids:
            self.logger.warning("No validation anchors found!")
            return {k: 0.0 for k in self.cfg.recall_k_values}

        self.logger.info(f"Evaluating Recall@K on {len(anchor_ids):,} val anchors ...")

        query_embs = encoder_indexer.embeddings[anchor_idxs]
        _, faiss_indices = encoder_indexer.search(query_embs, max_k + 1)

        # Compute recall at each K
        recalls = {k: [] for k in self.cfg.recall_k_values}

        for i, anchor_id in enumerate(anchor_ids):
            true_matches = val_gt[anchor_id]
            if not true_matches:
                continue

            for k in self.cfg.recall_k_values:
                retrieved_ids = set()
                for j in range(min(k + 1, faiss_indices.shape[1])):
                    ridx = int(faiss_indices[i, j])
                    if ridx < 0:
                        continue
                    rid = corpus_loader.idx_to_id.get(ridx)
                    if rid is not None and rid != anchor_id:
                        retrieved_ids.add(rid)
                        if len(retrieved_ids) >= k:
                            break

                hits = len(true_matches & retrieved_ids)
                recall = hits / len(true_matches)
                recalls[k].append(recall)

        # Average across all validation anchors
        avg_recalls = {}
        for k in self.cfg.recall_k_values:
            avg_recalls[k] = float(np.mean(recalls[k])) if recalls[k] else 0.0

        elapsed = time.perf_counter() - t0

        recall_str = "  ".join(
            f"Recall@{k}: {avg_recalls[k]:.4f}" for k in self.cfg.recall_k_values
        )
        self.logger.info(f"Validation ({elapsed:.1f}s):  {recall_str}")

        return avg_recalls


# ──────────────────────────────────────────────────────────────────────
# Trainer
# ──────────────────────────────────────────────────────────────────────

class ContrastiveTrainer:
    """Fine-tune the bi-encoder with MultipleNegativesRankingLoss."""

    def __init__(self, cfg: PipelineConfig, logger: logging.Logger):
        self.cfg = cfg
        self.logger = logger

    def train(
        self,
        model: SentenceTransformer,
        examples: list[InputExample],
        round_num: int,
    ) -> str:
        """
        Train for 1 epoch using MNRL on triplets (anchor, pos, hard_neg).

        MNRL treats column 0 as anchor, column 1 as positive, and
        columns 2+ as explicit hard negatives. In-batch negatives from
        other rows in the same batch provide additional contrastive signal,
        making larger batch sizes more effective.

        Returns the path to the saved checkpoint.
        """
        t0 = time.perf_counter()
        self.logger.info(
            f"Round {round_num}: Training on {len(examples):,} triplets  "
            f"(batch={self.cfg.batch_size}, lr={self.cfg.learning_rate}, "
            f"warmup={self.cfg.warmup_ratio})"
        )

        # DataLoader
        train_dataloader = DataLoader(
            examples,
            shuffle=True,
            batch_size=self.cfg.batch_size,
            drop_last=False,
        )

        # Loss: MNRL with cosine similarity
        # The loss maximizes sim(anchor, positive) and minimizes
        # sim(anchor, hard_negative) + sim(anchor, in_batch_negatives)
        train_loss = losses.MultipleNegativesRankingLoss(model=model)

        # Total training steps for warmup calculation
        total_steps = len(train_dataloader) * self.cfg.epochs_per_round
        warmup_steps = int(total_steps * self.cfg.warmup_ratio)

        # Checkpoint path
        checkpoint_path = os.path.join(
            self.cfg.checkpoint_dir, f"bi_encoder_round_{round_num}"
        )

        # Train
        model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=self.cfg.epochs_per_round,
            warmup_steps=warmup_steps,
            optimizer_params={"lr": self.cfg.learning_rate},
            output_path=checkpoint_path,
            show_progress_bar=True,
            use_amp=(self.cfg.fp16 or self.cfg.bf16),
        )

        elapsed = time.perf_counter() - t0
        self.logger.info(
            f"Round {round_num}: Training complete in {elapsed:.1f}s  "
            f"→ saved to {checkpoint_path}"
        )

        return checkpoint_path


# ──────────────────────────────────────────────────────────────────────
# Pipeline Orchestrator
# ──────────────────────────────────────────────────────────────────────


# ──────────────────────────────────────────────────────────────────────
# Pipeline Orchestrator (corrected checkpoint/evaluation bookkeeping)
# ──────────────────────────────────────────────────────────────────────

class HardNegativeMiningPipeline:
    """
    Iterative loop using the user's original training approach:
      encode current model -> mine hard negatives -> validate current model
      -> stop if saturated -> otherwise train one round -> repeat.

    The key bookkeeping invariant is that validation metrics are attached to
    the model that actually produced the embeddings.  This avoids selecting
    checkpoint N using metrics measured on checkpoint N-1.
    """

    STATE_VERSION = 3

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.logger = setup_logging(cfg.log_file)
        self.corpus_loader = CorpusLoader(cfg, self.logger)
        self.miner = HardNegativeMiner(cfg, self.logger)
        self.validator = RecallValidator(cfg, self.logger)
        self.trainer = ContrastiveTrainer(cfg, self.logger)
        self.recall_history: list[dict[int, float]] = []
        self.evaluated_model_rounds: list[int] = []

    def _save_state(
        self,
        last_trained_round: int,
        current_model_path: str,
        best_recall: float,
        best_model_round: int,
        best_model_path: str,
        complete: bool = False,
    ) -> None:
        state = {
            "state_version": self.STATE_VERSION,
            "last_trained_round": last_trained_round,
            "current_model_path": current_model_path,
            "best_recall": best_recall,
            "best_model_round": best_model_round,
            "best_model_path": best_model_path,
            "complete": complete,
            "recall_history": [
                {str(k): v for k, v in rec.items()} for rec in self.recall_history
            ],
            "evaluated_model_rounds": self.evaluated_model_rounds,
        }
        state_path = self.cfg.state_file
        os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
        tmp_path = state_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp_path, state_path)

    def _load_state(self) -> Optional[dict]:
        path = self.cfg.state_file
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                state = json.load(f)
            if state.get("state_version") != self.STATE_VERSION:
                self.logger.warning(
                    "Ignoring an older/incompatible bi-encoder state file. "
                    "Move/delete it if you intended to resume that legacy run."
                )
                return None
            state["recall_history"] = [
                {int(k): v for k, v in rec.items()}
                for rec in state.get("recall_history", [])
            ]
            return state
        except Exception as exc:
            self.logger.warning(f"Could not load state {path}: {exc}; starting fresh.")
            return None

    def _evaluate_current(
        self,
        model: SentenceTransformer,
        all_texts: list[str],
        current_model_round: int,
        mine_examples: bool,
    ) -> tuple[dict[int, float], Optional[list[InputExample]]]:
        indexer = EncoderIndexer(self.cfg, self.logger)
        try:
            indexer.encode_corpus(model, all_texts)
            indexer.build_index()
            examples = None
            if mine_examples:
                examples = self.miner.mine(
                    indexer, self.corpus_loader, self.corpus_loader.train_gt
                )
            recalls = self.validator.evaluate(indexer, self.corpus_loader)
            self.logger.info(
                f"Evaluated model_round={current_model_round}: "
                + "  ".join(
                    f"R@{k}={v:.4f}" for k, v in sorted(recalls.items())
                )
            )
            return recalls, examples
        finally:
            indexer.cleanup()
            del indexer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def run(self) -> str:
        pipeline_t0 = time.perf_counter()
        self.logger.info("=" * 70)
        self.logger.info("HARD-NEGATIVE MINING PIPELINE — START")
        self.logger.info(f"Config: {self.cfg}")
        self.logger.info("=" * 70)

        self.corpus_loader.load()
        all_texts = self.corpus_loader.corpus_df["text_norm"].fillna("").astype(str).tolist()
        os.makedirs(self.cfg.checkpoint_dir, exist_ok=True)

        state = self._load_state()
        if state:
            last_trained_round = int(state["last_trained_round"])
            current_model_path = state["current_model_path"]
            best_recall = float(state["best_recall"])
            best_model_round = int(state["best_model_round"])
            best_model_path = state["best_model_path"]
            self.recall_history = state.get("recall_history", [])
            self.evaluated_model_rounds = state.get("evaluated_model_rounds", [])
            if state.get("complete"):
                self.logger.info(f"Bi-encoder already complete: {best_model_path}")
                return best_model_path
            self.logger.info(
                f"RESUMING after trained round {last_trained_round}; "
                f"current model={current_model_path}"
            )
        else:
            last_trained_round = 0
            current_model_path = self.cfg.base_model
            best_recall = -1.0
            best_model_round = -1
            best_model_path = self.cfg.base_model

        model = SentenceTransformer(current_model_path)
        model.max_seq_length = self.cfg.max_seq_length

        # A model trained in round r is evaluated immediately before round r+1.
        # Start by evaluating the current model, then train the next round if useful.
        while last_trained_round < self.cfg.max_rounds:
            next_train_round = last_trained_round + 1
            self.logger.info("")
            self.logger.info("─" * 70)
            self.logger.info(
                f"EVALUATE MODEL ROUND {last_trained_round} -> "
                f"TRAIN ROUND {next_train_round}/{self.cfg.max_rounds}"
            )
            self.logger.info("─" * 70)

            recalls, examples = self._evaluate_current(
                model=model,
                all_texts=all_texts,
                current_model_round=last_trained_round,
                mine_examples=True,
            )
            self.recall_history.append(recalls)
            self.evaluated_model_rounds.append(last_trained_round)
            current_recall = recalls[self.cfg.primary_recall_k]

            if current_recall > best_recall:
                best_recall = current_recall
                best_model_round = last_trained_round
                best_model_path = current_model_path
                self.logger.info(
                    f"New best evaluated model: round {best_model_round}, "
                    f"Recall@{self.cfg.primary_recall_k}={best_recall:.4f}"
                )

            # Stop BEFORE another expensive train round if the evaluated model
            # failed to improve enough over the previously evaluated model.
            if len(self.recall_history) >= 2:
                prev = self.recall_history[-2][self.cfg.primary_recall_k]
                delta = current_recall - prev
                self.logger.info(
                    f"Recall@{self.cfg.primary_recall_k} delta={delta:+.4f}; "
                    f"threshold={self.cfg.convergence_threshold:.4f}"
                )
                if delta < self.cfg.convergence_threshold:
                    self.logger.info("Convergence detected; not starting another train round.")
                    del examples
                    gc.collect()
                    break

            if not examples:
                self.logger.warning("No hard-negative examples mined; stopping.")
                break

            checkpoint_path = self.trainer.train(model, examples, next_train_round)
            del examples
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            last_trained_round = next_train_round
            current_model_path = checkpoint_path
            self._save_state(
                last_trained_round=last_trained_round,
                current_model_path=current_model_path,
                best_recall=best_recall,
                best_model_round=best_model_round,
                best_model_path=best_model_path,
                complete=False,
            )

            model = SentenceTransformer(current_model_path)
            model.max_seq_length = self.cfg.max_seq_length

        # If the last training round has not yet been evaluated, evaluate it once.
        if not self.evaluated_model_rounds or self.evaluated_model_rounds[-1] != last_trained_round:
            self.logger.info("Final validation of the last trained bi-encoder checkpoint ...")
            recalls, _ = self._evaluate_current(
                model=model,
                all_texts=all_texts,
                current_model_round=last_trained_round,
                mine_examples=False,
            )
            self.recall_history.append(recalls)
            self.evaluated_model_rounds.append(last_trained_round)
            current_recall = recalls[self.cfg.primary_recall_k]
            if current_recall > best_recall:
                best_recall = current_recall
                best_model_round = last_trained_round
                best_model_path = current_model_path

        manifest = {
            "best_model_path": best_model_path,
            "best_model_round": best_model_round,
            "best_recall_k": self.cfg.primary_recall_k,
            "best_recall": best_recall,
            "last_trained_round": last_trained_round,
            "train_anchor_count": len(self.corpus_loader.train_gt),
            "validation_anchor_count": len(self.corpus_loader.val_gt),
            "tuning_corpus_rows": len(self.corpus_loader.corpus_df),
            "train_anchor_ids_path": self.cfg.train_anchor_ids_path,
            "val_anchor_ids_path": self.cfg.val_anchor_ids_path,
            "subset_only_corpus": self.cfg.subset_only_corpus,
        }
        manifest_path = os.path.join(self.cfg.checkpoint_dir, "best_bi_encoder.json")
        with open(manifest_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        os.replace(manifest_path + ".tmp", manifest_path)

        self._save_state(
            last_trained_round=last_trained_round,
            current_model_path=current_model_path,
            best_recall=best_recall,
            best_model_round=best_model_round,
            best_model_path=best_model_path,
            complete=True,
        )

        elapsed = time.perf_counter() - pipeline_t0
        self.logger.info("=" * 70)
        self.logger.info("BI-ENCODER PIPELINE COMPLETE")
        self.logger.info(f"Total time: {elapsed/3600:.2f}h")
        self.logger.info(
            f"Best evaluated model: round={best_model_round}, "
            f"Recall@{self.cfg.primary_recall_k}={best_recall:.4f}"
        )
        self.logger.info(f"Best model path: {best_model_path}")
        self.logger.info(f"Manifest: {manifest_path}")
        self.logger.info("=" * 70)
        return best_model_path


# ──────────────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────────────

def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--checkpoint-dir", default="./checkpoints")
    p.add_argument("--base-model", default="intfloat/multilingual-e5-large")
    p.add_argument("--max-rounds", type=int, default=5)
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--hard-negatives", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--encode-batch-size", type=int, default=512)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--train-ids", default=None)
    p.add_argument("--val-ids", default=None)
    p.add_argument("--subset-only-corpus", action="store_true")
    p.add_argument("--convergence-threshold", type=float, default=0.005)
    p.add_argument("--log-file", default="logs/bi_encoder.log")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.log_file) or ".", exist_ok=True)
    cfg = PipelineConfig(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        state_file=os.path.join(args.checkpoint_dir, "bi_pipeline_state.json"),
        log_file=args.log_file,
        base_model=args.base_model,
        max_seq_length=128,
        max_rounds=args.max_rounds,
        top_k=args.top_k,
        max_hard_negatives_per_anchor=args.hard_negatives,
        batch_size=args.batch_size,
        encode_batch_size=args.encode_batch_size,
        learning_rate=args.learning_rate,
        warmup_ratio=0.1,
        fp16=True,
        bf16=False,
        val_fraction=args.val_fraction,
        primary_recall_k=10,
        convergence_threshold=args.convergence_threshold,
        train_anchor_ids_path=args.train_ids,
        val_anchor_ids_path=args.val_ids,
        subset_only_corpus=args.subset_only_corpus,
    )
    HardNegativeMiningPipeline(cfg).run()


if __name__ == "__main__":
    main()
