#!/usr/bin/env python3
"""
Corrected Cross-Encoder Fine-Tuning Pipeline (Qwen3-Reranker-4B)
================================================================
Preserves the user's intended architecture:
  final bi-encoder -> top-K hard candidates -> Qwen3-Reranker-4B QLoRA
  -> pointwise binary relevance training -> best adapter by validation F0.5.

Implementation corrections:
  * Uses Qwen3-Reranker's official prefix/body/suffix input format.
  * Scores yes/no from logits[:, -1, :] with left padding, as the model card does.
  * Uses an equivalent, numerically stable BCEWithLogits objective on
    (yes_logit - no_logit), rather than BCE on an already-softmaxed probability.
  * Correct scheduler/update counts for remainder gradient-accumulation batches.
  * Dynamic left-padding instead of padding every sample to max_seq_length.
  * Robust epoch resume and best-checkpoint manifest.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from split_utils import load_id_list, subset_gt

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training


@dataclass
class CrossEncoderConfig:
    data_dir: str = "data/processed"
    bi_encoder_checkpoint: str = "./checkpoints/bi_encoder_round_1"
    output_dir: str = "./checkpoints/cross_encoder"
    log_file: str = "logs/cross_encoder.log"
    state_file: str = "./checkpoints/cross_encoder/pipeline_state.json"

    source_files: list[str] = field(default_factory=lambda: [
        "train_source1.parquet", "train_source2.parquet", "train_source3.parquet"
    ])
    ground_truth_file: str = "train_ground_truth.tsv"

    reranker_model: str = "Qwen/Qwen3-Reranker-4B"
    max_seq_length: int = 512
    reranker_instruction: str = (
        "Given a business entity query, determine if the candidate document "
        "refers to the same real-world business."
    )

    retrieval_top_k: int = 30
    bi_encoder_max_seq_length: int = 128
    bi_encoder_query_prefix: str = "query: "
    bi_encoder_encode_batch_size: int = 512
    precomputed_candidates_path: Optional[str] = None
    # Explicit disjoint GT subsets supplied by the top-level orchestrator.
    train_anchor_ids_path: Optional[str] = None
    val_anchor_ids_path: Optional[str] = None
    # Extra anchors are retrieved together with train/val so threshold tuning can
    # reuse the same full-corpus embedding/index pass without another GPU encode.
    extra_candidate_anchor_ids_path: Optional[str] = None

    epochs: int = 3
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    eval_batch_size: int = 16
    num_workers: int = 4

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    use_double_quant: bool = True
    attention_implementation: str = "flash_attention_2"

    neg_pos_ratio: int = 3
    max_train_anchors: Optional[int] = None
    max_val_anchors: Optional[int] = None

    val_fraction: float = 0.05
    classification_threshold: float = 0.5
    primary_metric: str = "f0.5"
    seed: int = 42


def setup_logging(log_file: str) -> logging.Logger:
    os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
    logger = logging.getLogger("ce_pipeline")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)-8s %(message)s", "%Y-%m-%d %H:%M:%S")
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


class CorpusLoader:
    def __init__(self, cfg: CrossEncoderConfig, logger: logging.Logger):
        self.cfg, self.logger = cfg, logger
        self.corpus_df = pd.DataFrame()
        self.id_to_idx: dict[str, int] = {}
        self.idx_to_id: dict[int, str] = {}
        self.gt_map: dict[str, set[str]] = {}
        self.train_gt: dict[str, set[str]] = {}
        self.val_gt: dict[str, set[str]] = {}
        self.extra_candidate_ids: list[str] = []

    def load(self) -> None:
        t0 = time.perf_counter()
        frames = []
        for i, fname in enumerate(self.cfg.source_files, 1):
            path = Path(self.cfg.data_dir) / fname
            self.logger.info(f"Loading {path} ...")
            df = pd.read_parquet(path, columns=["entity_id", "text_norm"])
            df["entity_id"] = df["entity_id"].astype(str)
            df["text_norm"] = df["text_norm"].fillna("").astype(str)
            df["source_tag"] = f"source{i}"
            frames.append(df)
            self.logger.info(f"  -> {len(df):,} rows")
        self.corpus_df = pd.concat(frames, ignore_index=True)

        dups = self.corpus_df["entity_id"].duplicated(keep=False)
        if bool(dups.any()):
            sample = self.corpus_df.loc[dups, "entity_id"].head(10).tolist()
            raise ValueError(
                "entity_id must be unique across the concatenated corpus; "
                f"sample duplicates: {sample}"
            )

        self.id_to_idx = {eid: i for i, eid in enumerate(self.corpus_df["entity_id"].tolist())}
        self.idx_to_id = {i: eid for eid, i in self.id_to_idx.items()}

        gt_path = Path(self.cfg.data_dir) / self.cfg.ground_truth_file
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
        self._split_ground_truth()
        self.logger.info(
            f"Corpus={len(self.corpus_df):,}; GT anchors={len(self.gt_map):,}; "
            f"train={len(self.train_gt):,}; val={len(self.val_gt):,}; "
            f"load={time.perf_counter()-t0:.1f}s"
        )

    def _split_ground_truth(self) -> None:
        if self.cfg.train_anchor_ids_path:
            train_ids = load_id_list(self.cfg.train_anchor_ids_path)
            val_ids = load_id_list(self.cfg.val_anchor_ids_path)
            if not val_ids:
                raise ValueError("--train-ids requires a non-empty --val-ids file")
            if set(train_ids) & set(val_ids):
                raise ValueError("Cross-encoder train and validation anchor files overlap")
            self.train_gt = subset_gt(self.gt_map, train_ids)
            self.val_gt = subset_gt(self.gt_map, val_ids)
            self.extra_candidate_ids = load_id_list(self.cfg.extra_candidate_anchor_ids_path)
            train_set, val_set, extra_set = set(self.train_gt), set(self.val_gt), set(self.extra_candidate_ids)
            if train_set & val_set or train_set & extra_set or val_set & extra_set:
                raise ValueError("Cross-encoder train/validation/extra candidate anchor sets must be disjoint")
            self.logger.info(
                f"Explicit GT subsets -> train={len(self.train_gt):,}, val={len(self.val_gt):,}, "
                f"extra candidates={len(self.extra_candidate_ids):,}"
            )
            return

        rng = np.random.RandomState(self.cfg.seed)
        ids = sorted(self.gt_map)
        rng.shuffle(ids)
        n_val = max(1, int(len(ids) * self.cfg.val_fraction))
        self.val_gt = {x: self.gt_map[x] for x in ids[:n_val]}
        self.train_gt = {x: self.gt_map[x] for x in ids[n_val:]}
        self.extra_candidate_ids = load_id_list(self.cfg.extra_candidate_anchor_ids_path)

    def get_text(self, entity_id: str) -> Optional[str]:
        idx = self.id_to_idx.get(entity_id)
        return None if idx is None else self.corpus_df.at[idx, "text_norm"]


class CandidateRetriever:
    def __init__(self, cfg: CrossEncoderConfig, logger: logging.Logger):
        self.cfg, self.logger = cfg, logger

    def retrieve(self, corpus: CorpusLoader) -> dict[str, list[str]]:
        if self.cfg.precomputed_candidates_path:
            with open(self.cfg.precomputed_candidates_path, "r", encoding="utf-8") as f:
                out = json.load(f)
            self.logger.info(f"Loaded precomputed candidates for {len(out):,} anchors")
            return out
        return self._retrieve_with_faiss(corpus)

    def _retrieve_with_faiss(self, corpus: CorpusLoader) -> dict[str, list[str]]:
        """Retrieve exactly like deployment: Source1 anchors -> Source2+Source3 pool."""
        import faiss
        from sentence_transformers import SentenceTransformer

        self.logger.info(f"Loading final bi-encoder: {self.cfg.bi_encoder_checkpoint}")
        model = SentenceTransformer(self.cfg.bi_encoder_checkpoint)
        model.max_seq_length = self.cfg.bi_encoder_max_seq_length

        target_df = corpus.corpus_df[corpus.corpus_df["source_tag"].isin(["source2", "source3"])].reset_index(drop=True)
        anchor_ids = sorted(set(corpus.train_gt) | set(corpus.val_gt) | set(corpus.extra_candidate_ids))
        valid = [a for a in anchor_ids if a in corpus.id_to_idx]
        if not valid:
            raise RuntimeError("No candidate-retrieval anchors are present in the corpus")

        target_texts = target_df["text_norm"].tolist()
        query_texts = [corpus.get_text(a) or "" for a in valid]
        prefix = self.cfg.bi_encoder_query_prefix

        self.logger.info(
            f"Encoding CE retrieval pool: targets={len(target_texts):,} (source2+source3), "
            f"anchors={len(query_texts):,}"
        )
        target_emb = model.encode(
            [prefix + t for t in target_texts],
            batch_size=self.cfg.bi_encoder_encode_batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
            precision="float32",
        )
        query_emb = model.encode(
            [prefix + t for t in query_texts],
            batch_size=self.cfg.bi_encoder_encode_batch_size,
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
        _, nn = index.search(query_emb, self.cfg.retrieval_top_k)

        target_ids = target_df["entity_id"].tolist()
        candidates: dict[str, list[str]] = {}
        for i, aid in enumerate(valid):
            vals, seen = [], set()
            for j in nn[i]:
                jj = int(j)
                if jj < 0:
                    continue
                cid = target_ids[jj]
                if cid in seen:
                    continue
                seen.add(cid)
                vals.append(cid)
            candidates[aid] = vals

        os.makedirs(self.cfg.output_dir, exist_ok=True)
        out_path = os.path.join(self.cfg.output_dir, "candidates.json")
        with open(out_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(candidates, f)
        os.replace(out_path + ".tmp", out_path)
        self.logger.info(
            f"Saved top-{self.cfg.retrieval_top_k} source2/source3 candidates for "
            f"{len(candidates):,} anchors -> {out_path}"
        )

        del model, target_emb, query_emb, index, cpu_index
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return candidates


@dataclass
class PairExample:
    query_text: str
    doc_text: str
    label: float


def build_examples(
    gt_subset: dict[str, set[str]],
    candidates: dict[str, list[str]],
    corpus: CorpusLoader,
    neg_pos_ratio: int,
    max_anchors: Optional[int],
    rng: np.random.RandomState,
    logger: logging.Logger,
) -> list[PairExample]:
    ids = sorted(gt_subset)
    if max_anchors is not None:
        rng.shuffle(ids)
        ids = ids[:max_anchors]
    out: list[PairExample] = []
    npos = nneg = 0
    for aid in ids:
        q = corpus.get_text(aid)
        if q is None:
            continue
        pos_ids = [p for p in gt_subset[aid] if corpus.get_text(p) is not None]
        if not pos_ids:
            continue
        for pid in pos_ids:
            out.append(PairExample(q, corpus.get_text(pid) or "", 1.0))
            npos += 1
        neg_ids = [c for c in candidates.get(aid, []) if c not in gt_subset[aid] and corpus.get_text(c) is not None]
        max_neg = neg_pos_ratio * len(pos_ids)
        if len(neg_ids) > max_neg:
            neg_ids = list(rng.choice(neg_ids, size=max_neg, replace=False))
        for nid in neg_ids:
            out.append(PairExample(q, corpus.get_text(nid) or "", 0.0))
            nneg += 1
    rng.shuffle(out)
    logger.info(f"Built {len(out):,} examples: pos={npos:,}, neg={nneg:,}")
    return out


def build_full_retrieval_validation(
    gt_subset: dict[str, set[str]],
    candidates: dict[str, list[str]],
    corpus: CorpusLoader,
    logger: logging.Logger,
) -> tuple[list[PairExample], int]:
    """Build validation exactly as the deployed reranker sees it.

    We score every retrieved candidate and DO NOT inject GT positives that the
    bi-encoder missed. Missing positives remain false negatives in F0.5.
    """
    out: list[PairExample] = []
    total_gt_positives = 0
    for aid in sorted(gt_subset):
        q = corpus.get_text(aid)
        if q is None:
            continue
        valid_gt = {pid for pid in gt_subset[aid] if corpus.get_text(pid) is not None}
        total_gt_positives += len(valid_gt)
        seen = set()
        for cid in candidates.get(aid, []):
            if cid in seen:
                continue
            seen.add(cid)
            d = corpus.get_text(cid)
            if d is None:
                continue
            out.append(PairExample(q, d, float(cid in valid_gt)))
    logger.info(
        f"Built complete retrieval validation: pairs={len(out):,}, "
        f"GT positive links={total_gt_positives:,}"
    )
    return out, total_gt_positives


class QwenRerankerFormatter:
    """Matches the official Qwen3-Reranker Transformers prompt layout."""
    PREFIX = (
        '<|im_start|>system\nJudge whether the Document meets the requirements '
        'based on the Query and the Instruct provided. Note that the answer can '
        'only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    )
    SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'

    def __init__(self, tokenizer, instruction: str, max_length: int):
        self.tokenizer = tokenizer
        self.instruction = instruction
        self.max_length = max_length
        self.prefix_ids = tokenizer.encode(self.PREFIX, add_special_tokens=False)
        self.suffix_ids = tokenizer.encode(self.SUFFIX, add_special_tokens=False)
        self.max_body_length = max_length - len(self.prefix_ids) - len(self.suffix_ids)
        if self.max_body_length <= 16:
            raise ValueError("max_seq_length is too small for the Qwen reranker prompt wrapper")

    def encode_pair(self, query: str, doc: str) -> dict[str, list[int]]:
        body = f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {doc}"
        body_ids = self.tokenizer.encode(
            body,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_body_length,
        )
        ids = self.prefix_ids + body_ids + self.suffix_ids
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class RerankerDataset(Dataset):
    def __init__(self, examples: list[PairExample], formatter: QwenRerankerFormatter):
        self.examples, self.formatter = examples, formatter
    def __len__(self):
        return len(self.examples)
    def __getitem__(self, idx):
        ex = self.examples[idx]
        item = self.formatter.encode_pair(ex.query_text, ex.doc_text)
        item["labels"] = float(ex.label)
        return item


class RerankerCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        labels = torch.tensor([x["labels"] for x in batch], dtype=torch.float32)
        encoded = self.tokenizer.pad(
            {
                "input_ids": [x["input_ids"] for x in batch],
                "attention_mask": [x["attention_mask"] for x in batch],
            },
            padding=True,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        encoded["labels"] = labels
        return encoded


def get_yes_no_token_ids(tokenizer) -> tuple[int, int]:
    yes_id = tokenizer.convert_tokens_to_ids("yes")
    no_id = tokenizer.convert_tokens_to_ids("no")
    if yes_id is None or no_id is None or yes_id == tokenizer.unk_token_id or no_id == tokenizer.unk_token_id:
        raise ValueError("Tokenizer does not expose expected single tokens 'yes' and 'no'.")
    return int(yes_id), int(no_id)


def get_yes_no_margin(logits: torch.Tensor, yes_id: int, no_id: int) -> torch.Tensor:
    # Left-padded batches end with a real suffix token for every row; the official
    # Qwen3-Reranker implementation reads logits at the final sequence position.
    last = logits[:, -1, :]
    return last[:, yes_id] - last[:, no_id]


def margin_to_score(margin: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(margin)


def _attention_impl(requested: str, logger: logging.Logger) -> str:
    if requested != "flash_attention_2":
        return requested
    try:
        import flash_attn  # noqa: F401
        return requested
    except Exception:
        logger.warning("flash-attn is unavailable; falling back to PyTorch SDPA.")
        return "sdpa"


def load_reranker_model(
    cfg: CrossEncoderConfig,
    logger: logging.Logger,
    resume_adapter_path: Optional[str] = None,
):
    tokenizer = AutoTokenizer.from_pretrained(cfg.reranker_model, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dtype = getattr(torch, cfg.bnb_4bit_compute_dtype)
    bnb = None
    if cfg.use_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=cfg.use_double_quant,
        )
    attn_impl = _attention_impl(cfg.attention_implementation, logger)
    logger.info(f"Loading {cfg.reranker_model} (4bit={cfg.use_4bit}, attn={attn_impl})")
    model = AutoModelForCausalLM.from_pretrained(
        cfg.reranker_model,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
    )
    model.config.use_cache = False
    if cfg.use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    if resume_adapter_path:
        model = PeftModel.from_pretrained(model, resume_adapter_path, is_trainable=True)
    else:
        lora = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model, tokenizer


def _torch_load_compat(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


class CrossEncoderTrainer:
    def __init__(self, cfg, model, tokenizer, logger):
        self.cfg, self.model, self.tokenizer, self.logger = cfg, model, tokenizer, logger
        self.yes_id, self.no_id = get_yes_no_token_ids(tokenizer)
        self.formatter = QwenRerankerFormatter(tokenizer, cfg.reranker_instruction, cfg.max_seq_length)

    def _save_epoch(self, epoch, global_step, best_metric, best_epoch, best_path, optimizer, scheduler, hist):
        path = os.path.join(self.cfg.output_dir, f"epoch_{epoch}")
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        torch.save(optimizer.state_dict(), os.path.join(path, "optimizer.pt"))
        torch.save(scheduler.state_dict(), os.path.join(path, "scheduler.pt"))
        meta = {
            "epoch": epoch, "global_step": global_step, "best_metric": best_metric,
            "best_epoch": best_epoch, "best_checkpoint_path": best_path,
            "metrics_history": hist,
        }
        with open(os.path.join(path, "training_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return path

    def _load_epoch(self, path, optimizer, scheduler):
        op = os.path.join(path, "optimizer.pt")
        sc = os.path.join(path, "scheduler.pt")
        if os.path.exists(op): optimizer.load_state_dict(_torch_load_compat(op))
        if os.path.exists(sc): scheduler.load_state_dict(_torch_load_compat(sc))
        with open(os.path.join(path, "training_meta.json"), "r", encoding="utf-8") as f:
            return json.load(f)

    def train(self, train_examples, val_examples, val_total_gt_positives: int, resume_epoch_dir=None) -> str:
        if not train_examples or not val_examples:
            raise ValueError("Cross-encoder train/validation examples must both be non-empty.")
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        collate = RerankerCollator(self.tokenizer)
        train_loader = DataLoader(
            RerankerDataset(train_examples, self.formatter),
            sampler=RandomSampler(train_examples),
            batch_size=self.cfg.batch_size,
            drop_last=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            collate_fn=collate,
        )
        val_loader = DataLoader(
            RerankerDataset(val_examples, self.formatter),
            sampler=SequentialSampler(val_examples),
            batch_size=self.cfg.eval_batch_size,
            drop_last=False,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            collate_fn=collate,
        )

        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.cfg.learning_rate, weight_decay=self.cfg.weight_decay)
        updates_per_epoch = math.ceil(len(train_loader) / self.cfg.gradient_accumulation_steps)
        total_steps = updates_per_epoch * self.cfg.epochs
        warmup_steps = int(total_steps * self.cfg.warmup_ratio)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        start_epoch, global_step = 1, 0
        best_metric, best_epoch, best_path = -1.0, 0, ""
        hist = []
        if resume_epoch_dir:
            meta = self._load_epoch(resume_epoch_dir, optimizer, scheduler)
            start_epoch = int(meta["epoch"]) + 1
            global_step = int(meta["global_step"])
            best_metric = float(meta["best_metric"])
            best_epoch = int(meta["best_epoch"])
            best_path = meta["best_checkpoint_path"]
            hist = meta.get("metrics_history", [])
            if start_epoch > self.cfg.epochs:
                return best_path

        self.logger.info(
            f"CE train={len(train_examples):,} val={len(val_examples):,} epochs={self.cfg.epochs} "
            f"batch={self.cfg.batch_size} accum={self.cfg.gradient_accumulation_steps} "
            f"updates/epoch={updates_per_epoch} total_updates={total_steps}"
        )
        optimizer.zero_grad(set_to_none=True)

        for epoch in range(start_epoch, self.cfg.epochs + 1):
            self.model.train()
            t0, loss_sum, batches = time.perf_counter(), 0.0, 0
            for step, batch in enumerate(train_loader, 1):
                ids = batch["input_ids"].to(self.model.device, non_blocking=True)
                mask = batch["attention_mask"].to(self.model.device, non_blocking=True)
                labels = batch["labels"].to(self.model.device, non_blocking=True)
                out = self.model(input_ids=ids, attention_mask=mask)
                margin = get_yes_no_margin(out.logits, self.yes_id, self.no_id)
                raw_loss = F.binary_cross_entropy_with_logits(margin.float(), labels.float())
                (raw_loss / self.cfg.gradient_accumulation_steps).backward()
                loss_sum += float(raw_loss.detach().cpu())
                batches += 1

                should_step = (
                    step % self.cfg.gradient_accumulation_steps == 0
                    or step == len(train_loader)
                )
                if should_step:
                    torch.nn.utils.clip_grad_norm_(params, self.cfg.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    if global_step % 100 == 0:
                        elapsed = time.perf_counter() - t0
                        eta = elapsed / step * max(len(train_loader) - step, 0)
                        self.logger.info(
                            f"Epoch {epoch} | opt_step {global_step:,} | batch {step:,}/{len(train_loader):,} | "
                            f"loss {loss_sum/max(batches,1):.4f} | lr {scheduler.get_last_lr()[0]:.2e} | "
                            f"ETA {eta/60:.1f} min"
                        )

            self.logger.info(
                f"Epoch {epoch}/{self.cfg.epochs}: loss={loss_sum/max(batches,1):.4f}, "
                f"time={time.perf_counter()-t0:.1f}s"
            )
            metrics = self.evaluate(val_loader, val_total_gt_positives)
            hist.append(metrics)
            current = metrics[self.cfg.primary_metric]
            if current > best_metric:
                best_metric, best_epoch = current, epoch
                best_path = os.path.join(self.cfg.output_dir, f"best_epoch_{epoch}")
                self.model.save_pretrained(best_path)
                self.tokenizer.save_pretrained(best_path)
                self.logger.info(f"New best {self.cfg.primary_metric}={current:.4f} -> {best_path}")
            epoch_dir = self._save_epoch(
                epoch, global_step, best_metric, best_epoch, best_path, optimizer, scheduler, hist
            )
            # Keep a tiny pointer that the outer pipeline can use after a hard crash.
            with open(os.path.join(self.cfg.output_dir, "latest_epoch.txt"), "w", encoding="utf-8") as f:
                f.write(epoch_dir)

        manifest = {
            "best_checkpoint_path": best_path,
            "best_epoch": best_epoch,
            "best_metric": best_metric,
            "primary_metric": self.cfg.primary_metric,
        }
        with open(os.path.join(self.cfg.output_dir, "best_cross_encoder.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return best_path

    @torch.no_grad()
    def evaluate(self, loader, total_gt_positives: int) -> dict[str, float]:
        self.model.eval()
        scores, labels = [], []
        t0 = time.perf_counter()
        for batch_idx, batch in enumerate(loader, 1):
            ids = batch["input_ids"].to(self.model.device, non_blocking=True)
            mask = batch["attention_mask"].to(self.model.device, non_blocking=True)
            out = self.model(input_ids=ids, attention_mask=mask)
            margin = get_yes_no_margin(out.logits, self.yes_id, self.no_id)
            scores.extend(margin_to_score(margin).float().cpu().tolist())
            labels.extend(batch["labels"].tolist())
            if batch_idx % 200 == 0:
                elapsed = time.perf_counter() - t0
                eta = elapsed / batch_idx * max(len(loader) - batch_idx, 0)
                self.logger.info(
                    f"Validation batch {batch_idx:,}/{len(loader):,} | ETA {eta/60:.1f} min"
                )
        y = np.asarray(labels, dtype=np.int64)
        s = np.asarray(scores, dtype=np.float64)
        pred = (s >= self.cfg.classification_threshold).astype(np.int64)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = max(int(total_gt_positives) - tp, 0)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        beta2 = 0.25
        f05 = (1 + beta2) * precision * recall / (beta2 * precision + recall) if (beta2 * precision + recall) else 0.0
        ap = average_precision_score(y, s) if len(np.unique(y)) > 1 else 0.0
        eps = 1e-7
        val_loss = float(-(y*np.log(np.clip(s, eps, 1-eps)) + (1-y)*np.log(np.clip(1-s, eps, 1-eps))).mean()) if len(y) else 0.0
        m = {
            "precision": float(precision), "recall": float(recall), "f1": float(f1),
            "f0.5": float(f05), "retrieved_ap": float(ap), "val_loss": val_loss,
            "tp": tp, "fp": fp, "fn": fn, "total_gt_positives": int(total_gt_positives),
        }
        self.logger.info(
            "End-to-end validation: " + "  ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()
            )
        )
        return m


class CrossEncoderInference:
    def __init__(self, base_model: str, adapter_path: str, instruction: str, max_seq_length: int = 512, use_4bit: bool = True):
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        dtype = torch.bfloat16
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
        ) if use_4bit else None
        kwargs = dict(
            quantization_config=bnb, device_map="auto", trust_remote_code=True,
            torch_dtype=dtype,
        )
        try:
            import flash_attn  # noqa: F401
            kwargs["attn_implementation"] = "flash_attention_2"
        except Exception:
            kwargs["attn_implementation"] = "sdpa"
        base = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
        self.model = PeftModel.from_pretrained(base, adapter_path)
        self.model.eval()
        self.formatter = QwenRerankerFormatter(self.tokenizer, instruction, max_seq_length)
        self.yes_id, self.no_id = get_yes_no_token_ids(self.tokenizer)

    @torch.no_grad()
    def score_pairs(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> list[float]:
        all_scores: list[float] = []
        collator = RerankerCollator(self.tokenizer)
        for i in range(0, len(pairs), batch_size):
            raw = []
            for q, d in pairs[i:i+batch_size]:
                x = self.formatter.encode_pair(q, d)
                x["labels"] = 0.0
                raw.append(x)
            batch = collator(raw)
            ids = batch["input_ids"].to(self.model.device)
            mask = batch["attention_mask"].to(self.model.device)
            logits = self.model(input_ids=ids, attention_mask=mask).logits
            margin = get_yes_no_margin(logits, self.yes_id, self.no_id)
            all_scores.extend(margin_to_score(margin).float().cpu().tolist())
        return all_scores


class CrossEncoderPipeline:
    def __init__(self, cfg: CrossEncoderConfig):
        self.cfg = cfg
        self.logger = setup_logging(cfg.log_file)

    def _find_latest_epoch(self) -> Optional[str]:
        if not os.path.isdir(self.cfg.output_dir):
            return None
        vals = []
        for name in os.listdir(self.cfg.output_dir):
            if name.startswith("epoch_"):
                try:
                    n = int(name.split("_")[1])
                except Exception:
                    continue
                path = os.path.join(self.cfg.output_dir, name)
                if os.path.exists(os.path.join(path, "training_meta.json")):
                    vals.append((n, path))
        return max(vals)[1] if vals else None

    def run(self) -> str:
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        state_path = self.cfg.state_file
        if os.path.exists(state_path):
            try:
                with open(state_path, "r", encoding="utf-8") as f:
                    st = json.load(f)
                if st.get("stage") == "training_complete" and os.path.isdir(st.get("best_checkpoint_path", "")):
                    self.logger.info(f"Cross-encoder already complete: {st['best_checkpoint_path']}")
                    return st["best_checkpoint_path"]
            except Exception:
                pass

        corpus = CorpusLoader(self.cfg, self.logger)
        corpus.load()
        candidates_path = os.path.join(self.cfg.output_dir, "candidates.json")
        if self.cfg.precomputed_candidates_path is None and os.path.exists(candidates_path):
            self.cfg.precomputed_candidates_path = candidates_path
        candidates = CandidateRetriever(self.cfg, self.logger).retrieve(corpus)
        rng = np.random.RandomState(self.cfg.seed)
        train = build_examples(corpus.train_gt, candidates, corpus, self.cfg.neg_pos_ratio, self.cfg.max_train_anchors, rng, self.logger)
        val, val_total_gt_positives = build_full_retrieval_validation(
            corpus.val_gt, candidates, corpus, self.logger
        )
        del candidates
        gc.collect()

        resume_epoch = self._find_latest_epoch()
        resume_adapter = resume_epoch if resume_epoch else None
        model, tok = load_reranker_model(self.cfg, self.logger, resume_adapter)
        with open(state_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"stage": "training_in_progress", "last_epoch_dir": resume_epoch or ""}, f, indent=2)
        os.replace(state_path + ".tmp", state_path)

        best = CrossEncoderTrainer(self.cfg, model, tok, self.logger).train(train, val, val_total_gt_positives, resume_epoch)
        with open(state_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"stage": "training_complete", "best_checkpoint_path": best}, f, indent=2)
        os.replace(state_path + ".tmp", state_path)
        self.logger.info(f"CROSS-ENCODER PIPELINE COMPLETE -> {best}")
        return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--bi-checkpoint", required=True)
    p.add_argument("--output-dir", default="checkpoints/cross_encoder")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--retrieval-top-k", type=int, default=30)
    p.add_argument("--encode-batch-size", type=int, default=512)
    p.add_argument("--max-seq-length", type=int, default=512)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--train-ids", default=None)
    p.add_argument("--val-ids", default=None)
    p.add_argument("--extra-candidate-ids", default=None)
    p.add_argument("--neg-pos-ratio", type=int, default=3)
    p.add_argument("--log-file", default="logs/cross_encoder.log")
    args = p.parse_args()
    cfg = CrossEncoderConfig(
        data_dir=args.data_dir,
        bi_encoder_checkpoint=args.bi_checkpoint,
        output_dir=args.output_dir,
        state_file=os.path.join(args.output_dir, "pipeline_state.json"),
        log_file=args.log_file,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        eval_batch_size=args.eval_batch_size,
        retrieval_top_k=args.retrieval_top_k,
        bi_encoder_encode_batch_size=args.encode_batch_size,
        max_seq_length=args.max_seq_length,
        learning_rate=args.learning_rate,
        val_fraction=args.val_fraction,
        neg_pos_ratio=args.neg_pos_ratio,
        train_anchor_ids_path=args.train_ids,
        val_anchor_ids_path=args.val_ids,
        extra_candidate_anchor_ids_path=args.extra_candidate_ids,
    )
    CrossEncoderPipeline(cfg).run()


if __name__ == "__main__":
    main()
