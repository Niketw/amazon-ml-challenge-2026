# Amazon ML Challenge — Disjoint 50k / 50k GPU Pipeline

This version implements the revised training methodology:

1. Deterministically sample **50,000 GT anchors for the bi-encoder**.
2. Sample a **different, non-overlapping 50,000 GT anchors for the cross-encoder**.
3. Keep separate held-out anchors for model selection and threshold calibration.
4. Fine-tune the bi-encoder only on its small selected universe, rather than re-encoding the entire training corpus every hard-negative round.
5. After the bi-encoder is tuned, make one realistic Source1 -> Source2/Source3 retrieval pass for the cross-encoder training/validation/calibration anchors.
6. Fine-tune Qwen3-Reranker-4B with QLoRA on the cross-encoder 50k subset.
7. Tune the final threshold by end-to-end F0.5 on the independent calibration anchors.
8. If test parquet files are present, run final inference in the same invocation.

## Default disjoint split

- `bi_train`: 50,000 GT anchor rows
- `ce_train`: 50,000 different GT anchor rows
- `validation`: 5,000 anchors, excluded from both training sets
- `calibration`: 5,000 anchors, excluded from training and validation

The split is deterministic (`seed=42`) and written to `checkpoints/50k_run/subsets/`.
The pipeline refuses to create overlapping sets.

## One command

From this directory:

```bash
python run_full_pipeline.py
```

Expected training data:

```text
data/processed/
├── train_source1.parquet
├── train_source2.parquet
├── train_source3.parquet
└── train_ground_truth.tsv
```

If the three `test_source*.parquet` files are also present, the same command continues to final `output.csv` generation.

## What each program does

- `prepare_training_subsets.py`: creates the mutually-disjoint 50k bi, 50k CE, validation, and calibration anchor lists.
- `bi_encoder_finetuning.py`: iterative multilingual-E5 hard-negative/MNRL tuning. With the orchestrator it only encodes the bi subset anchors, validation anchors, and their GT positives during tuning.
- `cross_encoder_finetuning.py`: runs Source1 -> Source2/Source3 retrieval with the final bi-encoder, builds CE training examples from the different 50k subset, and QLoRA-tunes Qwen3-Reranker-4B. Validation uses the complete retrieved candidate set; missed GT positives remain false negatives.
- `threshold_tuning.py`: scores the independent calibration subset and selects the exact threshold maximizing end-to-end F0.5.
- `final_inference.py`: retrieves top-K Source2/Source3 entities for every test Source1 row, reranks them, applies the calibrated threshold, and writes the output CSV.
- `preflight.py`: fails before GPU training if the environment/data contract is broken.
- `run_full_pipeline.py`: runs all stages in fresh child processes so GPU memory is released between stages and progress is streamed to the terminal.

## Useful overrides

```bash
python run_full_pipeline.py \
  --bi-train-size 50000 \
  --ce-train-size 50000 \
  --validation-size 5000 \
  --calibration-size 5000 \
  --split-seed 42
```

For a quick smoke run you can intentionally use much smaller values.

## Runtime/progress

SentenceTransformer encoding/training already exposes tqdm progress/ETA. The corrected cross-encoder loop also logs current batch/optimizer progress and an estimated remaining time periodically during training and validation.

## Important behavior change

The bi-encoder's *fine-tuning rounds* no longer encode the whole training corpus. They encode only the selected bi-training universe (50k anchors + validation anchors + their GT positives). This is the main runtime-saving change.

The cross-encoder candidate stage does **not** search Source1 against Source1. It mirrors deployment: selected Source1 anchors query the complete Source2+Source3 target pool.
