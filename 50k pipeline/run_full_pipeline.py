#!/usr/bin/env python3
"""One-command orchestrator for the complete Amazon ML entity-resolution pipeline.

Runs each GPU-heavy stage in a fresh child process so VRAM is fully released
between the bi-encoder, reranker training, calibration, and final inference.
Child scripts are independently resumable.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def atomic_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_stage(name: str, cmd: list[str], log_path: Path, env: dict) -> float:
    started = time.time()
    banner = f"\n{'='*78}\n[{name}] START\n$ {' '.join(shlex.quote(x) for x in cmd)}\n{'='*78}"
    print(banner, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(banner + "\n")
        proc = subprocess.Popen(
            cmd,
            cwd=str(HERE),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        rc = proc.wait()
    elapsed = time.time() - started
    if rc != 0:
        raise SystemExit(f"[{name}] FAILED with exit code {rc} after {elapsed/60:.1f} min")
    print(f"[{name}] COMPLETE in {elapsed/60:.1f} min", flush=True)
    return elapsed


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--checkpoint-dir", default="checkpoints/50k_run")
    p.add_argument("--logs-dir", default="logs/50k_run")
    p.add_argument("--hf-home", default=os.environ.get("HF_HOME", ".cache/huggingface"))

    # New methodology: two different 50k GT-anchor training subsets.
    p.add_argument("--bi-train-size", type=int, default=50_000)
    p.add_argument("--ce-train-size", type=int, default=50_000)
    p.add_argument("--validation-size", type=int, default=5_000)
    p.add_argument("--calibration-size", type=int, default=5_000)
    p.add_argument("--split-seed", type=int, default=42)

    # Bi-encoder knobs (same defaults as supplied implementation)
    p.add_argument("--bi-max-rounds", type=int, default=5)
    p.add_argument("--bi-top-k", type=int, default=30)
    p.add_argument("--bi-hard-negatives", type=int, default=7)
    p.add_argument("--bi-batch-size", type=int, default=64)
    p.add_argument("--bi-encode-batch-size", type=int, default=512)
    p.add_argument("--bi-learning-rate", type=float, default=2e-5)
    p.add_argument("--bi-convergence", type=float, default=0.005)

    # Cross-encoder knobs (same modeling approach as supplied implementation)
    p.add_argument("--ce-epochs", type=int, default=3)
    p.add_argument("--ce-batch-size", type=int, default=8)
    p.add_argument("--ce-grad-accum", type=int, default=4)
    p.add_argument("--ce-eval-batch-size", type=int, default=16)
    p.add_argument("--ce-learning-rate", type=float, default=2e-4)
    p.add_argument("--ce-max-seq-length", type=int, default=512)
    p.add_argument("--ce-neg-pos-ratio", type=int, default=3)

    # Final inference
    p.add_argument("--test-source1", default="test_source1.parquet")
    p.add_argument("--test-source2", default="test_source2.parquet")
    p.add_argument("--test-source3", default="test_source3.parquet")
    p.add_argument("--output", default="output.csv")
    p.add_argument("--skip-final-inference", action="store_true")
    args = p.parse_args()

    data_dir = Path(args.data_dir).resolve()
    ckpt = Path(args.checkpoint_dir).resolve()
    logs = Path(args.logs_dir).resolve()
    run_state_path = ckpt / "full_pipeline_state.json"
    ckpt.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "true"
    env["HF_HOME"] = str(Path(args.hf_home).resolve())
    env["PYTHONPATH"] = str(HERE) + os.pathsep + env.get("PYTHONPATH", "")

    state = {
        "started_at_unix": time.time(),
        "data_dir": str(data_dir),
        "checkpoint_dir": str(ckpt),
        "stages": {},
    }
    atomic_json(run_state_path, state)
    py = sys.executable
    total_t0 = time.time()

    # 0. Fail before spending GPU time on a broken environment/data contract.
    t = run_stage(
        "PREFLIGHT",
        [py, str(HERE / "preflight.py"), "--data-dir", str(data_dir), "--checkpoint-dir", str(ckpt)],
        logs / "orchestrator.log", env,
    )
    state["stages"]["preflight"] = {"seconds": t, "complete": True}
    atomic_json(run_state_path, state)

    # 0b. Deterministically create disjoint anchor subsets once.
    subset_dir = ckpt / "subsets"
    t = run_stage(
        "PREPARE DISJOINT 50K SUBSETS",
        [
            py, str(HERE / "prepare_training_subsets.py"),
            "--data-dir", str(data_dir),
            "--output-dir", str(subset_dir),
            "--bi-size", str(args.bi_train_size),
            "--ce-size", str(args.ce_train_size),
            "--validation-size", str(args.validation_size),
            "--calibration-size", str(args.calibration_size),
            "--seed", str(args.split_seed),
        ],
        logs / "orchestrator.log", env,
    )
    split_manifest = read_json(subset_dir / "subset_manifest.json")
    bi_train_ids = subset_dir / "bi_train_ids.json"
    ce_train_ids = subset_dir / "ce_train_ids.json"
    validation_ids = subset_dir / "validation_ids.json"
    calibration_ids = subset_dir / "calibration_ids.json"
    state["stages"]["subsets"] = {"seconds": t, "complete": True, **split_manifest}
    atomic_json(run_state_path, state)

    # 1. Bi-encoder tuning ONLY on the selected bi subset (+ held-out validation).
    t = run_stage(
        "BI-ENCODER",
        [
            py, str(HERE / "bi_encoder_finetuning.py"),
            "--data-dir", str(data_dir),
            "--checkpoint-dir", str(ckpt),
            "--max-rounds", str(args.bi_max_rounds),
            "--top-k", str(args.bi_top_k),
            "--hard-negatives", str(args.bi_hard_negatives),
            "--batch-size", str(args.bi_batch_size),
            "--encode-batch-size", str(args.bi_encode_batch_size),
            "--learning-rate", str(args.bi_learning_rate),
            "--convergence-threshold", str(args.bi_convergence),
            "--train-ids", str(bi_train_ids),
            "--val-ids", str(validation_ids),
            "--subset-only-corpus",
            "--log-file", str(logs / "bi_encoder.log"),
        ],
        logs / "orchestrator.log", env,
    )
    bi_manifest = read_json(ckpt / "best_bi_encoder.json")
    best_bi = bi_manifest["best_model_path"]
    state["stages"]["bi_encoder"] = {"seconds": t, "complete": True, "best_model": best_bi}
    atomic_json(run_state_path, state)

    # 2. Cross-encoder QLoRA fine-tuning on top-K hard candidates.
    ce_dir = ckpt / "cross_encoder"
    t = run_stage(
        "CROSS-ENCODER",
        [
            py, str(HERE / "cross_encoder_finetuning.py"),
            "--data-dir", str(data_dir),
            "--bi-checkpoint", str(best_bi),
            "--output-dir", str(ce_dir),
            "--epochs", str(args.ce_epochs),
            "--batch-size", str(args.ce_batch_size),
            "--grad-accum", str(args.ce_grad_accum),
            "--eval-batch-size", str(args.ce_eval_batch_size),
            "--retrieval-top-k", str(args.bi_top_k),
            "--encode-batch-size", str(args.bi_encode_batch_size),
            "--max-seq-length", str(args.ce_max_seq_length),
            "--learning-rate", str(args.ce_learning_rate),
            "--neg-pos-ratio", str(args.ce_neg_pos_ratio),
            "--train-ids", str(ce_train_ids),
            "--val-ids", str(validation_ids),
            "--extra-candidate-ids", str(calibration_ids),
            "--log-file", str(logs / "cross_encoder.log"),
        ],
        logs / "orchestrator.log", env,
    )
    ce_manifest_path = ce_dir / "best_cross_encoder.json"
    if ce_manifest_path.exists():
        best_ce = read_json(ce_manifest_path)["best_checkpoint_path"]
    else:
        best_ce = read_json(ce_dir / "pipeline_state.json")["best_checkpoint_path"]
    state["stages"]["cross_encoder"] = {"seconds": t, "complete": True, "best_adapter": best_ce}
    atomic_json(run_state_path, state)

    # 3. Tune the final binary decision threshold on the separate calibration subset.
    decision_path = ckpt / "decision_config.json"
    t = run_stage(
        "F0.5 CALIBRATION",
        [
            py, str(HERE / "threshold_tuning.py"),
            "--data-dir", str(data_dir),
            "--candidates", str(ce_dir / "candidates.json"),
            "--adapter", str(best_ce),
            "--output", str(decision_path),
            "--scores-output", str(ckpt / "calibration_pair_scores.parquet"),
            "--anchor-ids", str(calibration_ids),
            "--batch-size", str(args.ce_eval_batch_size),
            "--max-seq-length", str(args.ce_max_seq_length),
            "--log-file", str(logs / "threshold_tuning.log"),
        ],
        logs / "orchestrator.log", env,
    )
    decision = read_json(decision_path)
    state["stages"]["calibration"] = {
        "seconds": t, "complete": True,
        "threshold": decision["threshold"], "validation_f0.5": decision["f0.5"],
    }
    atomic_json(run_state_path, state)

    # 4. If test parquet files are already present, make the submission in the
    # same uninterrupted invocation.  Otherwise training+calibration is complete.
    test_paths = [
        data_dir / args.test_source1,
        data_dir / args.test_source2,
        data_dir / args.test_source3,
    ]
    if not args.skip_final_inference and all(x.is_file() for x in test_paths):
        t = run_stage(
            "FINAL INFERENCE",
            [
                py, str(HERE / "final_inference.py"),
                "--source1", str(test_paths[0]),
                "--source2", str(test_paths[1]),
                "--source3", str(test_paths[2]),
                "--bi-checkpoint", str(best_bi),
                "--ce-adapter", str(best_ce),
                "--decision-config", str(decision_path),
                "--output", str(Path(args.output).resolve()),
                "--top-k", str(args.bi_top_k),
                "--bi-batch-size", str(args.bi_encode_batch_size),
                "--ce-batch-size", str(args.ce_eval_batch_size),
                "--log-file", str(logs / "final_inference.log"),
            ],
            logs / "orchestrator.log", env,
        )
        state["stages"]["final_inference"] = {"seconds": t, "complete": True, "output": str(Path(args.output).resolve())}
    else:
        missing = [str(x) for x in test_paths if not x.is_file()]
        state["stages"]["final_inference"] = {
            "complete": False,
            "skipped": True,
            "reason": "--skip-final-inference" if args.skip_final_inference else f"missing test files: {missing}",
        }
        print("\n[FINAL INFERENCE] skipped: test parquet files are not all present.", flush=True)

    state["complete"] = True
    state["total_seconds"] = time.time() - total_t0
    atomic_json(run_state_path, state)

    print("\n" + "=" * 78)
    print("FULL PIPELINE COMPLETE")
    print(f"Total elapsed: {state['total_seconds']/60:.1f} min")
    print(f"Bi training anchors: {split_manifest['bi_train_size']:,}")
    print(f"Cross training anchors: {split_manifest['ce_train_size']:,}")
    print(f"Best bi-encoder: {best_bi}")
    print(f"Best cross-encoder adapter: {best_ce}")
    print(f"Decision threshold: {decision['threshold']:.8f}")
    print(f"Validation F0.5: {decision['f0.5']:.4f}")
    if state["stages"]["final_inference"].get("complete"):
        print(f"Submission/output: {state['stages']['final_inference']['output']}")
    print(f"Run state: {run_state_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
