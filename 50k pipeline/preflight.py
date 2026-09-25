#!/usr/bin/env python3
"""Fail-fast checks before expensive GPU work begins."""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
from pathlib import Path


def version_tuple(v: str):
    out = []
    for x in v.split(".")[:3]:
        num = "".join(c for c in x if c.isdigit())
        out.append(int(num or 0))
    return tuple(out + [0] * (3 - len(out)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    args = p.parse_args()

    print("=" * 72)
    print("PIPELINE PREFLIGHT")
    print("=" * 72)
    failures, warnings = [], []

    required_modules = [
        "torch", "transformers", "sentence_transformers", "peft",
        "bitsandbytes", "faiss", "pandas", "numpy", "sklearn", "pyarrow",
    ]
    loaded = {}
    for name in required_modules:
        try:
            loaded[name] = importlib.import_module(name)
            ver = getattr(loaded[name], "__version__", "unknown")
            print(f"[OK] import {name:<22} {ver}")
        except Exception as exc:
            failures.append(f"Cannot import {name}: {exc}")

    if "transformers" in loaded:
        v = loaded["transformers"].__version__
        if version_tuple(v) < (4, 51, 0):
            failures.append(f"transformers {v} is too old for Qwen3; need >=4.51.0")

    if "torch" in loaded:
        torch = loaded["torch"]
        if not torch.cuda.is_available():
            failures.append("CUDA is not available")
        else:
            print(f"[OK] CUDA runtime: {torch.version.cuda}")
            print(f"[OK] GPU: {torch.cuda.get_device_name(0)}")
            free_b, total_b = torch.cuda.mem_get_info(0)
            print(f"[OK] VRAM free/total: {free_b/2**30:.1f}/{total_b/2**30:.1f} GiB")

    if "faiss" in loaded:
        faiss = loaded["faiss"]
        ng = faiss.get_num_gpus() if hasattr(faiss, "get_num_gpus") else 0
        if ng < 1 or not hasattr(faiss, "StandardGpuResources"):
            warnings.append("FAISS GPU support was not detected; retrieval will be slower or may use CPU.")
        else:
            print(f"[OK] FAISS sees {ng} GPU(s)")

    try:
        import flash_attn  # noqa: F401
        print("[OK] flash-attn available")
    except Exception:
        warnings.append("flash-attn unavailable; cross-encoder will fall back to PyTorch SDPA.")

    data_dir = Path(args.data_dir)
    expected = [
        "train_source1.parquet", "train_source2.parquet", "train_source3.parquet",
        "train_ground_truth.tsv",
    ]
    for name in expected:
        path = data_dir / name
        if path.is_file():
            print(f"[OK] {path}")
        else:
            failures.append(f"Missing required file: {path}")

    try:
        import pyarrow.parquet as pq
        for name in expected[:3]:
            path = data_dir / name
            if not path.is_file():
                continue
            cols = set(pq.ParquetFile(path).schema.names)
            missing = {"entity_id", "text_norm"} - cols
            if missing:
                failures.append(f"{path} missing columns: {sorted(missing)}")
    except Exception as exc:
        failures.append(f"Could not inspect parquet schemas: {exc}")

    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(Path(args.checkpoint_dir).resolve())
    print(f"[INFO] Disk free: {usage.free/2**30:.1f} GiB")
    if usage.free < 20 * 2**30:
        warnings.append("Less than 20 GiB disk free; model caches/checkpoints may exhaust storage.")

    for w in warnings:
        print(f"[WARN] {w}")
    if failures:
        for x in failures:
            print(f"[FAIL] {x}")
        print("PREFLIGHT FAILED")
        sys.exit(2)
    print("PREFLIGHT PASSED")


if __name__ == "__main__":
    main()
