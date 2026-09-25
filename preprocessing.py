#!/usr/bin/env python3
"""Preprocessing / data-handoff pipeline for the entity-resolution challenge.

Produces exactly six clean, model-ready parquet files (train/test x
source1/2/3) plus a copy of the ground truth and a manifest. This stage does
NOT generate candidates, scores, clusters, or matches -- see the module
docstring sections below for the full handoff contract this implements.

Usage:
    python preprocessing.py
    python preprocessing.py --chunk-size 200000 --address-workers 4
    python preprocessing.py --allow-address-fallback   # skip real libpostal

Run from the repository root (paths default to data/ and processed/).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from preproc.address_parser import (
    ADDRESS_COMPONENT_COLUMNS,
    LABEL_TO_COLUMN,
    LibpostalPool,
    LibpostalUnavailable,
    build_address_norm_from_labels,
    conservative_fallback,
)
from preproc.legal_designators import DESIGNATOR_MAPPING_VERSION, detect_and_expand
from preproc.phone import extract_phone_info
from preproc.text_norm import (
    ampersand_to_and,
    detect_script,
    nfkc_clean,
    strip_non_semantic_punctuation,
    to_latin,
)

REPO_ROOT = Path(__file__).resolve().parent
OFFICIAL_COLUMNS = ["entity_id", "business_name", "business_address", "country"]

SOURCES = [
    ("train", "source1", "train_source1.tsv"),
    ("train", "source2", "train_source2.tsv"),
    ("train", "source3", "train_source3.tsv"),
    ("test", "source1", "test_source1.tsv"),
    ("test", "source2", "test_source2.tsv"),
    ("test", "source3", "test_source3.tsv"),
]

DERIVED_COLUMNS = [
    "business_name_raw",
    "business_address_raw",
    "business_name_norm",
    "business_address_norm",
    "name_expanded",
    "name_core",
    "legal_designator_raw",
    "legal_designator_canonical",
    "legal_designator_status",
    "business_name_latin",
    "business_address_latin",
    "name_script",
    "address_script",
    "phone_candidates_json",
    "phone_e164_json",
    "phone_parse_status",
    "address_components_json",
    "address_expansions_json",
    "address_parse_status",
    *ADDRESS_COMPONENT_COLUMNS,
    "text_norm",
]


def compute_extra_columns_union(paths: list[Path]) -> list[str]:
    """Union of non-official columns across all six inputs, first-seen order."""
    extra: list[str] = []
    seen = set(OFFICIAL_COLUMNS)
    for path in paths:
        header = pd.read_csv(path, sep="\t", nrows=0).columns.tolist()
        for col in header:
            if col not in seen:
                seen.add(col)
                extra.append(col)
    return extra


def build_output_schema(extra_columns: list[str]) -> list[str]:
    return OFFICIAL_COLUMNS + extra_columns + DERIVED_COLUMNS


def preprocess_dataframe(
    df: pd.DataFrame,
    source_name: str,
    *,
    extra_columns: list[str],
    address_pool: LibpostalPool | None,
    allow_fallback: bool,
) -> pd.DataFrame:
    """Shared preprocessing logic, called identically for every train/test source.

    ``df`` must contain the four official columns read as plain strings (no
    NaN coercion, no numeric inference). Official column values are copied
    through unchanged; every derived column is computed fresh here. No
    train-only or test-only branches, and nothing branches on ``country``'s
    value -- only on whether it maps to a known ISO region for phone/address
    hints.
    """
    n = len(df)
    entity_id = df["entity_id"].tolist()
    business_name = df["business_name"].tolist()
    business_address = df["business_address"].tolist()
    country = df["country"].tolist()

    name_clean_list = []
    name_script_list = []
    name_latin_list = []
    business_name_norm_list = []
    name_core_list = []
    name_expanded_list = []
    legal_raw_list = []
    legal_canonical_list = []
    legal_status_list = []

    addr_clean_list = []
    addr_script_list = []
    addr_latin_list = []

    phone_candidates_list = []
    phone_e164_list = []
    phone_status_list = []

    for i in range(n):
        name_clean = nfkc_clean(business_name[i])
        name_script = detect_script(name_clean)
        name_latin, _ = to_latin(name_clean, name_script)
        name_pre_designator = ampersand_to_and(name_clean)

        designator = detect_and_expand(name_pre_designator)
        business_name_norm = strip_non_semantic_punctuation(designator.name_expanded)
        name_core = strip_non_semantic_punctuation(designator.name_core)

        name_clean_list.append(name_clean)
        name_script_list.append(name_script)
        name_latin_list.append(name_latin)
        business_name_norm_list.append(business_name_norm)
        name_core_list.append(name_core)
        name_expanded_list.append(business_name_norm)
        legal_raw_list.append(designator.legal_designator_raw)
        legal_canonical_list.append(designator.legal_designator_canonical)
        legal_status_list.append(designator.legal_designator_status)

        addr_clean = nfkc_clean(business_address[i])
        addr_script = detect_script(addr_clean)
        addr_latin, _ = to_latin(addr_clean, addr_script)
        addr_clean_list.append(addr_clean)
        addr_script_list.append(addr_script)
        addr_latin_list.append(addr_latin)

        phone_info = extract_phone_info(name_clean, addr_clean, country[i])
        phone_candidates_list.append(phone_info["phone_candidates"])
        phone_e164_list.append(phone_info["phone_e164"])
        phone_status_list.append(phone_info["phone_parse_status"])

    # Address component parsing is batched across the whole chunk so the
    # WSL libpostal bridge amortizes its per-call overhead.
    component_cols = {c: [None] * n for c in ADDRESS_COMPONENT_COLUMNS}
    address_components_json_list = [None] * n
    address_expansions_json_list = [None] * n
    address_norm_list = [""] * n
    address_status_list = [None] * n

    if address_pool is not None:
        batch = [(i, addr_clean_list[i]) for i in range(n) if addr_clean_list[i]]
        results = address_pool.parse_batch(batch) if batch else {}
    else:
        results = {}

    for i in range(n):
        addr_clean = addr_clean_list[i]
        if not addr_clean:
            address_status_list[i] = "empty_address"
            address_norm_list[i] = ""
            address_components_json_list[i] = json.dumps([])
            address_expansions_json_list[i] = json.dumps([])
            continue

        result = results.get(i)
        if result is not None and result.get("status") == "ok" and result.get("components"):
            components = result["components"]
            expansions = result.get("expansions", [])
            label_values: dict[str, str] = {}
            for value, label in components:
                label_values[label] = value
                col = LABEL_TO_COLUMN.get(label)
                if col:
                    component_cols[col][i] = value
            norm = build_address_norm_from_labels(label_values)
            address_components_json_list[i] = json.dumps(
                [{"value": v, "label": l} for v, l in components], ensure_ascii=False
            )
            address_expansions_json_list[i] = json.dumps(expansions, ensure_ascii=False)
            if norm:
                address_norm_list[i] = norm
                address_status_list[i] = "libpostal_parsed"
            else:
                address_norm_list[i] = addr_clean.lower()
                address_status_list[i] = "libpostal_parsed_empty_norm_fallback"
        else:
            if address_pool is not None and result is None:
                # Bridge ran but returned nothing for this row (shouldn't
                # normally happen since we only submit non-empty addresses).
                status_suffix = "no_result"
            elif result is not None and result.get("status") != "ok":
                status_suffix = "worker_error"
            elif address_pool is None:
                status_suffix = "no_libpostal_available"
            else:
                status_suffix = "no_components"
            fallback = conservative_fallback(addr_clean)
            for col, val in fallback.items():
                component_cols[col][i] = val
            address_norm_list[i] = addr_clean.lower()
            address_status_list[i] = f"fallback_conservative_clean_{status_suffix}"
            address_components_json_list[i] = json.dumps([])
            address_expansions_json_list[i] = json.dumps([])

    text_norm_list = [
        f"{business_name_norm_list[i]}|{address_norm_list[i]}" for i in range(n)
    ]

    out = pd.DataFrame({
        "entity_id": entity_id,
        "business_name": business_name,
        "business_address": business_address,
        "country": country,
    })
    for col in extra_columns:
        out[col] = df[col] if col in df.columns else None

    out["business_name_raw"] = business_name
    out["business_address_raw"] = business_address
    out["business_name_norm"] = business_name_norm_list
    out["business_address_norm"] = address_norm_list
    out["name_expanded"] = name_expanded_list
    out["name_core"] = name_core_list
    out["legal_designator_raw"] = legal_raw_list
    out["legal_designator_canonical"] = legal_canonical_list
    out["legal_designator_status"] = legal_status_list
    out["business_name_latin"] = name_latin_list
    out["business_address_latin"] = addr_latin_list
    out["name_script"] = name_script_list
    out["address_script"] = addr_script_list
    out["phone_candidates_json"] = [json.dumps(x, ensure_ascii=False) for x in phone_candidates_list]
    out["phone_e164_json"] = [json.dumps(x, ensure_ascii=False) for x in phone_e164_list]
    out["phone_parse_status"] = phone_status_list
    out["address_components_json"] = address_components_json_list
    out["address_expansions_json"] = address_expansions_json_list
    out["address_parse_status"] = address_status_list
    for col in ADDRESS_COMPONENT_COLUMNS:
        out[col] = component_cols[col]
    out["text_norm"] = text_norm_list

    return out[OFFICIAL_COLUMNS + extra_columns + DERIVED_COLUMNS]


def rel_or_abs(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def process_source_file(
    input_path: Path,
    output_path: Path,
    source_name: str,
    *,
    extra_columns: list[str],
    address_pool: LibpostalPool | None,
    allow_fallback: bool,
    chunk_size: int,
) -> dict:
    schema_cols = build_output_schema(extra_columns)
    arrow_schema = pa.schema([(c, pa.string()) for c in schema_cols])

    row_count = 0
    null_entity_ids = 0
    fallback_rows = 0
    writer = None
    reader = pd.read_csv(
        input_path,
        sep="\t",
        dtype=str,
        keep_default_na=False,
        na_values=[],
        chunksize=chunk_size,
    )
    try:
        for chunk in reader:
            processed = preprocess_dataframe(
                chunk,
                source_name,
                extra_columns=extra_columns,
                address_pool=address_pool,
                allow_fallback=allow_fallback,
            )
            null_entity_ids += int(processed["entity_id"].isna().sum()) + int((processed["entity_id"] == "").sum())
            fallback_rows += int(processed["address_parse_status"].str.startswith("fallback_").sum())
            table = pa.Table.from_pandas(processed[schema_cols], schema=arrow_schema, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(output_path, arrow_schema)
            writer.write_table(table)
            row_count += len(chunk)
            print(f"  [{source_name}] {row_count:,} rows processed", flush=True)
    finally:
        if writer is not None:
            writer.close()

    return {
        "row_count": row_count,
        "null_entity_ids": null_entity_ids,
        "fallback_address_rows": int(fallback_rows),
    }


def validate_source(input_path: Path, output_path: Path) -> dict:
    """Post-hoc validation: re-read input & output and check the contract."""
    errors = []

    input_df = pd.read_csv(
        input_path, sep="\t", dtype=str, keep_default_na=False, na_values=[]
    )
    output_df = pd.read_parquet(output_path, columns=OFFICIAL_COLUMNS)

    if len(input_df) != len(output_df):
        errors.append(f"row count mismatch: input={len(input_df)} output={len(output_df)}")

    if not input_df["entity_id"].equals(output_df["entity_id"]):
        errors.append("entity_id sequence differs between input and output (order or value)")

    if (output_df["entity_id"] == "").any():
        errors.append("entity_id has empty/null values in output")

    if output_df["entity_id"].duplicated().any():
        dupes = output_df["entity_id"][output_df["entity_id"].duplicated()].unique()[:5]
        errors.append(f"entity_id has duplicates in output, e.g. {list(dupes)}")

    for col in OFFICIAL_COLUMNS:
        if col not in output_df.columns:
            errors.append(f"official column missing from output: {col}")
            continue
        if not input_df[col].equals(output_df[col]):
            mismatch_mask = input_df[col].values != output_df[col].values
            n_mismatch = int(mismatch_mask.sum())
            errors.append(f"official column '{col}' changed on {n_mismatch} row(s)")

    return {"passed": len(errors) == 0, "errors": errors, "row_count": len(output_df)}


def validate_schemas(output_paths: dict[str, Path]) -> dict:
    schemas = {}
    for name, path in output_paths.items():
        schemas[name] = pq.read_schema(path).names
    first = next(iter(schemas.values()))
    mismatches = {name: cols for name, cols in schemas.items() if cols != first}
    missing_required = []
    required = set(OFFICIAL_COLUMNS + DERIVED_COLUMNS)
    for name, cols in schemas.items():
        missing = required - set(cols)
        if missing:
            missing_required.append({name: sorted(missing)})
    return {
        "all_identical": len(mismatches) == 0,
        "mismatches": mismatches,
        "missing_required_columns": missing_required,
    }


def gather_dependency_versions() -> dict:
    packages = [
        "pandas", "pyarrow", "regex", "phonenumbers", "Unidecode",
        "aksharamukha", "cleanco", "pycountry", "PyYAML",
    ]
    versions = {}
    for pkg in packages:
        try:
            versions[pkg] = pkg_version(pkg)
        except PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def git_commit_hash() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
            text=True, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data"))
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "data" / "processed"))
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--address-workers", type=int, default=4)
    parser.add_argument(
        "--allow-address-fallback",
        action="store_true",
        help=(
            "If the WSL libpostal bridge cannot start, proceed anyway using "
            "only the conservative regex fallback for address components "
            "(no real address parsing). Without this flag, a missing "
            "libpostal bridge is a fatal error."
        ),
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_paths = {
        f"{split}_{src}": data_dir / split / fname for split, src, fname in SOURCES
    }
    for name, path in input_paths.items():
        if not path.is_file():
            print(f"FATAL: missing input file for {name}: {path}", file=sys.stderr)
            return 1

    gt_input = data_dir / "train" / "train_ground_truth.tsv"
    if not gt_input.is_file():
        print(f"FATAL: missing ground truth file: {gt_input}", file=sys.stderr)
        return 1

    extra_columns = compute_extra_columns_union(list(input_paths.values()))
    print(f"Extra (non-official) input columns found: {extra_columns or '(none)'}")

    address_pool = None
    address_parser_status = "unavailable"
    try:
        print(f"Starting {args.address_workers} libpostal WSL worker(s)...")
        t0 = time.time()
        address_pool = LibpostalPool(n_workers=args.address_workers)
        print(f"  ready in {time.time() - t0:.1f}s")
        address_parser_status = "libpostal_via_wsl_bridge"
    except LibpostalUnavailable as exc:
        if not args.allow_address_fallback:
            print("FATAL: libpostal WSL bridge unavailable:", file=sys.stderr)
            print(str(exc), file=sys.stderr)
            print(
                "Re-run preproc/setup_libpostal_wsl.sh inside your WSL distro, "
                "or pass --allow-address-fallback to proceed with the "
                "conservative regex fallback only (weaker address components).",
                file=sys.stderr,
            )
            return 1
        print(f"WARNING: libpostal bridge unavailable ({exc}); using fallback for ALL rows.")
        address_parser_status = "fallback_no_libpostal_available_for_entire_run"

    manifest = {
        "run_timestamp_utc": pd.Timestamp.now("UTC").isoformat(),
        "git_commit_hash": git_commit_hash(),
        "input_files": {},
        "output_files": {},
        "row_counts_before_after": {},
        "null_counts_before_after": {},
        "duplicate_id_checks": {},
        "official_column_integrity_checks": {},
        "schema_checks": {},
        "transformations_used": [
            "unicode_nfkc_normalization",
            "zero_width_control_char_removal",
            "whitespace_normalization",
            "dominant_script_detection",
            "aksharamukha_transliteration_for_supported_indic_scripts",
            "unidecode_transliteration_fallback",
            "ampersand_to_and",
            "terminal_legal_designator_detection_and_canonicalization",
            "phone_candidate_regex_extraction",
            "phonenumbers_validation_and_e164_formatting",
            "libpostal_address_parsing_via_wsl_bridge"
            if address_pool is not None
            else "conservative_regex_address_fallback_only",
            "conservative_regex_address_fallback_per_row_when_libpostal_empty",
        ],
        "dependencies": gather_dependency_versions(),
        "legal_designator_mapping": {
            "source": "preproc/legal_designators.yml (curated canonical forms) "
            "+ cleanco.termdata (broad multilingual detection vocabulary)",
            "version_or_hash": DESIGNATOR_MAPPING_VERSION,
        },
        "address_parser": {
            "library": "libpostal",
            "status": address_parser_status,
        },
        "validation_status": "pending",
    }

    output_paths = {}
    try:
        for split, src, fname in SOURCES:
            key = f"{split}_{src}"
            input_path = input_paths[key]
            output_path = output_dir / f"{key}.parquet"
            output_paths[key] = output_path
            print(f"\n=== Processing {key} ({input_path}) ===")
            t0 = time.time()
            stats = process_source_file(
                input_path,
                output_path,
                key,
                extra_columns=extra_columns,
                address_pool=address_pool,
                allow_fallback=args.allow_address_fallback,
                chunk_size=args.chunk_size,
            )
            elapsed = time.time() - t0
            print(f"  done: {stats['row_count']:,} rows in {elapsed:.1f}s "
                  f"({stats['fallback_address_rows']:,} used the address fallback)")

            manifest["input_files"][key] = {
                "path": rel_or_abs(input_path),
                "sha256": sha256_file(input_path),
            }
            manifest["output_files"][key] = {
                "path": rel_or_abs(output_path),
                "sha256": sha256_file(output_path),
            }
            manifest["row_counts_before_after"][key] = {
                "before": stats["row_count"], "after": stats["row_count"],
            }
            manifest["null_counts_before_after"][key] = {
                "entity_id_nulls_after": stats["null_entity_ids"],
            }
    except Exception:
        traceback.print_exc()
        if address_pool is not None:
            address_pool.close()
        return 1

    # ground truth: copy unchanged
    gt_output = output_dir / "train_ground_truth.tsv"
    gt_output.write_bytes(gt_input.read_bytes())
    manifest["input_files"]["train_ground_truth"] = {
        "path": rel_or_abs(gt_input), "sha256": sha256_file(gt_input),
    }
    manifest["output_files"]["train_ground_truth"] = {
        "path": rel_or_abs(gt_output), "sha256": sha256_file(gt_output),
    }
    if manifest["input_files"]["train_ground_truth"]["sha256"] != manifest["output_files"]["train_ground_truth"]["sha256"]:
        print("FATAL: train_ground_truth.tsv copy does not match original byte-for-byte.", file=sys.stderr)
        if address_pool is not None:
            address_pool.close()
        return 1

    if address_pool is not None:
        address_pool.close()

    print("\n=== Validating outputs ===")
    all_passed = True
    for split, src, fname in SOURCES:
        key = f"{split}_{src}"
        result = validate_source(input_paths[key], output_paths[key])
        manifest["official_column_integrity_checks"][key] = result
        status = "PASS" if result["passed"] else "FAIL"
        print(f"  {key}: {status}" + (f" -- {result['errors']}" if not result["passed"] else ""))
        if not result["passed"]:
            all_passed = False

        dup_check = pd.read_parquet(output_paths[key], columns=["entity_id"])
        n_dupes = int(dup_check["entity_id"].duplicated().sum())
        manifest["duplicate_id_checks"][key] = {"duplicate_count": n_dupes}
        if n_dupes:
            all_passed = False

    schema_result = validate_schemas(output_paths)
    manifest["schema_checks"] = schema_result
    print(f"  schema check: {'PASS' if schema_result['all_identical'] else 'FAIL'}")
    if not schema_result["all_identical"]:
        all_passed = False

    manifest["validation_status"] = "passed" if all_passed else "failed"
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nValidation status: {manifest['validation_status'].upper()}")
    print(f"Manifest written to {manifest_path}")

    if not all_passed:
        print("\nOne or more validation checks FAILED. See manifest.json for details.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
