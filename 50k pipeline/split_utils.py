from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def load_id_list(path: str | None) -> list[str]:
    if not path:
        return []
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Anchor-id file not found: {p}")
    if p.suffix.lower() == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            # Allow {"ids": [...]} for convenience.
            obj = obj.get("ids", [])
        if not isinstance(obj, list):
            raise ValueError(f"Expected a JSON list of IDs in {p}")
        return [str(x).strip() for x in obj if str(x).strip()]
    return [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_id_list(path: str | Path, ids: Iterable[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    vals = [str(x) for x in ids]
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(vals, indent=2), encoding="utf-8")
    tmp.replace(p)


def subset_gt(gt_map: dict[str, set[str]], ids: Iterable[str]) -> dict[str, set[str]]:
    return {aid: gt_map[aid] for aid in ids if aid in gt_map}
