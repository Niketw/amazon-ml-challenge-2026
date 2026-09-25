"""Address parsing: a persistent libpostal bridge into WSL, plus a
conservative, deterministic fallback used only when libpostal produces
nothing useful for a given row (or, if explicitly allowed, for an entire run
where the bridge itself is unavailable).

libpostal has no native Windows build; this repo's pipeline runs on Windows,
so real component parsing happens via a persistent worker process started
inside a WSL Linux distro (see wsl_libpostal_worker.py) and driven over
stdin/stdout as newline-delimited JSON. That keeps the ~1-2s model load a
one-time cost instead of paying it per batch.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from queue import Queue

import regex

from .text_norm import nfkc_clean

WSL_DISTRO = os.environ.get("PREPROC_WSL_DISTRO", "Ubuntu-22.04")
WSL_USER = os.environ.get("PREPROC_WSL_USER", "root")
_WORKER_SCRIPT = os.path.join(os.path.dirname(__file__), "wsl_libpostal_worker.py")

# Order fixed by the handoff contract.
_ADDRESS_NORM_LABEL_ORDER = [
    "house", "house_number", "building", "road", "unit", "po_box", "suburb",
    "city_district", "city", "state_district", "state", "postcode", "country",
]

_LABEL_TO_COLUMN = {
    "house": "address_house",
    "house_number": "address_house_number",
    "unit": "address_unit",
    "po_box": "address_po_box",
    "road": "address_road",
    "suburb": "address_suburb",
    "city_district": "address_city_district",
    "city": "address_city",
    "state_district": "address_state_district",
    "state": "address_state",
    "postcode": "address_postcode",
    "country": "address_country",
    # "building" has no direct libpostal label; left null rather than
    # guessed from "house" (which conflates named buildings and venues).
}
ADDRESS_COMPONENT_COLUMNS = list(_LABEL_TO_COLUMN.values()) + ["address_building"]
LABEL_TO_COLUMN = _LABEL_TO_COLUMN


def _wsl_path(windows_path: str) -> str:
    drive, rest = os.path.splitdrive(os.path.abspath(windows_path))
    rest = rest.replace("\\", "/")
    return f"/mnt/{drive[0].lower()}{rest}"


class LibpostalUnavailable(RuntimeError):
    pass


class _Worker:
    def __init__(self, distro: str, user: str, startup_timeout: float = 180.0):
        wsl_script_path = _wsl_path(_WORKER_SCRIPT)
        try:
            self.proc = subprocess.Popen(
                ["wsl.exe", "-d", distro, "-u", user, "--", "python3", wsl_script_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        except FileNotFoundError as exc:
            raise LibpostalUnavailable(
                "wsl.exe not found on PATH. Install/enable WSL, or run with "
                "--allow-address-fallback to skip real address parsing."
            ) from exc

        ready_line = self.proc.stdout.readline()
        if ready_line.strip() != "READY":
            stderr = self.proc.stderr.read()
            self.proc.kill()
            raise LibpostalUnavailable(
                f"libpostal WSL worker failed to start (distro={distro!r}, "
                f"user={user!r}). stderr:\n{stderr}\n"
                "Re-run the WSL libpostal setup, or pass --allow-address-fallback "
                "to proceed without real address component parsing."
            )
        self._lock = threading.Lock()

    def request(self, idx: int, address: str) -> dict:
        with self._lock:
            self.proc.stdin.write(json.dumps({"i": idx, "address": address}) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        if not line:
            stderr = self.proc.stderr.read()
            raise LibpostalUnavailable(f"libpostal WSL worker died mid-run. stderr:\n{stderr}")
        return json.loads(line)

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.terminate()


class LibpostalPool:
    """A small pool of persistent WSL libpostal workers."""

    def __init__(self, n_workers: int = 4, distro: str = WSL_DISTRO, user: str = WSL_USER):
        self.workers = [_Worker(distro, user) for _ in range(max(1, n_workers))]

    def parse_batch(self, items: list[tuple[int, str]]) -> dict[int, dict]:
        """items: list of (idx, cleaned_address). Returns idx -> worker response."""
        results: dict[int, dict] = {}
        results_lock = threading.Lock()
        n_workers = len(self.workers)
        queues: list[list[tuple[int, str]]] = [[] for _ in range(n_workers)]
        for pos, item in enumerate(items):
            queues[pos % n_workers].append(item)

        def run_worker(worker: _Worker, work: list[tuple[int, str]]):
            local = {}
            for idx, addr in work:
                local[idx] = worker.request(idx, addr)
            with results_lock:
                results.update(local)

        threads = [
            threading.Thread(target=run_worker, args=(w, q))
            for w, q in zip(self.workers, queues)
            if q
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return results

    def close(self):
        for w in self.workers:
            w.close()


# --- conservative, deterministic fallback (per-row, or whole-run if the
# bridge is unavailable and the caller explicitly allows it) -------------

_PO_BOX_RE = regex.compile(r"\bP\.?\s*O\.?\s*BOX\s*[:#-]?\s*\d+\b", flags=regex.IGNORECASE)
_UNIT_RE = regex.compile(
    r"\b(?:UNIT|APT|APARTMENT|SUITE|STE)\.?\s*[:#-]?\s*([A-Za-z0-9\-]+)\b",
    flags=regex.IGNORECASE,
)
_POSTCODE_RE = regex.compile(r"(?<!\d)\d{4,8}(?:-\d{3,4})?(?!\d)")
_LEADING_HOUSE_NUMBER_RE = regex.compile(r"^\s*([0-9][0-9A-Za-z/\-]*)\s+")


def conservative_fallback(address_clean: str) -> dict:
    """Best-effort component extraction without libpostal.

    Deliberately shallow: only pulls out signals that are safe to extract
    with generic patterns (PO box, a unit token, a trailing postcode-shaped
    number, a leading house-number token). Everything else stays null.
    """
    components: dict[str, str | None] = {c: None for c in _LABEL_TO_COLUMN.values()}
    components["address_building"] = None

    po_match = _PO_BOX_RE.search(address_clean)
    if po_match:
        components["address_po_box"] = po_match.group(0)

    unit_match = _UNIT_RE.search(address_clean)
    if unit_match:
        components["address_unit"] = unit_match.group(1)

    postcode_matches = _POSTCODE_RE.findall(address_clean)
    if postcode_matches:
        components["address_postcode"] = postcode_matches[-1]

    house_match = _LEADING_HOUSE_NUMBER_RE.match(address_clean)
    if house_match and any(ch.isdigit() for ch in house_match.group(1)):
        components["address_house_number"] = house_match.group(1)

    return components


def build_address_norm_from_labels(label_values: dict[str, str]) -> str:
    """Join components in the contract's fixed order; lowercase; collapse spaces."""
    parts = [label_values[label] for label in _ADDRESS_NORM_LABEL_ORDER if label_values.get(label)]
    if not parts:
        return ""
    text = ", ".join(parts)
    return nfkc_clean(text).lower()
