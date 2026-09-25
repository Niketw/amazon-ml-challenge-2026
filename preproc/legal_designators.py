"""Terminal corporate legal-designator detection and canonicalization.

Detection is broad (cleanco's bundled international term list, "supplemented
by" our own curated variants). Canonicalization to a long form is narrow: it
only fires for the curated, explicitly-unambiguous entries in
``legal_designators.yml``. Anything else that is *detected* is still stripped
out of ``name_core``, but its canonical form is left null and the ambiguity
is recorded rather than invented.

Matching is done on a terminal window of up to ``_MAX_DESIGNATOR_WORDS``
whitespace-separated words, fused into a single lowercase ASCII-alnum-only
string for comparison. Fusing removes both punctuation *and* inter-word
spaces, which is what makes "ltd", "ltd.", "l.t.d." and "L T D" compare equal
without touching punctuation anywhere else in the name.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import regex
import yaml
from cleanco.clean import get_unique_terms

_YAML_PATH = os.path.join(os.path.dirname(__file__), "legal_designators.yml")

_FUSE_RE = regex.compile(r"[^0-9a-z]+")


def _fuse(text: str) -> str:
    return _FUSE_RE.sub("", text.lower())


@dataclass(frozen=True)
class DesignatorEntry:
    canonical: str | None
    ambiguous: bool
    source: str


def _load_yaml_entries() -> dict:
    with open(_YAML_PATH, "r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    entries: dict[str, DesignatorEntry] = {}
    max_words = 1
    for _key, spec in doc.get("canonical_designators", {}).items():
        canonical = spec["canonical"]
        ambiguous = bool(spec.get("ambiguous", False))
        for variant in spec.get("variants", []):
            fused = _fuse(variant)
            if not fused:
                continue
            n_words = len(variant.split())
            max_words = max(max_words, n_words)
            entries[fused] = DesignatorEntry(
                canonical=None if ambiguous else canonical,
                ambiguous=ambiguous,
                source="curated_yaml",
            )
    return entries, max_words, doc.get("version", "unknown")


def _load_cleanco_entries() -> dict:
    entries: dict[str, DesignatorEntry] = {}
    max_words = 1
    for term in get_unique_terms():
        fused = _fuse(term)
        if not fused:
            continue
        n_words = len(term.split())
        max_words = max(max_words, n_words)
        entries.setdefault(
            fused,
            DesignatorEntry(canonical=None, ambiguous=True, source="cleanco"),
        )
    return entries, max_words


_YAML_ENTRIES, _YAML_MAX_WORDS, DESIGNATOR_MAPPING_VERSION = _load_yaml_entries()
_CLEANCO_ENTRIES, _CLEANCO_MAX_WORDS = _load_cleanco_entries()

# YAML entries take precedence over cleanco's broader (unclassified) terms.
_ALL_ENTRIES: dict[str, DesignatorEntry] = dict(_CLEANCO_ENTRIES)
_ALL_ENTRIES.update(_YAML_ENTRIES)

_MAX_DESIGNATOR_WORDS = min(max(_YAML_MAX_WORDS, _CLEANCO_MAX_WORDS), 6)


@dataclass(frozen=True)
class DesignatorResult:
    name_core: str
    name_expanded: str
    legal_designator_raw: str | None
    legal_designator_canonical: str | None
    legal_designator_status: str  # none_detected | canonical_mapped |
    # detected_ambiguous_no_canonical_mapping | detected_no_canonical_mapping


def detect_and_expand(name: str) -> DesignatorResult:
    """Detect a terminal legal designator in ``name`` and canonicalize it.

    ``name`` should already be NFKC-normalized, whitespace-collapsed, and
    have "&" converted to "and" (steps 1-7 of the name pipeline), but should
    NOT yet have its punctuation stripped — that final cleanup happens after
    this step so the fused-suffix comparison here only affects the terminal
    designator, never the rest of the name.
    """
    words = name.split()
    if len(words) < 2:
        return DesignatorResult(name, name, None, None, "none_detected")

    max_k = min(_MAX_DESIGNATOR_WORDS, len(words) - 1)
    for k in range(max_k, 0, -1):
        tail_words = words[-k:]
        fused = _fuse(" ".join(tail_words))
        if not fused:
            continue
        entry = _ALL_ENTRIES.get(fused)
        if entry is None:
            continue

        raw_suffix = " ".join(tail_words)
        core = " ".join(words[:-k])
        if entry.canonical is not None:
            expanded = f"{core} {entry.canonical}".strip()
            status = "canonical_mapped"
        else:
            expanded = name
            status = (
                "detected_ambiguous_no_canonical_mapping"
                if entry.ambiguous
                else "detected_no_canonical_mapping"
            )
        return DesignatorResult(
            name_core=core,
            name_expanded=expanded,
            legal_designator_raw=raw_suffix,
            legal_designator_canonical=entry.canonical,
            legal_designator_status=status,
        )

    return DesignatorResult(name, name, None, None, "none_detected")
