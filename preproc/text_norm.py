"""Shared, deterministic text-normalization primitives for names and addresses.

Used identically by every train/test source (see ``preprocessing.py``):
Unicode cleanup, dominant-script detection, and the Latin transliteration
policy (Aksharamukha for scripts it supports, Unidecode as the deterministic
fallback for everything else). No step here ever calls the network.
"""

from __future__ import annotations

import unicodedata

import regex
from unidecode import unidecode

_CONTROL_OR_FORMAT_RE = regex.compile(r"[\p{Cf}\p{Cc}]")
_WHITESPACE_RE = regex.compile(r"[\p{Z}\s]+")
_AMPERSAND_RE = regex.compile(r"&")
_NON_SEMANTIC_RE = regex.compile(r"[^\p{L}\p{N}\p{M}\s]+")
# ^ keeps letters/digits/combining-marks (any script) and whitespace, strips
# everything else (punctuation, symbols, dashes, quotes, "+", etc.) without
# inserting separators between adjacent alphanumerics, so "3m" stays "3m".

# Scripts Aksharamukha transliterates reliably (Indic + a few neighbors it
# ships built-in rules for). Anything else falls back to Unidecode.
_AKSHARAMUKHA_SCRIPTS = {
    "Devanagari",
    "Bengali",
    "Gurmukhi",
    "Gujarati",
    "Oriya",
    "Tamil",
    "Telugu",
    "Kannada",
    "Malayalam",
    "Sinhala",
}

# One combined, single-pass pattern: each named group matches runs of one
# script so we can tally character counts in a single scan per string
# instead of one scan per candidate script.
_SCRIPT_GROUPS = [
    ("Latin", r"\p{Script=Latin}"),
    ("Devanagari", r"\p{Script=Devanagari}"),
    ("Bengali", r"\p{Script=Bengali}"),
    ("Gurmukhi", r"\p{Script=Gurmukhi}"),
    ("Gujarati", r"\p{Script=Gujarati}"),
    ("Oriya", r"\p{Script=Oriya}"),
    ("Tamil", r"\p{Script=Tamil}"),
    ("Telugu", r"\p{Script=Telugu}"),
    ("Kannada", r"\p{Script=Kannada}"),
    ("Malayalam", r"\p{Script=Malayalam}"),
    ("Sinhala", r"\p{Script=Sinhala}"),
    ("Han", r"\p{Script=Han}"),
    ("Hiragana", r"\p{Script=Hiragana}"),
    ("Katakana", r"\p{Script=Katakana}"),
    ("Hangul", r"\p{Script=Hangul}"),
    ("Arabic", r"\p{Script=Arabic}"),
    ("Hebrew", r"\p{Script=Hebrew}"),
    ("Cyrillic", r"\p{Script=Cyrillic}"),
    ("Greek", r"\p{Script=Greek}"),
    ("Thai", r"\p{Script=Thai}"),
    ("Armenian", r"\p{Script=Armenian}"),
    ("Georgian", r"\p{Script=Georgian}"),
]
_SCRIPT_RE = regex.compile(
    "|".join(f"(?P<{name}>{pattern}+)" for name, pattern in _SCRIPT_GROUPS)
)


def nfkc_clean(text: str | None) -> str:
    """NFKC-normalize, drop zero-width/control chars, collapse whitespace."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = _CONTROL_OR_FORMAT_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def ampersand_to_and(text: str) -> str:
    return _AMPERSAND_RE.sub("and", text)


def detect_script(text: str) -> str:
    """Return the dominant Unicode script name, or "Common" if no letters."""
    if not text:
        return "Common"
    counts: dict[str, int] = {}
    for m in _SCRIPT_RE.finditer(text):
        name = m.lastgroup
        counts[name] = counts.get(name, 0) + (m.end() - m.start())
    if not counts:
        return "Common"
    return max(counts.items(), key=lambda kv: kv[1])[0]


def to_latin(text: str, script: str) -> tuple[str, str]:
    """Transliterate ``text`` (of dominant script ``script``) to Latin.

    Returns (latin_text, method) where method is "identity", "aksharamukha",
    or "unidecode". Never raises; Aksharamukha failures fall back to
    Unidecode.
    """
    if not text:
        return "", "identity"
    if script == "Latin" or script == "Common":
        return unidecode(text), "unidecode"
    if script in _AKSHARAMUKHA_SCRIPTS:
        try:
            from aksharamukha import transliterate

            result = transliterate.process(script, "ISO", text)
            if result and result.strip():
                return result, "aksharamukha"
        except Exception:
            pass
    return unidecode(text), "unidecode"


def strip_non_semantic_punctuation(text: str) -> str:
    """Lowercase, drop non-semantic punctuation, collapse whitespace.

    Keeps alphanumeric tokens fused (e.g. "3m" stays "3m") because it only
    ever removes characters, never inserts separators between adjacent
    alphanumerics.
    """
    text = text.lower()
    text = _NON_SEMANTIC_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()
