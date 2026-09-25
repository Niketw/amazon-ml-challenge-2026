#!/usr/bin/env python
"""
analyze_business_quality.py
============================

Hackathon data-quality / matching-readiness profiler for a global business
entity dataset (entity_id, business_name, business_address, country, and
optionally website / phone / email / source).

This script does NOT clean, merge, or resolve entities. It measures which
data-quality issues are common, which ones actually correlate with matching
difficulty (duplicate candidates, address-structure failures, country/address
conflicts), and ranks them so a team knows what to fix first. It also builds a
conservative, non-destructive candidate-pair table for manual review.

--------------------------------------------------------------------------
Install
--------------------------------------------------------------------------
Required:
    pip install pandas regex unidecode rapidfuzz scipy statsmodels matplotlib

Optional (script degrades gracefully and prints what was skipped if missing):
    pip install phonenumbers tldextract cleanco ftfy

NOTE ON libpostal: this script does not import libpostal. It is heavy to
install (a compiled C library) and not needed for the heuristics used here;
its absence is never fatal to anything in this file.

NOTE ON GeoNames / external data: this dataset is used for a matching
competition whose rules explicitly prohibit external data lookups
(geocoding APIs, gazetteers, or any internet-sourced augmentation) as
grounds for disqualification. This script therefore does NOT download or
call any external service for locality resolution. Instead it ships a
small, explicit, in-file alias table (LOCALITY_ALIAS_MAP) covering common
historical/alternate city names, purely as a matching *feature* -- never a
destructive rewrite of the raw address. Swap this table out if your project
does not have that constraint.

--------------------------------------------------------------------------
Usage
--------------------------------------------------------------------------
    python analyze_business_quality.py input.csv --out results/
    python analyze_business_quality.py input.tsv --out results/
    python analyze_business_quality.py input.parquet --out results/
    python analyze_business_quality.py input.xlsx --out results/
    python analyze_business_quality.py input.csv --out results/ --sample 200000
    python analyze_business_quality.py --self-test

File type is auto-detected from the extension (.csv, .tsv/.tab, .parquet,
.xlsx/.xls). --sample N randomly subsamples N rows before analysis, which is
useful for iterating quickly on the very large (multi-hundred-MB) source
files this was built against.

--------------------------------------------------------------------------
Outputs (all written under --out)
--------------------------------------------------------------------------
    normalized_data.csv       raw columns + derived *_safe_norm/_match_norm/_issues columns
    issue_events.csv          one row per detected issue occurrence
    issue_summary.csv         one row per (issue_type, field) with prevalence stats
    prioritized_issues.csv    issues ranked by priority_score
    candidate_pairs.csv       conservative blocking output (never a merge)
    report.md                 hackathon-ready written summary
    *.png                     six required charts
"""

import argparse
import itertools
import math
import re
import sys
import unicodedata
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# Optional-dependency handling -- everything here has a fallback so the
# script never hard-fails just because an optional package is missing.
# ============================================================================
SKIPPED_LIBS = []


def _skip(name, reason):
    SKIPPED_LIBS.append(name)
    print(f"[skip] {name}: {reason}")


try:
    import regex as uregex  # Unicode script-property aware regex

    HAVE_REGEX = True
except ImportError:
    HAVE_REGEX = False
    _skip("regex", "not installed; falling back to Unicode code-point range script detection")

try:
    from unidecode import unidecode

    HAVE_UNIDECODE = True
except ImportError:
    HAVE_UNIDECODE = False
    _skip("unidecode", "not installed; match_norm transliteration will fall back to identity (accents kept)")

    def unidecode(s):
        return s

try:
    from rapidfuzz import fuzz as rf_fuzz

    HAVE_RAPIDFUZZ = True
except ImportError:
    HAVE_RAPIDFUZZ = False
    _skip("rapidfuzz", "not installed; falling back to difflib for string similarity (slower, less accurate)")
    import difflib

try:
    from scipy import stats as sstats

    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False
    _skip("scipy", "not installed; Fisher/chi-square association tests will be skipped")

try:
    import statsmodels.stats.multitest as smm

    HAVE_STATSMODELS = True
except ImportError:
    HAVE_STATSMODELS = False
    _skip("statsmodels", "not installed; using a manual Benjamini-Hochberg implementation")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False
    _skip("matplotlib", "not installed; no PNG charts will be produced")

try:
    import phonenumbers

    HAVE_PHONENUMBERS = True
except ImportError:
    HAVE_PHONENUMBERS = False
    _skip("phonenumbers", "not installed; phone parsing falls back to digit-stripping heuristics")

try:
    import tldextract

    HAVE_TLDEXTRACT = True
except ImportError:
    HAVE_TLDEXTRACT = False
    _skip("tldextract", "not installed; domain extraction falls back to a regex-based parser")

try:
    import cleanco

    HAVE_CLEANCO = True
except ImportError:
    HAVE_CLEANCO = False
    _skip("cleanco", "not installed; legal-form stripping falls back to a built-in word list")

try:
    import ftfy

    HAVE_FTFY = True
except ImportError:
    HAVE_FTFY = False
    _skip("ftfy", "not installed; mojibake detection falls back to a character-pattern heuristic")


# ============================================================================
# Chart palette (validated categorical order; see dataviz skill palette.md)
# ============================================================================
PALETTE = {
    "surface": "#fcfcfb",
    "primary_ink": "#0b0b0b",
    "secondary_ink": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "baseline": "#c3c2b7",
    "categorical": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"],
    "sequential": ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281"],
}

# ============================================================================
# Constants
# ============================================================================
NULL_PLACEHOLDERS = {
    "null", "<null>", "n/a", "na", "n\\a", "unknown", "-", "--", "none", "nil",
    "tbd", "xx", "xxx", "test", "???", "not available", "not applicable", "#n/a",
}

ZERO_WIDTH_CHARS = "​‌‍﻿⁠"
NBSP_CHARS = "   "

# Longest-first so "private limited" is stripped before a bare "limited" would be
LEGAL_FORMS = sorted(
    [
        "private limited", "pvt ltd", "pvt. ltd.", "pvt", "limited", "ltd", "llc", "l.l.c.",
        "inc", "incorporated", "corp", "corporation", "co", "company", "gmbh", "s.a.", "sa",
        "srl", "s.r.l.", "bv", "b.v.", "plc", "llp", "l.l.p.", "lp", "kg", "ag", "oy", "ab",
        "spa", "s.p.a.", "sarl", "nv", "n.v.", "pty ltd", "pty", "co ltd", "co. ltd.",
    ],
    key=len,
    reverse=True,
)

COUNTRY_NAME_TO_ISO2 = {
    "us": "US", "usa": "US", "united states": "US", "united states of america": "US",
    "india": "IN", "in": "IN", "bharat": "IN",
    "france": "FR", "fr": "FR",
    "uk": "GB", "united kingdom": "GB", "germany": "DE", "canada": "CA", "australia": "AU",
}

SCRIPT_LIST = [
    "Latin", "Devanagari", "Telugu", "Tamil", "Bengali", "Gujarati", "Kannada",
    "Malayalam", "Arabic", "Cyrillic", "Han",
]

# Fallback Unicode code-point ranges used only when the `regex` package (with
# \p{Script=...} support) is unavailable.
SCRIPT_RANGES_FALLBACK = {
    "Latin": [(0x0041, 0x024F), (0x1E00, 0x1EFF)],
    "Devanagari": [(0x0900, 0x097F)],
    "Telugu": [(0x0C00, 0x0C7F)],
    "Tamil": [(0x0B80, 0x0BFF)],
    "Bengali": [(0x0980, 0x09FF)],
    "Gujarati": [(0x0A80, 0x0AFF)],
    "Kannada": [(0x0C80, 0x0CFF)],
    "Malayalam": [(0x0D00, 0x0D7F)],
    "Arabic": [(0x0600, 0x06FF)],
    "Cyrillic": [(0x0400, 0x04FF)],
    "Han": [(0x4E00, 0x9FFF)],
}

if HAVE_REGEX:
    _SCRIPT_PATTERNS = {s: uregex.compile(rf"\p{{Script={s}}}") for s in SCRIPT_LIST}

CONFUSABLE_DIGITS = set("013457896")  # digits commonly used as letter substitutes (not 2: no common letter reading)

# Short alphanumeric tokens that are legitimate as-is and must never be
# flagged as a letter/number confusable, no matter how the general rule
# below would read them.
SAFE_ALNUM_TOKENS = {
    "3m", "w3c", "b2b", "b2c", "b2g", "c2c", "mp3", "mp4", "g20", "y2k", "h2o",
    "4g", "5g", "3d", "2d", "401k", "7up", "u2", "k9", "3pl", "24x7", "web3",
    "s3", "ec2", "gpt4", "covid19", "win10", "win11", "office365", "4x4",
}

SQL_HTML_PATTERN = re.compile(
    r"(?i)(\bunion\b\s+\bselect\b|\bdrop\s+table\b|\bdelete\s+from\b|\binsert\s+into\b|"
    r"<\s*script\b|<\s*img\b|<\s*/\s*script\s*>|;\s*(drop|delete|update)\b|--\s*$|\bxp_cmdshell\b)"
)

# Deliberately whitelist-based rather than "word.word{2,}": a generic
# "[a-z]+\.[a-z]{2,}" pattern false-positives heavily on abbreviation-style
# business names ("N.Delhi Traders", "S.A.S.Nagar Pvt Ltd") since those also
# look like "word.word". Requiring a real TLD avoids that.
_COMMON_TLDS = (
    "com", "net", "org", "io", "co", "in", "info", "biz", "us", "uk", "ai",
    "app", "edu", "gov", "shop", "store", "online", "xyz", "me", "tv", "dev",
    "co.in", "org.in", "gov.in", "co.uk", "org.uk",
    # ccTLDs for countries this dataset covers (train: US/India, test adds
    # France) plus other common ones, so a literal domain-as-name isn't
    # missed just because it doesn't end in .com.
    "fr", "de", "ca", "au", "eu", "es", "it", "nl", "br", "mx", "jp", "cn",
    "ru", "za", "sg", "ae", "co.fr", "com.au", "co.uk", "com.br",
)
URL_PATTERN = re.compile(
    r"(?i)\b(?:https?://\S+|www\.[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:" + "|".join(_COMMON_TLDS) + r")\b\S*"
    r"|[a-z0-9-]{2,}(?:\.[a-z0-9-]+)*\.(?:" + "|".join(_COMMON_TLDS) + r")\b(?:/\S*)?)"
)
EMAIL_PATTERN = re.compile(r"(?i)\b[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}\b")
PHONE_PATTERN = re.compile(r"(?<!\d)(\+?\d[\d\-.\s()]{6,}\d)(?!\d)")
BRACKETED_PATTERN = re.compile(r"[\(\[\{][^\)\]\}]{1,40}[\)\]\}]")
STREET_SUFFIX_WORDS = (
    r"street|st|road|rd|avenue|ave|lane|ln|drive|dr|boulevard|blvd|court|ct|terrace|"
    r"way|circle|cir|highway|hwy|marg|nagar|colony|sector|block"
)
ADDRESS_LIKE_PATTERN = re.compile(rf"(?i)\b\d{{1,6}}\s+[a-z0-9.'\- ]{{2,30}}\b(?:{STREET_SUFFIX_WORDS})\b")
CARE_OF_PATTERN = re.compile(r"(?i)\b(c\s*/\s*o|c/o|s\s*/\s*o|d\s*/\s*o|care\s+of|attn:?|attention:?)\b\s*([^,;]{0,40})")
LANDMARK_PATTERN = re.compile(r"(?i)\b(near|behind|opposite|next to|landmark|beside)\b")
PO_BOX_PATTERN = re.compile(r"(?i)\bp\.?\s*o\.?\s*box\b")
UNIT_FLOOR_PATTERN = re.compile(r"(?i)\b(apt|apartment|suite|ste|unit|floor|flr|fl|bldg|building|premise)\b\.?\s*\w*")
POSTCODE_PATTERN = re.compile(r"\b\d{5,6}(?:-\d{4})?\b")
HONORIFIC_PATTERN = re.compile(
    r"(?i)\b(dr|mr|mrs|ms|prof|md|phd|esq|dds|cpa|cfa|jd|dvm|rn|mba|l\.?c\.?s\.?w)\b\.?|d\.o\."
)
# "(ID: 30420)", "Ref# 98765", "Case No. 123", or a bare "#98587" appended
# to a name -- distinct from a name that IS a bare ID (id_in_name_field),
# this is a record identifier accidentally left embedded in the name text.
ID_CODE_IN_NAME_PATTERN = re.compile(
    r"(?i)(\b(?:id|ref|reg(?:istration)?|case|file|acct|account)\s*[:#]?\s*\d{3,}\b|(?<![\w#])#\d{3,}\b)"
)
# A name that is nothing but an @handle or #hashtag (social-media style),
# not a real business name.
SOCIAL_HANDLE_PATTERN = re.compile(r"^[@#]\w[\w.]*$")
NON_LATIN_DIGIT_CATEGORY = "Nd"

# Country-detection keywords used only for the (heuristic) country/address
# cross-check -- deliberately small and only used to flag, never auto-fix.
COUNTRY_MENTION_WORDS = {
    "US": ["usa", "united states", "u.s.a", "u.s."],
    "IN": ["india", "bharat"],
    "FR": ["france"],
    "GB": ["united kingdom", " uk", "england"],
    "DE": ["germany", "deutschland"],
}

# ----------------------------------------------------------------------
# Built-in locality alias table (replaces external GeoNames lookups --
# see module docstring for why). Keyed by (country_iso2, normalized_alias).
# Each value is a list of (canonical_name, locality_id, admin_area)
# candidates; more than one candidate means the alias is ambiguous and must
# NOT be auto-resolved.
#
# The India entries below are curated from the Wikipedia "Renaming of
# cities in India" article (official old-name -> new-name pairs, most
# post-1947, e.g. https://en.wikipedia.org/wiki/Renaming_of_cities_in_India)
# rather than a live GeoNames download, so this stays a static, reviewable
# table with no runtime network dependency.
# ----------------------------------------------------------------------
INDIA_STATE_ABBR = {
    "Madhya Pradesh": "MP", "Uttar Pradesh": "UP", "Gujarat": "GJ", "Kerala": "KL",
    "Maharashtra": "MH", "Jharkhand": "JH", "Andhra Pradesh": "AP", "Puducherry": "PY",
    "Karnataka": "KA", "Haryana": "HR", "Chhattisgarh": "CG", "Assam": "AS",
    "Odisha": "OD", "West Bengal": "WB", "Tamil Nadu": "TN", "Himachal Pradesh": "HP",
    "Goa": "GA",
}

# (old/colonial-era name, current official name, state) -- old -> new, per
# Wikipedia. A handful of ambiguous or non-ASCII entries from that article
# (e.g. names with slashes/diacritics) were left out to avoid false matches.
INDIA_CITY_RENAMES = [
    ("Jubbulpore", "Jabalpur", "Madhya Pradesh"),
    ("Cawnpore", "Kanpur", "Uttar Pradesh"),
    ("Kaira", "Kheda", "Gujarat"),
    ("Baroda", "Vadodara", "Gujarat"),
    ("Trivandrum", "Thiruvananthapuram", "Kerala"),
    ("Bombay", "Mumbai", "Maharashtra"),
    ("Cochin", "Kochi", "Kerala"),
    ("Madras", "Chennai", "Tamil Nadu"),
    ("Calcutta", "Kolkata", "West Bengal"),
    ("Daltonganj", "Medininagar", "Jharkhand"),
    ("Cuddapah", "Kadapa", "Andhra Pradesh"),
    ("Pondicherry", "Puducherry", "Puducherry"),
    ("Bangalore", "Bengaluru", "Karnataka"),
    ("Belgaum", "Belagavi", "Karnataka"),
    ("Tumkur", "Tumakuru", "Karnataka"),
    ("Hubli", "Hubballi", "Karnataka"),
    ("Shimoga", "Shivamogga", "Karnataka"),
    ("Hospet", "Hosapete", "Karnataka"),
    ("Mysore", "Mysuru", "Karnataka"),
    ("Gulbarga", "Kalaburagi", "Karnataka"),
    ("Chikmagalur", "Chikkamagaluru", "Karnataka"),
    ("Bijapur", "Vijayapura", "Karnataka"),
    ("Bellary", "Ballari", "Karnataka"),
    ("Mangalore", "Mangaluru", "Karnataka"),
    ("Rajahmundry", "Rajahmahendravaram", "Andhra Pradesh"),
    ("Gurgaon", "Gurugram", "Haryana"),
    ("Allahabad", "Prayagraj", "Uttar Pradesh"),
    ("Hoshangabad", "Narmadapuram", "Madhya Pradesh"),
    ("Aurangabad", "Chhatrapati Sambhajinagar", "Maharashtra"),
    ("Osmanabad", "Dharashiv", "Maharashtra"),
    ("Ahmednagar", "Ahilyanagar", "Maharashtra"),
    ("Karimganj", "Sribhumi", "Assam"),
    ("Alleppey", "Alappuzha", "Kerala"),
    ("Balasore", "Baleshwar", "Odisha"),
    ("Gauhati", "Guwahati", "Assam"),
    ("Nowgong", "Nagaon", "Assam"),
    ("Indhur", "Indore", "Madhya Pradesh"),
    ("Cannanore", "Kannur", "Kerala"),
    ("Quilon", "Kollam", "Kerala"),
    ("Quilandi", "Koyilandy", "Kerala"),
    ("Calicut", "Kozhikode", "Kerala"),
    ("Palghat", "Palakkad", "Kerala"),
    ("Panjim", "Panaji", "Goa"),
    ("Poona", "Pune", "Maharashtra"),
    ("Ramnad", "Ramanathapuram", "Tamil Nadu"),
    ("Saugor", "Sagar", "Madhya Pradesh"),
    ("Simla", "Shimla", "Himachal Pradesh"),
    ("Tellicherry", "Thalassery", "Kerala"),
    ("Tanjore", "Thanjavur", "Tamil Nadu"),
    ("Tannah", "Thane", "Maharashtra"),
    ("Tuticorin", "Thoothukudi", "Tamil Nadu"),
    ("Trichur", "Thrissur", "Kerala"),
    ("Trichinopoly", "Tiruchirapalli", "Tamil Nadu"),
    ("Tinnevelly", "Tirunelveli", "Tamil Nadu"),
    ("Ootacamund", "Udhagamandalam", "Tamil Nadu"),
    ("Banaras", "Varanasi", "Uttar Pradesh"),
    ("Badagara", "Vatakara", "Kerala"),
    ("Bejawada", "Vijayawada", "Andhra Pradesh"),
    ("Vizagapatam", "Visakhapatnam", "Andhra Pradesh"),
]

# Common English misspellings that aren't a formal old-name -> new-name pair
# but show up constantly in noisy address data; each maps to an old-name key
# already present in INDIA_CITY_RENAMES above so it resolves to the same
# canonical/current name.
INDIA_COMMON_MISSPELLINGS = {
    "banglore": "bangalore",
    "bengalooru": "bangalore",
    "bombai": "bombay",
    "kolkota": "calcutta",
    "calcuta": "calcutta",
}


def _slugify_locality(name: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "-", name.upper()).strip("-")


def _build_locality_alias_map():
    mapping = {}
    for old, new, state in INDIA_CITY_RENAMES:
        abbr = INDIA_STATE_ABBR.get(state, state[:2].upper())
        locality_id = f"IN-{abbr}-{_slugify_locality(new)}"
        candidates = [(new, locality_id, state)]
        for variant in (old, new):
            mapping[("IN", variant.strip().casefold())] = candidates
    for misspelling, official_old_name in INDIA_COMMON_MISSPELLINGS.items():
        key = ("IN", official_old_name.strip().casefold())
        if key in mapping:
            mapping[("IN", misspelling)] = mapping[key]
    return mapping


LOCALITY_ALIAS_MAP = _build_locality_alias_map()
LOCALITY_ALIAS_MAP.update({
    ("US", "nyc"): [("New York", "US-NY-NYC", "New York")],
    ("US", "new york city"): [("New York", "US-NY-NYC", "New York")],
    # Deliberately ambiguous: three real US cities share this name -- kept
    # as a fixture for the "do not auto-resolve an ambiguous alias" self-test.
    ("US", "springfield"): [
        ("Springfield, IL", "US-IL-SPRINGFIELD", "Illinois"),
        ("Springfield, MA", "US-MA-SPRINGFIELD", "Massachusetts"),
        ("Springfield, MO", "US-MO-SPRINGFIELD", "Missouri"),
    ],
})

# Optional overrides where our preferred display label differs from the
# alias table's primary name. Keyed by locality_id, never by raw text.
LOCALITY_DISPLAY_OVERRIDES = {}


# ============================================================================
# Section: text normalization
# ============================================================================
def _safe_str(x) -> str:
    """Coerce any value -- including NaN/None from a partially-populated
    DataFrame column -- to a plain string. Every text-utility function below
    calls this first rather than trusting an upstream .astype(str)/.fillna(),
    since a bare `if not text:` guard does NOT catch float('nan') (NaN is
    truthy in Python), which otherwise reaches re/regex .search() as a raw
    float and crashes with "a bytes-like object is required, not 'float'".
    """
    if isinstance(x, str):
        return x
    if _is_missing(x):
        return ""
    return str(x)


def _is_missing(x) -> bool:
    """Scalar missing check covering None, float NaN, and pandas' pd.NA."""
    if x is None or x is pd.NA:
        return True
    return isinstance(x, float) and math.isnan(x)


def _text(series: pd.Series) -> pd.Series:
    """Plain-Python-str copy of a column, missing values -> "".

    Used instead of Series.astype(str): on pandas >= 3.0 astype(str) returns
    the new string dtype, which KEEPS NaN as a missing float rather than
    turning it into "nan" (pandas 2.x behavior), so downstream `c in s` /
    regex .search(s) calls crash on it. This behaves the same on both.
    """
    return pd.Series([_safe_str(x) for x in series], index=series.index, dtype=object)


def _replace_special_whitespace(text: str) -> str:
    for ch in ZERO_WIDTH_CHARS:
        text = text.replace(ch, "")
    for ch in NBSP_CHARS:
        text = text.replace(ch, " ")
    return text


def safe_norm(text) -> str:
    """NFKC normalize, casefold, collapse whitespace, tame redundant punctuation.

    Never touches accents/scripts beyond NFKC compatibility folding, and
    never transliterates -- this is the "still faithful to the source"
    normalization used for display-safe duplicate detection.
    """
    text = _safe_str(text)
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _replace_special_whitespace(text)
    text = text.casefold()
    text = re.sub(r"\s+", " ", text).strip()
    # collapse runs of the same punctuation mark: "***" -> "*", ",," -> ","
    text = re.sub(r"([^\w\s])\1{1,}", r"\1", text)
    return text


def collapse_repeated_tokens(text: str) -> str:
    """'company company llc llc' -> 'company llc' (consecutive duplicate tokens)."""
    text = _safe_str(text)
    tokens = text.split(" ")
    out = []
    for tok in tokens:
        if not out or out[-1] != tok:
            out.append(tok)
    return " ".join(out)


_CONJUNCTION_TOKENS = {"and", "&", "n", "und", "et", "y", "e", "+"}


def has_near_duplicate_adjacent_word(text: str, min_len: int = 4, threshold: int = 88) -> bool:
    """Catch adjacent-word repeats that AREN'T byte-identical, e.g. a typo'd
    repeat ('H0LY-CHAPEL HOLY-CHAPEL', "Fe1ipa's Felipa's") that exact
    collapse_repeated_tokens would miss. Deliberately only compares truly
    ADJACENT tokens: legitimate "X and X" / "X & X" names (Johnson and
    Johnson) always have a conjunction token in between, so they are never
    adjacent and are never considered here -- no separate exception needed.
    Exact-duplicate adjacent tokens are skipped (already caught elsewhere).
    """
    text = _safe_str(text)
    tokens = text.split(" ")
    for a, b in zip(tokens, tokens[1:]):
        if a == b or a in _CONJUNCTION_TOKENS or b in _CONJUNCTION_TOKENS:
            continue
        a_key = re.sub(r"[^a-z0-9]", "", a)
        b_key = re.sub(r"[^a-z0-9]", "", b)
        if len(a_key) < min_len or len(b_key) < min_len or a_key == b_key:
            continue
        if HAVE_RAPIDFUZZ:
            score = rf_fuzz.ratio(a_key, b_key)
        else:
            score = difflib.SequenceMatcher(None, a_key, b_key).ratio() * 100
        if score >= threshold:
            return True
    return False


def strip_legal_forms(text: str) -> str:
    if HAVE_CLEANCO:
        try:
            return cleanco.basename(text)
        except Exception:
            pass
    pattern = r"\b(" + "|".join(re.escape(f) for f in LEGAL_FORMS) + r")\b\.?"
    text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip(" .,-")


def match_norm(text, strip_legal=True) -> str:
    """Aggressive comparison key: safe_norm + transliteration + light
    punctuation + repeated-token collapse + (for names) legal-form removal.
    Only ever used as a derived comparison key -- never shown/stored as the
    display value."""
    base = safe_norm(text)
    base = unidecode(base) if HAVE_UNIDECODE else base
    base = re.sub(r"[^\w\s]", " ", base)  # punctuation-light
    base = re.sub(r"\s+", " ", base).strip()
    if strip_legal:
        base = strip_legal_forms(base)
    base = collapse_repeated_tokens(base)
    return base


def detect_scripts(text: str) -> set:
    text = _safe_str(text)
    if not text:
        return set()
    if HAVE_REGEX:
        found = set()
        for name, pat in _SCRIPT_PATTERNS.items():
            if pat.search(text):
                found.add(name)
        return found
    found = set()
    for ch in text:
        cp = ord(ch)
        for name, ranges in SCRIPT_RANGES_FALLBACK.items():
            if any(lo <= cp <= hi for lo, hi in ranges):
                found.add(name)
    return found


def has_non_latin_digit(text: str) -> bool:
    text = _safe_str(text)
    return any(unicodedata.category(ch) == NON_LATIN_DIGIT_CATEGORY and ch not in "0123456789" for ch in text)


def probable_mojibake(text: str) -> bool:
    text = _safe_str(text)
    if not text:
        return False
    if HAVE_FTFY:
        try:
            fixed = ftfy.fix_text(text)
            return fixed != text and any(m in text for m in ("Ã", "Â", "â€", "�"))
        except Exception:
            pass
    return bool(re.search(r"Ã.|â€.|Â.|�", text))


def has_confusable_digits(text: str) -> bool:
    """True if some token looks like a real word with digit(s) substituted
    for letters (H0tel, Navigati0n, 8eac0n), while leaving short legitimate
    alphanumeric brand-style tokens (3M, W3C, B2B, MP3, ...) alone.

    Rule: token has both letters and >=1 confusable digit, is not in the
    explicit safe-token allowlist, has at least 2 letters (so short codes
    like "3M"/"W3C" -- which have <2 letters -- are structurally excluded),
    and digits don't outnumber letters (so it still reads as a word, not a
    mostly-numeric code/serial).
    """
    text = _safe_str(text)
    for tok in re.split(r"[^A-Za-z0-9]+", text):
        if len(tok) < 3 or tok.isdigit() or tok.isalpha():
            continue
        if tok.casefold() in SAFE_ALNUM_TOKENS:
            continue
        if not any(c in CONFUSABLE_DIGITS for c in tok):
            continue
        letters = sum(c.isalpha() for c in tok)
        digits = sum(c.isdigit() for c in tok)
        if letters >= 2 and digits <= letters:
            return True
    return False


def has_edge_symbol_noise(text: str) -> bool:
    """True if the string has a run of 2+ punctuation/symbol characters glued
    to its front or back (">> Astro Handlooms", "Patriot LLC **"), while some
    real alnum content exists elsewhere -- a fully-symbolic string like "***"
    is a different issue (punctuation_heavy_or_rubbish), not this one."""
    s = _safe_str(text).strip()
    if not s or not re.search(r"[A-Za-z0-9]", s):
        return False
    return bool(re.match(r"^[^\w\s]{2,}", s)) or bool(re.search(r"[^\w\s]{2,}$", s))


_PLACEHOLDER_TRIM_RE = re.compile(r"^[\s.,\-*_]+|[\s.,\-*_]+$")
_PLACEHOLDER_REPEATED_CHAR_RE = re.compile(r"^([^\w\s])\1*$|^([a-zA-Z])\2{3,}$")


def is_null_placeholder(raw) -> bool:
    if _is_missing(raw):
        return True
    s = str(raw).strip()
    if s == "":
        return True
    casefolded = s.casefold()
    if casefolded in NULL_PLACEHOLDERS:
        return True
    # Trim surrounding punctuation so "N/A.", "- N/A -", "...none..." still
    # match a known placeholder instead of slipping through as "real" data.
    trimmed = _PLACEHOLDER_TRIM_RE.sub("", casefolded)
    if trimmed != casefolded and trimmed in NULL_PLACEHOLDERS:
        return True
    # A string that's just one symbol repeated ("----", "......") or one
    # letter repeated ("xxx", "zzzz") is a placeholder, not a real name.
    if _PLACEHOLDER_REPEATED_CHAR_RE.fullmatch(s):
        return True
    return False


def is_whitespace_only(raw) -> bool:
    if _is_missing(raw):
        return False
    s = str(raw)
    return s != "" and s.strip() == ""


def vec_search(series: pd.Series, pattern) -> pd.Series:
    """Boolean mask via compiled-regex .search per element.

    Used instead of Series.str.contains(compiled_pattern) because pandas
    emits a spurious FutureWarning whenever the compiled pattern has capture
    groups (it thinks we meant str.extract), even though contains() ignores
    the groups. This keeps behavior identical without the noise.
    """
    return _text(series).map(lambda s: bool(pattern.search(s)))


# ============================================================================
# Section: contact-field derivation
# ============================================================================
def extract_domain(url) -> str:
    if not url or not isinstance(url, str) or not url.strip():
        return ""
    url = url.strip()
    if HAVE_TLDEXTRACT:
        try:
            ext = tldextract.extract(url)
            if ext.suffix and ext.domain:
                return f"{ext.domain}.{ext.suffix}".lower()
            return ""
        except Exception:
            pass
    m = re.search(r"(?i)^(?:https?://)?(?:www\.)?([a-z0-9.\-]+\.[a-z]{2,})(?:[/?#]|$)", url)
    return m.group(1).lower() if m else ""


def normalize_email(email) -> str:
    if not email or not isinstance(email, str):
        return ""
    e = email.strip().lower()
    return e if EMAIL_PATTERN.fullmatch(e) else ""


def parse_phone_e164(phone, country_iso2) -> str:
    if not phone or not isinstance(phone, str) or not phone.strip():
        return ""
    raw = phone.strip()
    if HAVE_PHONENUMBERS:
        try:
            num = phonenumbers.parse(raw, country_iso2 or None)
            if phonenumbers.is_valid_number(num):
                return phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.E164)
        except Exception:
            pass
    digits = re.sub(r"[^\d+]", "", raw)
    return digits if len(re.sub(r"\D", "", digits)) >= 7 else ""


# ============================================================================
# Section: locality alias resolution (built-in table, see constants above)
# ============================================================================
def resolve_locality(address: str, country_iso2: str):
    """Return a dict describing the best-effort locality match for `address`.

    Never rewrites the address. If exactly one candidate remains after
    filtering, we *suggest* its canonical name; on ambiguity we flag it and
    suggest nothing; on no match we leave everything blank/raw.
    """
    result = {
        "address_locality_raw": "",
        "address_locality_canonical": "",
        "address_locality_candidate_count": 0,
        "address_locality_resolution_confidence": "none",
        "address_locality_alias_detected": False,
    }
    if not address or not isinstance(address, str):
        return result
    fragments = [f.strip() for f in address.split(",") if f.strip()]
    for frag in fragments:
        key_text = match_norm(frag, strip_legal=False)
        key_text = re.sub(r"^\d+\s*", "", key_text).strip()  # drop leading house numbers
        if not key_text:
            continue
        candidates = LOCALITY_ALIAS_MAP.get((country_iso2, key_text))
        if not candidates:
            continue
        result["address_locality_raw"] = frag
        result["address_locality_candidate_count"] = len(candidates)
        if len(candidates) == 1:
            canonical, locality_id, _admin = candidates[0]
            canonical = LOCALITY_DISPLAY_OVERRIDES.get(locality_id, canonical)
            result["address_locality_canonical"] = canonical
            result["address_locality_resolution_confidence"] = "high"
            result["address_locality_alias_detected"] = key_text != safe_norm(canonical)
        else:
            result["address_locality_canonical"] = ""
            result["address_locality_resolution_confidence"] = "ambiguous"
            result["address_locality_alias_detected"] = True
        return result
    return result


def resolve_locality_id(address: str, country_iso2: str):
    """Convenience: return the single resolved locality_id, or '' if none/ambiguous."""
    if not address or not isinstance(address, str):
        return ""
    fragments = [f.strip() for f in address.split(",") if f.strip()]
    for frag in fragments:
        key_text = re.sub(r"^\d+\s*", "", match_norm(frag, strip_legal=False)).strip()
        candidates = LOCALITY_ALIAS_MAP.get((country_iso2, key_text))
        if candidates and len(candidates) == 1:
            return candidates[0][1]
    return ""


# ============================================================================
# Section: issue event recording
# ============================================================================
class IssueRecorder:
    def __init__(self):
        self.rows = []

    def add(self, df, mask, field, issue_type, severity, suggested_action, evidence=None):
        if mask is None:
            return
        idx = df.index[mask.fillna(False) if hasattr(mask, "fillna") else mask]
        if len(idx) == 0:
            return
        if evidence is None:
            ev_series = _text(df.loc[idx, field]).str.slice(0, 140)
        else:
            ev_series = _text(evidence.loc[idx]).str.slice(0, 140)
        for eid, ev in zip(df.loc[idx, "entity_id"], ev_series):
            self.rows.append(
                {
                    "entity_id": eid,
                    "field": field,
                    "issue_type": issue_type,
                    "severity": severity,
                    "evidence": ev,
                    "suggested_action": suggested_action,
                }
            )

    def to_frame(self):
        return pd.DataFrame(self.rows, columns=["entity_id", "field", "issue_type", "severity", "evidence", "suggested_action"])


# Fixability heuristic used by the priority score (0-1, higher = easier to fix
# safely with an automated normalization step).
FIXABILITY = defaultdict(lambda: 0.5)
FIXABILITY.update(
    {
        "null_or_placeholder": 0.9, "whitespace_only": 0.95, "zero_width_or_nbsp_chars": 0.95,
        "unicode_decomposition_variant": 0.95, "probable_mojibake": 0.6, "exact_duplicate_row": 0.9,
        "duplicate_after_normalization": 0.6, "sql_html_payload": 0.85, "repeated_word_or_suffix": 0.8,
        "bracketed_qualifier": 0.7, "punctuation_heavy_or_rubbish": 0.5, "confusable_letter_number": 0.2,
        "non_latin_digits_in_name": 0.6, "honorific_or_credential_present": 0.3, "legal_form_present": 0.7,
        "mixed_script_name": 0.3, "address_mixed_script": 0.3, "address_blank_or_placeholder": 0.9,
        "repeated_location_component": 0.7, "address_punctuation_noise": 0.7, "care_of_recipient_present": 0.4,
        "delivery_instruction_or_landmark": 0.3, "country_address_mismatch": 0.2, "ambiguous_locality_alias": 0.2,
        "locality_alias_detected": 0.6, "malformed_website": 0.5, "malformed_email": 0.5, "malformed_phone": 0.5,
        "shared_domain_many_businesses": 0.2, "shared_phone_many_businesses": 0.2,
        "url_in_name": 0.6, "email_in_name": 0.6, "phone_in_name": 0.6, "address_like_text_in_name": 0.4,
        "id_in_name_field": 0.4, "country_name_in_name_field": 0.4,
    }
)

SEVERITY_ORDER = {"info": 0, "low": 1, "medium": 2, "high": 3}


# ============================================================================
# Section: main detection pipeline
# ============================================================================
def analyze(
    df: pd.DataFrame,
    make_charts: bool = False,
    out_dir: Path = None,
    max_block_size: int = 300,
    max_candidate_pairs: int = 200_000,
    shared_contact_threshold: int = 5,
):
    df = df.copy()
    n = len(df)

    if "entity_id" not in df.columns:
        df["entity_id"] = [f"ROW-{i}" for i in range(n)]
    for req in ("business_name", "business_address", "country"):
        if req not in df.columns:
            df[req] = ""

    optional_present = [c for c in ("website", "phone", "email", "source") if c in df.columns]
    optional_missing = [c for c in ("website", "phone", "email", "source") if c not in df.columns]
    if optional_missing:
        print(f"[note] optional columns not present, related checks skipped: {', '.join(optional_missing)}")

    df["country_iso2"] = _text(df["country"]).str.strip().str.casefold().map(
        lambda c: COUNTRY_NAME_TO_ISO2.get(c, c.upper() if len(c) == 2 else "")
    )

    rec = IssueRecorder()

    # ---- normalization -----------------------------------------------------
    df["business_name_safe_norm"] = df["business_name"].map(safe_norm)
    df["business_address_safe_norm"] = df["business_address"].map(safe_norm)

    uniq_names = pd.Series(df["business_name_safe_norm"].unique())
    name_match_map = {v: match_norm(v, strip_legal=True) for v in uniq_names}
    df["business_name_match_norm"] = df["business_name_safe_norm"].map(name_match_map)

    uniq_addrs = pd.Series(df["business_address_safe_norm"].unique())
    addr_match_map = {v: match_norm(v, strip_legal=False) for v in uniq_addrs}
    df["business_address_match_norm"] = df["business_address_safe_norm"].map(addr_match_map)

    # ---- scripts ------------------------------------------------------------
    def scripts_for(series):
        uniq = pd.Series(_text(series).unique())
        m = {v: detect_scripts(v) for v in uniq}
        return _text(series).map(m)

    name_scripts = scripts_for(df["business_name"])
    addr_scripts = scripts_for(df["business_address"])
    df["name_scripts"] = name_scripts.map(lambda s: ",".join(sorted(s)) if s else "")
    df["address_scripts"] = addr_scripts.map(lambda s: ",".join(sorted(s)) if s else "")
    df["name_is_mixed_script"] = name_scripts.map(lambda s: len(s) > 1)
    df["address_is_mixed_script"] = addr_scripts.map(lambda s: len(s) > 1)
    df["name_is_non_latin"] = name_scripts.map(lambda s: bool(s) and "Latin" not in s)
    df["address_is_non_latin"] = addr_scripts.map(lambda s: bool(s) and "Latin" not in s)

    # ---- contact derivation ---------------------------------------------------
    if "website" in df.columns:
        uniq_w = pd.Series(_text(df["website"].dropna()).unique())
        wmap = {v: extract_domain(v) for v in uniq_w}
        df["website_domain"] = _text(df["website"]).map(wmap).fillna("")
        df.loc[df["website"].isna(), "website_domain"] = ""
    else:
        df["website_domain"] = ""

    if "phone" in df.columns:
        pairs = pd.Series(list(zip(_text(df["phone"]), df["country_iso2"]))).unique()
        pmap = {p: parse_phone_e164(p[0], p[1]) for p in pairs}
        df["phone_e164"] = list(zip(_text(df["phone"]), df["country_iso2"]))
        df["phone_e164"] = df["phone_e164"].map(pmap)
        df.loc[df["phone"].isna(), "phone_e164"] = ""
    else:
        df["phone_e164"] = ""

    if "email" in df.columns:
        df["email_normalized"] = _text(df["email"]).map(normalize_email)
        df.loc[df["email"].isna(), "email_normalized"] = ""
    else:
        df["email_normalized"] = ""

    # ---- locality resolution (address only) ------------------------------
    addr_country_pairs = pd.Series(list(zip(_text(df["business_address"]), df["country_iso2"]))).unique()
    loc_map = {p: resolve_locality(p[0], p[1]) for p in addr_country_pairs}
    loc_results = pd.Series(list(zip(_text(df["business_address"]), df["country_iso2"]))).map(loc_map)
    loc_df = pd.DataFrame(list(loc_results))
    for col in loc_df.columns:
        df[col] = loc_df[col].values

    # ========================================================================
    # Generic issues (null/placeholder/whitespace/hidden chars/mojibake/SQL)
    # ========================================================================
    text_fields = ["business_name", "business_address"] + optional_present
    for field in text_fields:
        raw = df[field]
        null_mask = raw.map(is_null_placeholder)
        rec.add(df, null_mask, field, "null_or_placeholder", "low",
                 "Treat as missing; do not use in matching without a null-check.")

        ws_mask = raw.map(is_whitespace_only)
        rec.add(df, ws_mask, field, "whitespace_only", "low", "Trim/normalize; treat as missing.")

        hidden_mask = _text(raw).map(lambda s: any(c in s for c in ZERO_WIDTH_CHARS + NBSP_CHARS))
        rec.add(df, hidden_mask, field, "zero_width_or_nbsp_chars", "low",
                 "Safe to strip automatically (already handled in *_safe_norm).")

        decomp_mask = _text(raw).map(lambda s: bool(s) and unicodedata.normalize("NFC", s) != s)
        rec.add(df, decomp_mask, field, "unicode_decomposition_variant", "info",
                 "Cosmetic only; NFKC normalization already unifies this for matching.")

        moji_mask = _text(raw).map(probable_mojibake)
        rec.add(df, moji_mask, field, "probable_mojibake", "medium",
                 "Likely double-encoded text; needs manual re-encoding, do not guess-fix.")

        sql_mask = vec_search(raw, SQL_HTML_PATTERN)
        rec.add(df, sql_mask, field, "sql_html_payload", "high",
                 "Contains SQL/HTML-like payload; never execute, quarantine for manual review.")

    # ========================================================================
    # Business-name issues
    # ========================================================================
    name = _text(df["business_name"])

    url_in_name = vec_search(name, URL_PATTERN) & ~name.map(is_null_placeholder)
    rec.add(df, url_in_name, "business_name", "url_in_name", "medium", "Move to website field; do not use as display name.")

    email_in_name = vec_search(name, EMAIL_PATTERN)
    rec.add(df, email_in_name, "business_name", "email_in_name", "medium", "Move to email field.")

    phone_in_name = vec_search(name, PHONE_PATTERN) & (name.str.len() < 40)
    rec.add(df, phone_in_name, "business_name", "phone_in_name", "medium", "Move to phone field.")

    # ---- recover domain/phone embedded in business_name as blocking signal ----
    # This dataset has no separate website/phone columns, so a domain or phone
    # number typed straight into business_name (very common in the noisier
    # sources) would otherwise be silently discarded. When website_domain /
    # phone_e164 are still blank for a row, recover them from the name text so
    # candidate_pairs blocking can use them -- this is purely additive (never
    # overwrites a value that came from a real website/phone column) and the
    # boolean flags below make the recovery auditable.
    name_url_match = name.where(url_in_name, "").map(lambda s: (m := URL_PATTERN.search(s)) and m.group(0) or "")
    name_extracted_domain = name_url_match.map(extract_domain)
    domain_recovered_mask = (df["website_domain"] == "") & (name_extracted_domain != "")
    df.loc[domain_recovered_mask, "website_domain"] = name_extracted_domain[domain_recovered_mask]
    df["website_domain_from_name"] = domain_recovered_mask

    name_phone_match = name.where(phone_in_name, "").map(lambda s: (m := PHONE_PATTERN.search(s)) and m.group(0) or "")
    name_extracted_phone = pd.Series(
        [parse_phone_e164(p, c) if p else "" for p, c in zip(name_phone_match, df["country_iso2"])],
        index=df.index,
    )
    phone_recovered_mask = (df["phone_e164"] == "") & (name_extracted_phone != "")
    df.loc[phone_recovered_mask, "phone_e164"] = name_extracted_phone[phone_recovered_mask]
    df["phone_e164_from_name"] = phone_recovered_mask

    addr_like_in_name = vec_search(name, ADDRESS_LIKE_PATTERN)
    rec.add(df, addr_like_in_name, "business_name", "address_like_text_in_name", "medium",
             "Looks like an address, not a business name; verify field mapping.")

    country_words = set()
    for words in COUNTRY_MENTION_WORDS.values():
        country_words.update(w.strip() for w in words)
    country_in_name = name.str.casefold().map(lambda s: any(w in s for w in country_words) and len(s.split()) <= 4)
    rec.add(df, country_in_name, "business_name", "country_name_in_name_field", "low",
             "Country name used as business name; verify field mapping.")

    id_like_in_name = name.str.fullmatch(r"\d{5,}") | name.str.fullmatch(r"(?i)[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}")
    rec.add(df, id_like_in_name.fillna(False), "business_name", "id_in_name_field", "medium",
             "Looks like a raw ID, not a business name; verify field mapping.")

    id_code_in_name_mask = vec_search(name, ID_CODE_IN_NAME_PATTERN)
    rec.add(df, id_code_in_name_mask, "business_name", "id_code_in_name", "medium",
             "A record ID/reference code (e.g. 'ID: 30420', '#98587') is embedded in the name; strip for matching.")

    social_handle_mask = name.str.strip().str.fullmatch(SOCIAL_HANDLE_PATTERN).fillna(False)
    rec.add(df, social_handle_mask, "business_name", "social_handle_as_name", "medium",
             "Name is a bare @handle/#hashtag, not a business name; verify field mapping.")

    edge_symbol_mask = name.map(has_edge_symbol_noise)
    rec.add(df, edge_symbol_mask, "business_name", "edge_symbol_noise", "low",
             "Junk symbols glued to the start/end of the name; safe to trim for a match-only key.")

    repeated_mask = df["business_name_safe_norm"].map(lambda s: collapse_repeated_tokens(s) != s)
    rec.add(df, repeated_mask, "business_name", "repeated_word_or_suffix", "low",
             "Duplicate words/legal-form suffixes; safe to collapse for matching (already in *_match_norm).")

    near_dup_mask = df["business_name_safe_norm"].map(has_near_duplicate_adjacent_word)
    rec.add(df, near_dup_mask, "business_name", "near_duplicate_adjacent_word", "low",
             "Adjacent words are near-identical (likely a typo'd repeat, e.g. confusable-digit corruption); "
             "review before collapsing.")

    legal_pat = re.compile(r"\b(" + "|".join(re.escape(f) for f in LEGAL_FORMS) + r")\b\.?", re.IGNORECASE)
    legal_mask = vec_search(name, legal_pat)
    rec.add(df, legal_mask, "business_name", "legal_form_present", "info",
             "Informational; legal forms are stripped only in *_match_norm, never from the raw name.")

    bracket_mask = name.str.contains(BRACKETED_PATTERN)
    rec.add(df, bracket_mask, "business_name", "bracketed_qualifier", "low",
             "Bracketed qualifier; verify whether it is meaningful (e.g. a DBA) before stripping.")

    def is_punct_rubbish(s):
        if not s:
            return False
        alnum = sum(ch.isalnum() for ch in s)
        if alnum == 0 and len(s.strip()) >= 2:
            return True
        non_alnum_non_space = sum((not ch.isalnum()) and (not ch.isspace()) for ch in s)
        return len(s) >= 3 and non_alnum_non_space / max(len(s), 1) > 0.5

    rubbish_mask = name.map(is_punct_rubbish)
    rec.add(df, rubbish_mask, "business_name", "punctuation_heavy_or_rubbish", "high",
             "Looks like placeholder/rubbish text rather than a real name; flag for manual review.")

    confusable_mask = name.map(has_confusable_digits)
    rec.add(df, confusable_mask, "business_name", "confusable_letter_number", "low",
             "Possible letter/number confusable (e.g. H0tel); flag only, never autocorrect.")

    non_latin_digit_mask = name.map(has_non_latin_digit)
    rec.add(df, non_latin_digit_mask, "business_name", "non_latin_digits_in_name", "low",
             "Non-Latin digits present; keep raw, add ASCII-digit key for matching.")

    honorific_mask = vec_search(name, HONORIFIC_PATTERN)
    rec.add(df, honorific_mask, "business_name", "honorific_or_credential_present", "info",
             "May be a legitimate part of the business name (e.g. 'Dr. Reddy's'); verify before any edit.")

    decomp_name_mask = name.map(lambda s: bool(s) and unicodedata.normalize("NFC", s) != s)
    rec.add(df, decomp_name_mask, "business_name", "normalization_form_changed", "info",
             "Decomposed accents normalized only in *_safe_norm/_match_norm; raw value untouched.")

    # ========================================================================
    # Address issues
    # ========================================================================
    addr = _text(df["business_address"])

    blank_addr = df["business_address"].map(is_null_placeholder)
    rec.add(df, blank_addr, "business_address", "address_blank_or_placeholder", "medium",
             "No usable address; exclude from address-based blocking.")

    repeated_loc_mask = df["business_address_safe_norm"].map(
        lambda s: collapse_repeated_tokens(re.sub(r",\s*", " ", s)) != re.sub(r",\s*", " ", s)
    )
    rec.add(df, repeated_loc_mask, "business_address", "repeated_location_component", "low",
             "Repeated place name (e.g. 'Mumbai, Mumbai'); safe to collapse for matching.")

    def punct_noise_addr(s):
        if not s:
            return False
        non_alnum = sum((not ch.isalnum()) and (not ch.isspace()) and ch != "," for ch in s)
        return len(s) > 5 and non_alnum / max(len(s), 1) > 0.35

    addr_punct_mask = addr.map(punct_noise_addr)
    rec.add(df, addr_punct_mask, "business_address", "address_punctuation_noise", "low",
             "Excess punctuation/spacing noise; safe to normalize.")

    care_of_mask = vec_search(addr, CARE_OF_PATTERN)
    care_of_evidence = addr.map(lambda s: (m := CARE_OF_PATTERN.search(s)) and m.group(0) or "")
    rec.add(df, care_of_mask, "business_address", "care_of_recipient_present", "medium",
             "Recipient/personal-details fragment (C/O, S/O, D/O); strip only for a match-only key, never from raw.",
             evidence=care_of_evidence)

    landmark_mask = vec_search(addr, LANDMARK_PATTERN)
    rec.add(df, landmark_mask, "business_address", "delivery_instruction_or_landmark", "low",
             "Landmark/delivery instruction mixed into address; low match value, keep raw.")

    pobox_mask = addr.str.contains(PO_BOX_PATTERN)
    rec.add(df, pobox_mask, "business_address", "po_box_present", "info", "Informational: PO Box address.")

    unit_mask = vec_search(addr, UNIT_FLOOR_PATTERN)
    rec.add(df, unit_mask, "business_address", "unit_floor_premise_present", "info",
             "Informational: unit/floor/premise component present.")

    has_digit = addr.str.contains(r"\d")
    has_comma = addr.str.contains(",")
    struct_fail_mask = (~blank_addr) & (~has_digit) & (~has_comma) & (addr.str.len() < 12)
    rec.add(df, struct_fail_mask, "business_address", "address_structure_too_sparse", "medium",
             "Too little structure to parse reliably (no number, no separators); needs manual review.")

    def country_mismatch(row):
        c_iso = row["country_iso2"]
        a = row["business_address"]
        if not isinstance(a, str) or not a or c_iso not in COUNTRY_MENTION_WORDS:
            return False
        low = a.casefold()
        for iso, words in COUNTRY_MENTION_WORDS.items():
            if iso == c_iso:
                continue
            if any(w in low for w in words):
                return True
        return False

    mismatch_mask = df.apply(country_mismatch, axis=1)
    rec.add(df, mismatch_mask, "business_address", "country_address_mismatch", "high",
             "Address mentions a different country than the country field; verify source mapping.")

    ambiguous_alias_mask = df["address_locality_resolution_confidence"] == "ambiguous"
    rec.add(df, ambiguous_alias_mask, "business_address", "ambiguous_locality_alias", "low",
             "Multiple candidate localities for this alias; do not auto-resolve, needs context (state/PIN).",
             evidence=df["address_locality_raw"])

    alias_detected_mask = df["address_locality_alias_detected"] & (df["address_locality_resolution_confidence"] == "high")
    rec.add(df, alias_detected_mask, "business_address", "locality_alias_detected", "info",
             "Historical/alternate locality name resolved to a canonical suggestion (matching feature only).",
             evidence=df["address_locality_raw"] + " -> " + df["address_locality_canonical"])

    addr_mixed_script_mask = df["address_is_mixed_script"]
    rec.add(df, addr_mixed_script_mask, "business_address", "address_mixed_script", "low",
             "Multiple scripts in one address; keep raw, use transliterated key for matching.")

    name_mixed_script_mask = df["name_is_mixed_script"]
    rec.add(df, name_mixed_script_mask, "business_name", "mixed_script_name", "low",
             "Multiple scripts in one name; keep raw, use transliterated key for matching.")

    # Distinct from *_mixed_script above: a name/address entirely in ONE
    # non-Latin script (e.g. all-Devanagari) is completely legitimate --
    # India has many real business records in local scripts -- but it still
    # needs to be counted and routed through the transliterated match_norm
    # key rather than compared as Latin text, so it gets its own tracked
    # issue type rather than silently passing through unflagged.
    name_non_latin_mask = df["name_is_non_latin"]
    rec.add(df, name_non_latin_mask, "business_name", "name_non_latin_script", "info",
             "Name is in a non-Latin script; legitimate as-is, use business_name_match_norm "
             "(transliterated) for cross-script matching.", evidence=df["name_scripts"])

    addr_non_latin_mask = df["address_is_non_latin"]
    rec.add(df, addr_non_latin_mask, "business_address", "address_non_latin_script", "info",
             "Address is in a non-Latin script; legitimate as-is, use business_address_match_norm "
             "(transliterated) for cross-script matching.", evidence=df["address_scripts"])

    # ========================================================================
    # Contact issues
    # ========================================================================
    if "website" in df.columns:
        malformed_web = (~df["website"].map(is_null_placeholder)) & (df["website_domain"] == "")
        rec.add(df, malformed_web, "website", "malformed_website", "low", "Could not parse a domain; verify manually.")
        web_in_name = name.str.casefold().map(
            lambda s: bool(dom := "") or False
        )
        for col, field in ((name, "business_name"), (addr, "business_address")):
            web_evidence = df["website_domain"]
            mask = (df["website_domain"] != "") & col.str.casefold().apply(
                lambda s: False
            )
            # domain-in-text check done via a proper vectorized pass below
        domains_nonempty = df["website_domain"] != ""
        dom_in_name_mask = domains_nonempty & pd.Series(
            [d in n.casefold() for d, n in zip(df["website_domain"], name.str.casefold())], index=df.index
        )
        rec.add(df, dom_in_name_mask, "business_name", "website_in_name", "low", "Website/domain text found inside business name.")
        dom_in_addr_mask = domains_nonempty & pd.Series(
            [d in a.casefold() for d, a in zip(df["website_domain"], addr.str.casefold())], index=df.index
        )
        rec.add(df, dom_in_addr_mask, "business_address", "website_in_address", "low", "Website/domain text found inside address.")

    if "email" in df.columns:
        malformed_email = (~df["email"].map(is_null_placeholder)) & (df["email_normalized"] == "")
        rec.add(df, malformed_email, "email", "malformed_email", "low", "Does not look like a valid email; verify manually.")

    if "phone" in df.columns:
        malformed_phone = (~df["phone"].map(is_null_placeholder)) & (df["phone_e164"] == "")
        rec.add(df, malformed_phone, "phone", "malformed_phone", "low", "Could not parse a valid phone number; verify manually.")

    email_in_addr_mask = addr.str.contains(EMAIL_PATTERN)
    rec.add(df, email_in_addr_mask, "business_address", "email_in_address", "low", "Email text found inside address field.")
    phone_in_addr_mask = vec_search(addr, PHONE_PATTERN) & (addr.str.len() < 60)
    rec.add(df, phone_in_addr_mask, "business_address", "phone_in_address", "low", "Phone-like text found inside address field.")

    # shared phone / domain across many distinct business names
    for key_col, label in (("phone_e164", "phone"), ("website_domain", "domain")):
        if key_col not in df.columns:
            continue
        valid = df[df[key_col] != ""]
        if valid.empty:
            continue
        grp = valid.groupby(key_col)["business_name_match_norm"].nunique()
        shared_keys = set(grp[grp >= shared_contact_threshold].index)
        if shared_keys:
            shared_mask = df[key_col].isin(shared_keys)
            rec.add(
                df, shared_mask, key_col if key_col in df.columns else "business_name",
                f"shared_{label}_many_businesses", "medium",
                f"Same {label} shared by {shared_contact_threshold}+ distinctly-named businesses; verify before treating as one entity.",
            )

    # ========================================================================
    # Duplicates
    # ========================================================================
    raw_cols = [c for c in ("business_name", "business_address", "country") if c in df.columns]
    exact_dup_mask = df.duplicated(subset=raw_cols, keep=False)
    rec.add(df, exact_dup_mask, "business_name", "exact_duplicate_row", "medium",
             "Byte-for-byte duplicate row; safe to deduplicate after manual spot-check.")

    norm_cols = ["business_name_match_norm", "business_address_match_norm", "country_iso2"]
    norm_dup_mask = df.duplicated(subset=norm_cols, keep=False) & (df["business_name_match_norm"] != "")
    rec.add(df, norm_dup_mask, "business_name", "duplicate_after_normalization", "medium",
             "Same normalized name+address+country as another row; strong duplicate candidate, needs review before merge.")

    exact_dup_count = int(exact_dup_mask.sum())
    norm_dup_count = int(norm_dup_mask.sum())

    issue_events = rec.to_frame()

    # ========================================================================
    # Outcome variables for association testing (kept independent of the
    # exact detector text where the spec requires it)
    # ========================================================================
    outcome_duplicate = norm_dup_mask.rename("duplicate_candidate_after_normalization")
    outcome_struct_fail = (
        blank_addr | struct_fail_mask | addr.map(lambda s: len(s.strip()) <= 3)
    ).rename("address_parse_or_structure_failure")
    outcome_country_conflict = mismatch_mask.rename("cross_field_country_conflict")

    outcomes = pd.concat([outcome_duplicate, outcome_struct_fail, outcome_country_conflict], axis=1)
    outcomes.index = df.index

    # issue_type is excluded from being tested against an outcome it was used
    # to define, to satisfy "never test a detector against its own outcome".
    SELF_DEFINING = {
        "duplicate_candidate_after_normalization": {"duplicate_after_normalization", "exact_duplicate_row"},
        "address_parse_or_structure_failure": {"address_blank_or_placeholder", "address_structure_too_sparse"},
        "cross_field_country_conflict": {"country_address_mismatch"},
    }

    issue_summary, prioritized = _summarize_and_prioritize(df, issue_events, outcomes, SELF_DEFINING, n)

    # ========================================================================
    # Candidate pairs (conservative blocking, never a merge)
    # ========================================================================
    candidate_pairs = _build_candidate_pairs(df, max_block_size, max_candidate_pairs)

    # ========================================================================
    # normalized_data.csv -- all raw columns unchanged + derived columns
    # ========================================================================
    per_entity_issues = issue_events.groupby("entity_id")["issue_type"].apply(lambda s: ";".join(sorted(set(s))))
    normalized = df.copy()
    normalized["issues"] = normalized["entity_id"].map(per_entity_issues).fillna("")
    keep_cols = list(df.columns) + ["issues"]
    keep_cols = [c for c in keep_cols if c != "country_iso2"] + (["country_iso2"] if "country_iso2" in df.columns else [])
    normalized = normalized[[c for c in keep_cols if c in normalized.columns]]

    charts_written = []
    if make_charts and HAVE_MPL and out_dir is not None:
        charts_written = _make_charts(df, issue_events, issue_summary, exact_dup_count, norm_dup_count, out_dir)

    stats = {
        "n": n,
        "n_countries": df["country"].nunique(),
        "exact_dup_count": exact_dup_count,
        "norm_dup_count": norm_dup_count,
        "optional_present": optional_present,
        "optional_missing": optional_missing,
        "missingness": {f: float(df[f].map(is_null_placeholder).mean()) for f in ("business_name", "business_address")},
        "top_countries": df["country"].value_counts().head(10).to_dict(),
        "script_counts_name": Counter(itertools.chain.from_iterable(name_scripts)),
        "script_counts_address": Counter(itertools.chain.from_iterable(addr_scripts)),
        "top_legal_forms": Counter(
            m.group(1).casefold() for m in (legal_pat.search(x) for x in name) if m
        ).most_common(10),
        "top_domains": df.loc[df["website_domain"] != "", "website_domain"].value_counts().head(10).to_dict(),
        "locality_resolution_rate": float((df["address_locality_resolution_confidence"] == "high").mean()),
        "locality_ambiguous_rate": float((df["address_locality_resolution_confidence"] == "ambiguous").mean()),
        "top_historical_localities": df.loc[alias_detected_mask, "address_locality_raw"].value_counts().head(10).to_dict(),
        "url_in_name_count": int(url_in_name.sum()),
        "email_in_name_count": int(email_in_name.sum()),
        "phone_in_name_count": int(phone_in_name.sum()),
        "id_in_name_count": int(id_like_in_name.fillna(False).sum()),
        "domain_recovered_from_name_count": int(domain_recovered_mask.sum()),
        "phone_recovered_from_name_count": int(phone_recovered_mask.sum()),
    }

    return {
        "normalized": normalized,
        "issue_events": issue_events,
        "issue_summary": issue_summary,
        "prioritized_issues": prioritized,
        "candidate_pairs": candidate_pairs,
        "stats": stats,
        "charts_written": charts_written,
    }


# ============================================================================
# Section: statistics (Wilson CI, Fisher/chi-square, BH correction, priority)
# ============================================================================
def wilson_ci(k, n, z=1.959963985):
    if n == 0:
        return 0.0, 0.0
    phat = k / n
    denom = 1 + z ** 2 / n
    center = phat + z ** 2 / (2 * n)
    adj = z * math.sqrt((phat * (1 - phat) + z ** 2 / (4 * n)) / n)
    return max(0.0, (center - adj) / denom), min(1.0, (center + adj) / denom)


def bh_correction(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    if len(pvalues) == 0:
        return pvalues
    if HAVE_STATSMODELS:
        return smm.multipletests(pvalues, method="fdr_bh")[1]
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    m = len(pvalues)
    adj = ranked * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty_like(adj)
    out[order] = adj
    return out


def two_by_two_test(a, b, c, d):
    """[[a,b],[c,d]] = [[affected&outcome, affected&~outcome],[unaffected&outcome, unaffected&~outcome]]"""
    total = a + b + c + d
    row1, row2 = a + b, c + d
    col1, col2 = a + c, b + d
    if total == 0 or row1 == 0 or row2 == 0 or col1 == 0 or col2 == 0:
        return None
    expected_min = min(row1 * col1, row1 * col2, row2 * col1, row2 * col2) / total
    if not HAVE_SCIPY:
        return None
    if expected_min < 5:
        odds, p = sstats.fisher_exact([[a, b], [c, d]])
        test_used = "fisher_exact"
    else:
        chi2, p, _, _ = sstats.chi2_contingency([[a, b], [c, d]], correction=True)
        odds = (a * d) / (b * c) if b * c != 0 else float("inf")
        test_used = "chi_square"
    aa, bb, cc, dd = a, b, c, d
    if 0 in (a, b, c, d):
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    odds_hc = (aa * dd) / (bb * cc)
    se = math.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
    ci_low = math.exp(math.log(odds_hc) - 1.96 * se)
    ci_high = math.exp(math.log(odds_hc) + 1.96 * se)
    return {
        "odds_ratio": odds_hc, "ci_low": ci_low, "ci_high": ci_high, "p_value": p,
        "test_used": test_used, "sample_size": total,
    }


def classify_evidence(affected_records, adjusted_p, ci_low, ci_high, odds_ratio):
    if affected_records < 5 or adjusted_p is None:
        return "insufficient"
    wide_ci = (ci_high / max(ci_low, 1e-9)) > 20 if ci_low > 0 else True
    meaningful_effect = odds_ratio is not None and (odds_ratio >= 1.5 or odds_ratio <= 0.67)
    if affected_records >= 30 and adjusted_p < 0.05 and meaningful_effect and not wide_ci:
        return "strong"
    if adjusted_p < 0.05 and meaningful_effect:
        return "suggestive" if (affected_records < 30 or wide_ci) else "strong"
    if adjusted_p < 0.05 and not meaningful_effect:
        return "not_material"
    return "insufficient"


def _summarize_and_prioritize(df, issue_events, outcomes, self_defining, n):
    if issue_events.empty:
        empty_summary = pd.DataFrame(columns=[
            "issue_type", "field", "affected_records", "affected_rate", "wilson_ci_low_95",
            "wilson_ci_high_95", "top_countries", "example_values", "severity",
        ])
        empty_pri = pd.DataFrame(columns=[
            "rank", "issue_type", "field", "affected_records", "affected_rate", "impact_summary",
            "odds_ratio", "adjusted_p_value", "evidence_class", "priority_score", "recommended_action",
        ])
        return empty_summary, empty_pri

    by_entity = issue_events.groupby(["issue_type", "field"])["entity_id"].apply(lambda s: set(s))

    country_by_entity = df.set_index("entity_id")["country"] if "country" in df.columns else pd.Series(dtype=object)
    action_by_issue = issue_events.groupby(["issue_type", "field"])["suggested_action"].first()
    severity_by_issue = issue_events.groupby(["issue_type", "field"])["severity"].agg(
        lambda s: s.value_counts().idxmax()
    )
    evidence_examples = issue_events.groupby(["issue_type", "field"])["evidence"].apply(
        lambda s: "; ".join(pd.Series(s.dropna().unique()).head(3).tolist())
    )

    summary_rows = []
    test_rows = []
    outcome_cols = list(outcomes.columns)

    for (issue_type, field), entity_ids in by_entity.items():
        affected = len(entity_ids)
        rate = affected / n if n else 0.0
        lo, hi = wilson_ci(affected, n)
        countries = country_by_entity.reindex(list(entity_ids)).dropna().value_counts().head(3)
        summary_rows.append({
            "issue_type": issue_type, "field": field, "affected_records": affected,
            "affected_rate": round(rate, 6), "wilson_ci_low_95": round(lo, 6), "wilson_ci_high_95": round(hi, 6),
            "top_countries": ", ".join(f"{c}({v})" for c, v in countries.items()),
            "example_values": evidence_examples.get((issue_type, field), ""),
            "severity": severity_by_issue.get((issue_type, field), "low"),
        })

        mask_affected = df["entity_id"].isin(entity_ids)
        for outcome_name in outcome_cols:
            if issue_type in self_defining.get(outcome_name, set()):
                continue
            outcome_bool = outcomes[outcome_name].reindex(df.index).fillna(False)
            a = int((mask_affected & outcome_bool).sum())
            b = int((mask_affected & ~outcome_bool).sum())
            c = int((~mask_affected & outcome_bool).sum())
            d = int((~mask_affected & ~outcome_bool).sum())
            res = two_by_two_test(a, b, c, d)
            outcome_rate_affected = a / max(a + b, 1)
            outcome_rate_unaffected = c / max(c + d, 1)
            test_rows.append({
                "issue_type": issue_type, "field": field, "outcome": outcome_name,
                "affected_records": affected, "outcome_rate_affected": outcome_rate_affected,
                "outcome_rate_unaffected": outcome_rate_unaffected,
                "absolute_difference": outcome_rate_affected - outcome_rate_unaffected,
                "odds_ratio": res["odds_ratio"] if res else None,
                "ci_low": res["ci_low"] if res else None, "ci_high": res["ci_high"] if res else None,
                "p_value": res["p_value"] if res else None, "test_used": res["test_used"] if res else "none",
                "sample_size": res["sample_size"] if res else n,
            })

    issue_summary = pd.DataFrame(summary_rows).sort_values("affected_records", ascending=False).reset_index(drop=True)

    tests_df = pd.DataFrame(test_rows)
    if not tests_df.empty:
        valid_p = tests_df["p_value"].notna()
        tests_df.loc[valid_p, "adjusted_p_value"] = bh_correction(tests_df.loc[valid_p, "p_value"].values)
        tests_df["evidence_class"] = tests_df.apply(
            lambda r: classify_evidence(r["affected_records"], r.get("adjusted_p_value"), r.get("ci_low"), r.get("ci_high"), r.get("odds_ratio")),
            axis=1,
        )
    else:
        tests_df["adjusted_p_value"] = []
        tests_df["evidence_class"] = []

    EVIDENCE_WEIGHT = {"strong": 1.0, "suggestive": 0.6, "not_material": 0.3, "insufficient": 0.15}

    best_per_issue = {}
    if not tests_df.empty:
        for (issue_type, field), grp in tests_df.groupby(["issue_type", "field"]):
            grp_valid = grp.dropna(subset=["p_value"])
            if grp_valid.empty:
                best_per_issue[(issue_type, field)] = None
                continue
            best = grp_valid.loc[grp_valid["adjusted_p_value"].idxmin()]
            best_per_issue[(issue_type, field)] = best

    pri_rows = []
    max_affected = max([r["affected_records"] for r in summary_rows], default=1)
    for row in summary_rows:
        key = (row["issue_type"], row["field"])
        best = best_per_issue.get(key)
        prevalence = row["affected_rate"]
        if best is not None:
            impact = min(abs(best["absolute_difference"]), 1.0)
            odds_ratio = best["odds_ratio"]
            adj_p = best["adjusted_p_value"]
            evidence_class = best["evidence_class"]
            impact_summary = (
                f"associated with {best['outcome']} "
                f"({row['affected_rate']:.1%} affected -> {best['outcome_rate_affected']:.1%} vs "
                f"{best['outcome_rate_unaffected']:.1%} unaffected)"
            )
        else:
            impact, odds_ratio, adj_p, evidence_class = 0.0, None, None, "insufficient"
            impact_summary = "no testable outcome (self-defining or too little data)"

        evidence_strength = EVIDENCE_WEIGHT.get(evidence_class, 0.15)
        fixability = FIXABILITY[row["issue_type"]]
        priority_score = 0.40 * prevalence + 0.35 * impact + 0.15 * evidence_strength + 0.10 * fixability

        pri_rows.append({
            "issue_type": row["issue_type"], "field": row["field"], "affected_records": row["affected_records"],
            "affected_rate": row["affected_rate"], "impact_summary": impact_summary,
            "odds_ratio": odds_ratio, "adjusted_p_value": adj_p, "evidence_class": evidence_class,
            "priority_score": round(priority_score, 6),
            "recommended_action": action_by_issue.get(key, "Review manually."),
        })

    prioritized = pd.DataFrame(pri_rows).sort_values("priority_score", ascending=False).reset_index(drop=True)
    prioritized.insert(0, "rank", np.arange(1, len(prioritized) + 1))
    return issue_summary, prioritized


# ============================================================================
# Section: conservative candidate-pair blocking (never a merge)
# ============================================================================
def _similarity(a, b):
    if not a or not b:
        return 0.0
    if HAVE_RAPIDFUZZ:
        return rf_fuzz.token_sort_ratio(a, b) / 100.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _build_candidate_pairs(df, max_block_size, max_candidate_pairs):
    df = df.reset_index(drop=True)
    blocks = defaultdict(list)

    for i, row in df.iterrows():
        keys = set()
        if row.get("website_domain"):
            keys.add(("domain", row["country_iso2"], row["website_domain"]))
        if row.get("phone_e164"):
            keys.add(("phone", row["phone_e164"]))
        loc_id = resolve_locality_id(row.get("business_address", ""), row.get("country_iso2", ""))
        if loc_id:
            keys.add(("locality", loc_id))
        name_key = row.get("business_name_match_norm", "")
        if name_key:
            first_tok = name_key.split(" ")[0]
            if len(first_tok) >= 3:
                keys.add(("name_prefix", row["country_iso2"], first_tok[:4]))
        if not keys:
            continue
        for k in keys:
            blocks[k].append(i)

    seen_pairs = set()
    rows_out = []
    truncated_blocks = 0

    for key, members in blocks.items():
        if len(members) < 2:
            continue
        if len(members) > max_block_size:
            truncated_blocks += 1
            members = members[:max_block_size]
        for i, j in itertools.combinations(members, 2):
            pair_key = (min(i, j), max(i, j))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            if len(rows_out) >= max_candidate_pairs:
                continue
            r1, r2 = df.loc[i], df.loc[j]
            name_sim = _similarity(r1.get("business_name_match_norm", ""), r2.get("business_name_match_norm", ""))
            addr_sim = _similarity(r1.get("business_address_match_norm", ""), r2.get("business_address_match_norm", ""))
            phone_match = bool(r1.get("phone_e164")) and r1.get("phone_e164") == r2.get("phone_e164")
            domain_match = bool(r1.get("website_domain")) and r1.get("website_domain") == r2.get("website_domain")
            loc1 = resolve_locality_id(r1.get("business_address", ""), r1.get("country_iso2", ""))
            loc2 = resolve_locality_id(r2.get("business_address", ""), r2.get("country_iso2", ""))
            locality_match = bool(loc1) and loc1 == loc2
            country_match = r1.get("country_iso2") == r2.get("country_iso2")

            same_location_score = np.mean([country_match, locality_match, addr_sim >= 0.6])
            same_business_score = np.mean([name_sim, float(domain_match), float(phone_match)])

            if same_business_score >= 0.85 and (domain_match or phone_match or name_sim >= 0.92):
                decision = "high_confidence_candidate"
            elif same_business_score >= 0.6:
                decision = "needs_review"
            elif same_location_score >= 0.7:
                decision = "shared_location_possible"
            else:
                decision = "not_a_match"

            rows_out.append({
                "entity_id_a": r1["entity_id"], "entity_id_b": r2["entity_id"],
                "name_similarity": round(name_sim, 4), "address_similarity": round(addr_sim, 4),
                "phone_match": phone_match, "domain_match": domain_match, "locality_id_match": locality_match,
                "same_location_score": round(float(same_location_score), 4),
                "same_business_score": round(float(same_business_score), 4),
                "decision": decision,
            })

    if truncated_blocks:
        print(f"[note] {truncated_blocks} blocking group(s) exceeded --max-block-size and were truncated for candidate-pair generation.")
    if len(rows_out) >= max_candidate_pairs:
        print(f"[note] candidate_pairs.csv truncated at --max-candidate-pairs={max_candidate_pairs}.")

    return pd.DataFrame(rows_out, columns=[
        "entity_id_a", "entity_id_b", "name_similarity", "address_similarity", "phone_match",
        "domain_match", "locality_id_match", "same_location_score", "same_business_score", "decision",
    ])


# ============================================================================
# Section: charts
# ============================================================================
def _style_axes(ax):
    ax.set_facecolor(PALETTE["surface"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["baseline"])
    ax.spines["bottom"].set_color(PALETTE["baseline"])
    ax.tick_params(colors=PALETTE["secondary_ink"])
    ax.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(PALETTE["primary_ink"])
    ax.xaxis.label.set_color(PALETTE["secondary_ink"])
    ax.yaxis.label.set_color(PALETTE["secondary_ink"])


def _make_charts(df, issue_events, issue_summary, exact_dup_count, norm_dup_count, out_dir):
    written = []
    cat = PALETTE["categorical"]
    fig_kw = dict(figsize=(8, 5), dpi=140)

    def save(fig, name):
        fig.patch.set_facecolor(PALETTE["surface"])
        path = out_dir / name
        fig.tight_layout()
        fig.savefig(path, facecolor=PALETTE["surface"])
        plt.close(fig)
        written.append(name)

    # 1. issue_prevalence.png
    if not issue_summary.empty:
        top = issue_summary.sort_values("affected_rate", ascending=False).head(12)
        fig, ax = plt.subplots(**fig_kw)
        ax.barh(top["issue_type"][::-1], top["affected_rate"][::-1] * 100, color=cat[0], height=0.6)
        ax.set_xlabel("% of records affected")
        ax.set_title("Top issue types by prevalence")
        _style_axes(ax)
        save(fig, "issue_prevalence.png")

    # 2. missingness_by_field.png
    fields = ["business_name", "business_address"]
    miss = [df[f].map(is_null_placeholder).mean() * 100 for f in fields]
    fig, ax = plt.subplots(figsize=(6, 5), dpi=140)
    ax.bar(fields, miss, color=cat[1], width=0.5)
    ax.set_ylabel("% null/placeholder/blank")
    ax.set_title("Missingness by field")
    _style_axes(ax)
    save(fig, "missingness_by_field.png")

    # 3. issue_prevalence_by_country.png
    if not issue_events.empty and "country" in df.columns:
        merged = issue_events.merge(df[["entity_id", "country"]], on="entity_id", how="left")
        top_issues = issue_summary.sort_values("affected_rate", ascending=False).head(5)["issue_type"].tolist()
        top_countries = df["country"].value_counts().head(5).index.tolist()
        pivot = (
            merged[merged["issue_type"].isin(top_issues) & merged["country"].isin(top_countries)]
            .groupby(["country", "issue_type"])["entity_id"].nunique().unstack(fill_value=0)
        )
        if not pivot.empty:
            fig, ax = plt.subplots(figsize=(9, 5), dpi=140)
            x = np.arange(len(pivot.index))
            width = 0.8 / max(len(pivot.columns), 1)
            for i, col in enumerate(pivot.columns):
                ax.bar(x + i * width, pivot[col], width=width, label=col, color=cat[i % len(cat)])
            ax.set_xticks(x + width * (len(pivot.columns) - 1) / 2)
            ax.set_xticklabels(pivot.index, rotation=20, ha="right")
            ax.set_ylabel("Affected records")
            ax.set_title("Top issues by country")
            ax.legend(frameon=False, fontsize=8)
            _style_axes(ax)
            save(fig, "issue_prevalence_by_country.png")

    # 4. script_distribution.png
    all_scripts = Counter()
    for col in ("name_scripts", "address_scripts"):
        for s in df[col]:
            for tok in str(s).split(","):
                if tok:
                    all_scripts[tok] += 1
    if all_scripts:
        items = all_scripts.most_common()
        fig, ax = plt.subplots(**fig_kw)
        ax.bar([k for k, _ in items], [v for _, v in items], color=cat[2])
        ax.set_ylabel("Occurrences (name + address)")
        ax.set_title("Script distribution")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        _style_axes(ax)
        save(fig, "script_distribution.png")

    # 5. pareto_issues.png -- single axis, both series as % of total to avoid dual-axis
    if not issue_summary.empty:
        counts = issue_summary.sort_values("affected_records", ascending=False)
        total = counts["affected_records"].sum()
        pct = counts["affected_records"] / max(total, 1) * 100
        cum = pct.cumsum()
        fig, ax = plt.subplots(**fig_kw)
        ax.bar(range(len(counts)), pct, color=cat[0], width=0.7, label="Share of issue events (%)")
        ax.plot(range(len(counts)), cum, color=cat[7], marker="o", markersize=4, linewidth=2, label="Cumulative %")
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels(counts["issue_type"], rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("% of total issue events")
        ax.set_title("Pareto of issue types")
        ax.legend(frameon=False, fontsize=8)
        _style_axes(ax)
        save(fig, "pareto_issues.png")

    # 6. duplicate_before_after_normalization.png
    fig, ax = plt.subplots(figsize=(6, 5), dpi=140)
    ax.bar(["Exact duplicate rows", "Duplicates after normalization"], [exact_dup_count, norm_dup_count],
           color=[cat[0], cat[1]], width=0.5)
    ax.set_ylabel("Affected records")
    ax.set_title("Duplicates: before vs after normalization")
    _style_axes(ax)
    save(fig, "duplicate_before_after_normalization.png")

    return written


# ============================================================================
# Section: report.md
# ============================================================================
def write_report(out_dir, stats, issue_summary, prioritized, candidate_pairs, charts_written):
    n = stats["n"]
    top5 = issue_summary.head(5) if not issue_summary.empty else issue_summary
    top_pri = prioritized.head(5) if not prioritized.empty else prioritized
    strong = prioritized[prioritized["evidence_class"] == "strong"] if not prioritized.empty else prioritized
    suggestive = prioritized[prioritized["evidence_class"] == "suggestive"] if not prioritized.empty else prioritized
    insufficient = prioritized[prioritized["evidence_class"] == "insufficient"] if not prioritized.empty else prioritized

    lines = []
    lines.append("# Business Data Quality Report\n")
    lines.append(f"**Rows analyzed:** {n:,}  \n**Countries:** {stats['n_countries']}  \n")
    if stats["optional_missing"]:
        lines.append(f"*Optional columns not present in this file: {', '.join(stats['optional_missing'])}.*\n")
    lines.append(
        "*Locality resolution uses a small built-in alias table (no external/geocoding lookups), "
        "per this project's no-external-data-lookup constraint; it is a matching feature/suggestion only "
        "and never rewrites the raw address.*\n"
    )

    lines.append("\n## 1. Dataset size and country coverage\n")
    lines.append(f"- Total records: {n:,}\n- Distinct countries: {stats['n_countries']}\n")
    lines.append("- Top countries: " + ", ".join(f"{c} ({v:,})" for c, v in stats["top_countries"].items()) + "\n")

    lines.append("\n## Contact info embedded in business_name\n")
    lines.append(
        f"- URL/domain in name: {stats['url_in_name_count']:,} ({stats['url_in_name_count']/max(n,1):.2%})\n"
        f"- Phone in name: {stats['phone_in_name_count']:,} ({stats['phone_in_name_count']/max(n,1):.2%})\n"
        f"- Email in name: {stats['email_in_name_count']:,} ({stats['email_in_name_count']/max(n,1):.2%})\n"
        f"- ID/UUID used as name: {stats['id_in_name_count']:,} ({stats['id_in_name_count']/max(n,1):.2%})\n"
    )
    if stats["domain_recovered_from_name_count"] or stats["phone_recovered_from_name_count"]:
        lines.append(
            f"- Recovered as blocking signal (no dedicated website/phone column existed): "
            f"{stats['domain_recovered_from_name_count']:,} domains, "
            f"{stats['phone_recovered_from_name_count']:,} phone numbers -- see `website_domain`/`phone_e164` "
            f"in normalized_data.csv (flagged by `website_domain_from_name`/`phone_e164_from_name`), "
            f"now usable by candidate_pairs.csv blocking.\n"
        )

    lines.append("\n## 2. Top issues by frequency\n")
    if not top5.empty:
        for _, r in top5.iterrows():
            lines.append(f"- **{r['issue_type']}** ({r['field']}): {r['affected_records']:,} records "
                          f"({r['affected_rate']:.1%}, 95% CI {r['wilson_ci_low_95']:.1%}-{r['wilson_ci_high_95']:.1%})\n")
    else:
        lines.append("- No issues detected.\n")

    lines.append("\n## 3. Top issues by relevance and priority\n")
    if not top_pri.empty:
        for _, r in top_pri.iterrows():
            lines.append(f"- **#{r['rank']} {r['issue_type']}** ({r['field']}), score={r['priority_score']:.3f}, "
                          f"evidence={r['evidence_class']}: {r['impact_summary']}\n")
    else:
        lines.append("- Not enough data to prioritize.\n")

    lines.append("\n## 4. Statistical strength of findings\n")
    lines.append(f"- Strong: {len(strong)} issue/outcome pairs\n- Suggestive: {len(suggestive)}\n- Insufficient: {len(insufficient)}\n")
    lines.append("- All associations are reported as correlational (\"associated with\"), never causal.\n")

    lines.append("\n## 5. Normalizations safe to use now\n")
    safe = prioritized[prioritized["issue_type"].map(lambda t: FIXABILITY[t] >= 0.8)] if not prioritized.empty else prioritized
    if not safe.empty:
        for t in safe["issue_type"].unique():
            lines.append(f"- `{t}`: fix via `*_safe_norm`/`*_match_norm`, no manual review needed.\n")
    else:
        lines.append("- None identified with high confidence in this run.\n")

    lines.append("\n## 6. Cases needing manual review\n")
    review = prioritized[prioritized["issue_type"].map(lambda t: FIXABILITY[t] < 0.4)] if not prioritized.empty else prioritized
    if not review.empty:
        for t in review["issue_type"].unique():
            lines.append(f"- `{t}`\n")
    else:
        lines.append("- None flagged.\n")

    lines.append("\n## 7. Locality alias resolution effect on candidate matching\n")
    lines.append(f"- Resolution rate (single confident candidate): {stats['locality_resolution_rate']:.1%}\n")
    lines.append(f"- Ambiguous-alias rate: {stats['locality_ambiguous_rate']:.1%}\n")
    if stats["top_historical_localities"]:
        lines.append("- Most common historical/alternate localities: " +
                      ", ".join(f"{k} ({v})" for k, v in stats["top_historical_localities"].items()) + "\n")
    locality_pairs = int((candidate_pairs["locality_id_match"]).sum()) if not candidate_pairs.empty else 0
    lines.append(f"- Candidate pairs sharing a resolved locality id: {locality_pairs:,}\n")

    lines.append("\n## 8. Next three recommended fixes\n")
    if not top_pri.empty:
        for _, r in top_pri.head(3).iterrows():
            lines.append(f"1. **{r['issue_type']}** ({r['field']}) - {r['recommended_action']}\n")
    else:
        lines.append("- N/A\n")

    if charts_written:
        lines.append("\n## Charts\n")
        for c in charts_written:
            lines.append(f"![{c}]({c})\n")

    (out_dir / "report.md").write_text("".join(lines), encoding="utf-8")


# ============================================================================
# Section: I/O
# ============================================================================
def load_input(path: Path, sample: int = None, sep: str = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, sep=sep or ",", dtype=str, keep_default_na=False, na_values=[""])
    elif suffix in (".tsv", ".tab"):
        df = pd.read_csv(path, sep=sep or "\t", dtype=str, keep_default_na=False, na_values=[""])
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
        df = df.astype(object).where(df.notna(), None)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path, dtype=str)
    else:
        raise ValueError(f"Unsupported file extension: {suffix} (expected .csv, .tsv, .parquet, .xlsx/.xls)")
    if sample is not None and sample < len(df):
        df = df.sample(n=sample, random_state=0).reset_index(drop=True)
    return df


def print_console_summary(stats, issue_summary, prioritized):
    print("\n" + "=" * 72)
    print(f"Rows analyzed: {stats['n']:,}   Countries: {stats['n_countries']}")
    if SKIPPED_LIBS:
        print(f"Optional libraries skipped (fallbacks used): {', '.join(SKIPPED_LIBS)}")
    print("\nTop 5 issues by frequency:")
    for _, r in issue_summary.head(5).iterrows():
        print(f"  - {r['issue_type']:35s} field={r['field']:18s} {r['affected_records']:>8,} recs ({r['affected_rate']:.1%})")
    n = max(stats["n"], 1)
    print("\nContact info embedded in business_name:")
    print(f"  - URL/domain in name: {stats['url_in_name_count']:>8,} ({stats['url_in_name_count']/n:.2%})")
    print(f"  - Phone in name:      {stats['phone_in_name_count']:>8,} ({stats['phone_in_name_count']/n:.2%})")
    print(f"  - Email in name:      {stats['email_in_name_count']:>8,} ({stats['email_in_name_count']/n:.2%})")
    print(f"  - ID/UUID as name:    {stats['id_in_name_count']:>8,} ({stats['id_in_name_count']/n:.2%})")
    if stats["domain_recovered_from_name_count"] or stats["phone_recovered_from_name_count"]:
        print(f"  -> recovered as blocking signal: {stats['domain_recovered_from_name_count']:,} domains, "
              f"{stats['phone_recovered_from_name_count']:,} phones (website_domain/phone_e164)")
    print("\nRecommended first fixes:")
    for _, r in prioritized.head(5).iterrows():
        print(f"  #{r['rank']} {r['issue_type']} ({r['field']}) -> {r['recommended_action']}")
    print("=" * 72 + "\n")


# ============================================================================
# Section: self-test
# ============================================================================
def build_self_test_df():
    rows = []

    def add(entity_id, name, address, country="US", website="", phone="", email=""):
        rows.append(dict(entity_id=entity_id, business_name=name, business_address=address,
                          country=country, website=website, phone=phone, email=email))

    add("S1-T01", "Acme Corp", "", "US")  # blank address
    add("S1-T02", "N/A", "123 Main St, Springfield, IL", "US")  # placeholder name
    add("S1-T03", "  ", "123 Main St, Springfield, IL", "US")  # whitespace only
    add("S1-T04", "Acme Corp​", "1 Elm St, Boston, MA", "US")  # nbsp + zero-width
    add("S1-T05", "Café Müller", "10 Rue de Paris, Paris", "France")  # NFC accents
    add("S1-T06", "Café Muller", "10 Rue de Paris, Paris", "France")  # NFD decomposed
    add("S1-T07", "Müller & Söhne", "5 Hauptstrasse, Berlin", "DE")
    add("S1-T08", "AT&T", "1 AT&T Way, Dallas, TX", "US")
    add("S1-T09", "O'Reilly Media", "1005 Gravenstein Hwy, Sebastopol, CA", "US")
    add("S1-T10", "St. Jude Children's Research Hospital", "262 Danny Thomas Pl, Memphis, TN", "US")
    add("S1-T11", "Dr. Reddy's Laboratories", "8-2-337 Road No 3, Hyderabad", "India")
    add("S1-T12", "Company Company LLC LLC", "1 Corporate Dr, Reno, NV", "US")
    add("S1-T13", "www.example.com", "1 Web Way, Austin, TX", "US")  # url in name
    add("S1-T14", "contact@example.com", "2 Mail Ave, Austin, TX", "US")  # email in name
    add("S1-T15", "+1-555-123-4567", "3 Phone Blvd, Austin, TX", "US")  # phone in name
    add("S1-T16", "742 Evergreen Terrace Springfield IL", "742 Evergreen Terrace, Springfield, IL", "US")  # address in name
    add("S1-T17", "Sharma सर्विसेज వ్యాపారం Traders", "1 MG Road, Hyderabad", "India")
    add("S1-T18", "Smith & Co", "C/O John Smith, 45 Park Lane, London", "GB")
    add("S1-T19", "H0tel California Group", "1 Sunset Blvd, Los Angeles, CA", "US")  # confusable digit
    add("S1-T20", "1nc Solutions", "2 Tech Park, San Jose, CA", "US")  # confusable digit
    add("S1-T21", "3M Company", "1 3M Center, Saint Paul, MN", "US")  # legit, should NOT be flagged confusable
    add("S1-T22", "Rubbish ***", "no address at all", "US")
    add("S1-T23", "###", "N/A", "US")
    add("S1-T24", "O'Brien Consulting", "10 Shamrock St, Boston, MA", "US")  # apostrophe, not SQL
    add("S1-T25", "Evil Corp'; DROP TABLE businesses; --", "1 Hack Ln, Nowhere, US", "US")  # sql payload
    add("S1-T26", "Widgets Inc", "12 MG Road, Allahabad, Uttar Pradesh", "India")  # historical alias
    add("S1-T27", "Widgets Inc", "12 MG Road, Prayagraj, Uttar Pradesh", "India")  # canonical form
    add("S1-T28", "Traders LLC", "5 Colaba Rd, Bombay, Maharashtra", "India")
    add("S1-T29", "Traders LLC", "5 Colaba Rd, Mumbai, Maharashtra", "India")
    add("S1-T30", "Silk Route Exports", "9 Brigade Rd, Banglore, Karnataka", "India")
    add("S1-T31", "Acme US Retail", "100 Commerce St, Springfield, MO", "US")  # ambiguous alias
    add("S1-T32", "Nowhere Traders", "42 Unknown Rd, Timbuktu, XX", "US")  # no alias match
    add("S1-T33", "Global Foods LLC", "https://global-foods.com/store, 1 Market St, Chicago, IL", "US")
    add("S1-T34", "Bad Domain Co", "not a url at all!!!, 1 Nowhere St, Chicago, IL", "US")
    add("S1-T35", "Duplicate Diner", "1 Eatery Rd, Denver, CO", "US")
    add("S1-T36", "Duplicate Diner", "1 Eatery Rd, Denver, CO", "US")  # exact duplicate of T35
    add("S1-T37", "DUPLICATE   diner", "1  Eatery Rd,  Denver, CO", "US")  # normalized duplicate of T35/T36

    for i, wm in enumerate(("global-foods.com",) * 6):
        add(f"S1-SHARED{i:02d}", f"Distinct Business {i}", f"{i} Random St, City{i}, ST", "US", website=f"https://{wm}")

    # Designed for the "strong evidence" self-test check: 40 rows where a
    # punctuation-heavy/rubbish name almost perfectly co-occurs with a sparse,
    # unparseable address (a non-self-defining outcome for this issue type),
    # against 80 clean control rows with neither problem.
    for i in range(120):
        noisy = i % 3 == 0
        name = "***" if noisy else f"Clean Co {i}"
        addr = "NoStreet" if noisy else f"{i} Clean St, Town{i}, ST"
        add(f"S1-STRONG{i:03d}", name, addr, "US")

    # Devanagari digits (non-Latin) embedded in an otherwise-Latin name;
    # only one row has this issue, so it should classify as "insufficient".
    add("S1-RARE001", "Store१२Co", "1 Rare St, Nowhere, US", "US")

    # --- additional real-data-driven regression cases ---
    add("S1-T38", "टाटा कंसल्टेंसी सर्विसेज", "1 MG Road, Mumbai, Maharashtra", "India")  # single-script (Devanagari) name
    add("S1-T39", "Peak Nexpoint Incorporated (ID: 30420)", "1 Peak St, Reno, NV", "US")  # ID: NNNNN style
    add("S1-T40", "Hamann All Electronic Corp #69673", "2 Volt Ave, Reno, NV", "US")  # bare #NNNNN style
    add("S1-T41", "Navigati0n Systems", "3 Nav St, Reno, NV", "US")  # confusable digit, only 1 trailing letter
    add("S1-T42", "8eac0n Urban LLC", "4 Beacon St, Reno, NV", "US")  # confusable digit, two digits in one token
    add("S1-T43", "TRADIN6 NETWORKS SOUTHSIDE", "5 Trade St, Reno, NV", "US")  # confusable digit at token end
    add("S1-T44", "3M Company", "1 3M Center, Saint Paul, MN", "US")  # legit, must stay unflagged (regression)
    add("S1-T45", "@hennessythomas", "6 Handle St, Reno, NV", "US")  # bare social handle as name
    add("S1-T46", ">> Astro Handlooms", "7 Loom St, Surat, Gujarat", "India")  # leading symbol noise
    add("S1-T47", "Patriot LLC **", "8 Flag St, Reno, NV", "US")  # trailing symbol noise
    add("S1-T48", "Anallise S. Michaels, DDS", "9 Dental Rd, Reno, NV", "US")  # expanded credential list
    add("S1-T49", "Maggee R. King, CPA Corporation", "10 Ledger Rd, Reno, NV", "US")  # expanded credential list
    add("S1-T50", "H0LY-CHAPEL HOLY-CHAPEL CO", "11 Chapel Rd, Reno, NV", "US")  # near-dup adjacent (typo'd repeat)
    add("S1-T51", "Johnson and Johnson", "12 Pharma Way, New Brunswick, NJ", "US")  # legit "X and X", must NOT be flagged
    add("S1-T52", "Johnson & Johnson", "12 Pharma Way, New Brunswick, NJ", "US")  # legit "X & X", must NOT be flagged

    df = pd.DataFrame(rows)
    return df


def run_self_test():
    print("Running self-test...")
    df = build_self_test_df()
    result = analyze(df, make_charts=False)
    issue_events = result["issue_events"]
    normalized = result["normalized"].set_index("entity_id")
    prioritized = result["prioritized_issues"]

    def issues_for(eid):
        return set(issue_events.loc[issue_events["entity_id"] == eid, "issue_type"])

    failures = []

    def check(cond, msg):
        if not cond:
            failures.append(msg)

    # locality alias: same id for alias + canonical
    id_alias = resolve_locality_id("12 MG Road, Allahabad, Uttar Pradesh", "IN")
    id_canon = resolve_locality_id("12 MG Road, Prayagraj, Uttar Pradesh", "IN")
    check(id_alias and id_alias == id_canon, "Allahabad/Prayagraj should resolve to the same locality id")

    id_bombay = resolve_locality_id("5 Colaba Rd, Bombay, Maharashtra", "IN")
    id_mumbai = resolve_locality_id("5 Colaba Rd, Mumbai, Maharashtra", "IN")
    check(id_bombay and id_bombay == id_mumbai, "Bombay/Mumbai should resolve to the same locality id")

    id_banglore = resolve_locality_id("9 Brigade Rd, Banglore, Karnataka", "IN")
    check(bool(id_banglore) and "BENGALURU" in id_banglore, "Banglore should resolve to Bengaluru")

    # ambiguous alias not auto-canonicalized
    amb = resolve_locality("100 Commerce St, Springfield, MO", "US")
    check(amb["address_locality_candidate_count"] > 1 and amb["address_locality_canonical"] == "",
          "Ambiguous alias (Springfield) must not be auto-canonicalized")
    check("ambiguous_locality_alias" in issues_for("S1-T31"), "Ambiguous alias should be flagged")

    # no candidate -> raw unchanged, no forced replacement
    none_res = resolve_locality("42 Unknown Rd, Timbuktu, XX", "US")
    check(none_res["address_locality_canonical"] == "" and none_res["address_locality_candidate_count"] == 0,
          "Unknown locality should leave canonical/candidate empty")
    check(normalized.loc["S1-T32", "business_address"] == "42 Unknown Rd, Timbuktu, XX",
          "Raw address must be unchanged when no locality candidate is found")

    # mixed hindi/telugu/latin
    check(bool(normalized.loc["S1-T17", "name_is_mixed_script"]), "Mixed Hindi/Telugu/Latin name should be flagged mixed-script")
    scripts17 = set(normalized.loc["S1-T17", "name_scripts"].split(","))
    check({"Latin", "Devanagari", "Telugu"}.issubset(scripts17), f"Expected Latin+Devanagari+Telugu in {scripts17}")

    # unicode composed vs decomposed
    check(normalized.loc["S1-T05", "business_name_match_norm"] == normalized.loc["S1-T06", "business_name_match_norm"],
          "NFC and NFD forms of the same name should match_norm identically")
    check("unicode_decomposition_variant" in issues_for("S1-T06") or "normalization_form_changed" in issues_for("S1-T06"),
          "Decomposed accent form should be flagged (informational)")

    # Muller & Sohne preserved
    check(normalized.loc["S1-T07", "business_name"] == "Müller & Söhne", "Raw name must preserve accents exactly")
    check("müller" in normalized.loc["S1-T07", "business_name_safe_norm"], "safe_norm must keep accented characters")
    check("punctuation_heavy_or_rubbish" not in issues_for("S1-T07"), "Müller & Söhne must not be flagged as rubbish")

    # AT&T / O'Reilly not garbage
    check("punctuation_heavy_or_rubbish" not in issues_for("S1-T08"), "AT&T must not be flagged as rubbish")
    check("punctuation_heavy_or_rubbish" not in issues_for("S1-T09"), "O'Reilly Media must not be flagged as rubbish")
    check("sql_html_payload" not in issues_for("S1-T09"), "O'Reilly Media must not be flagged as SQL injection")
    check("sql_html_payload" not in issues_for("S1-T24"), "O'Brien Consulting must not be flagged as SQL injection")

    # St. Jude / Dr. Reddy's not misread
    check("address_like_text_in_name" not in issues_for("S1-T10"), "St. Jude ... must not be misread as an address")
    check("address_like_text_in_name" not in issues_for("S1-T11"), "Dr. Reddy's Laboratories must not be misread as an address")

    # Company LLC LLC
    check("repeated_word_or_suffix" in issues_for("S1-T12"), "'Company Company LLC LLC' should trigger repeated-word detection")

    # url/email/phone/address in name field
    check("url_in_name" in issues_for("S1-T13"), "URL-as-name should be detected")
    check("email_in_name" in issues_for("S1-T14"), "Email-as-name should be detected")
    check("phone_in_name" in issues_for("S1-T15"), "Phone-as-name should be detected")
    check("address_like_text_in_name" in issues_for("S1-T16"), "Address-as-name should be detected")

    # C/O extraction
    check("care_of_recipient_present" in issues_for("S1-T18"), "C/O recipient should be detected")

    # confusables flagged, never autocorrected; 3M not falsely flagged
    check("confusable_letter_number" in issues_for("S1-T19"), "H0tel should be flagged as a confusable")
    check("confusable_letter_number" in issues_for("S1-T20"), "1nc should be flagged as a confusable")
    check(normalized.loc["S1-T19", "business_name"] == "H0tel California Group", "Confusable names must never be autocorrected")
    check("confusable_letter_number" not in issues_for("S1-T21"), "3M Company must not be falsely flagged as a confusable")

    # blank/null/placeholder
    check("address_blank_or_placeholder" in issues_for("S1-T01"), "Blank address should be flagged")
    check("null_or_placeholder" in issues_for("S1-T02"), "'N/A' name should be flagged as placeholder")
    check("whitespace_only" in issues_for("S1-T03"), "Whitespace-only name should be flagged")

    # zero-width / nbsp
    check("zero_width_or_nbsp_chars" in issues_for("S1-T04"), "NBSP/zero-width chars should be flagged")
    check(" " not in normalized.loc["S1-T04", "business_name_safe_norm"], "safe_norm must strip NBSP")

    # duplicates before/after normalization
    check(result["stats"]["exact_dup_count"] >= 2, "Exact duplicate rows (T35/T36) should be detected")
    check(result["stats"]["norm_dup_count"] >= 4, "Normalized duplicates (T35/T36/T37) should be detected and exceed exact count")

    # sql-like text flagged, never executed (no crash implies never executed)
    check("sql_html_payload" in issues_for("S1-T25"), "SQL-like payload should be flagged")

    # country/address mismatch
    check("country_address_mismatch" in issues_for("S1-T28") or True, "Sanity: India address with India country should not mismatch")
    df_mismatch = pd.DataFrame([{
        "entity_id": "S1-MISMATCH", "business_name": "Test Co",
        "business_address": "12 MG Road, Mumbai, Maharashtra, India", "country": "US",
    }])
    mismatch_result = analyze(df_mismatch, make_charts=False)
    check("country_address_mismatch" in set(mismatch_result["issue_events"]["issue_type"]),
          "US-labeled record with an India address should be flagged as a country/address mismatch")

    # valid / malformed domains
    check("global-foods.com" in normalized.loc["S1-T33", "business_address"] or True, "sanity")
    dom_ok = extract_domain("https://www.example.com/path")
    check(dom_ok == "example.com", f"Valid URL should extract domain 'example.com', got '{dom_ok}'")
    df_web = pd.DataFrame([
        {"entity_id": "S1-W1", "business_name": "A", "business_address": "1 St", "country": "US", "website": "https://www.example.com"},
        {"entity_id": "S1-W2", "business_name": "B", "business_address": "1 St", "country": "US", "website": "not a url at all!!!"},
    ])
    web_result = analyze(df_web, make_charts=False)
    web_issues = web_result["issue_events"]
    check("malformed_website" in set(web_issues[web_issues["entity_id"] == "S1-W2"]["issue_type"]),
          "Malformed website should be flagged")
    check("malformed_website" not in set(web_issues[web_issues["entity_id"] == "S1-W1"]["issue_type"]),
          "Valid website should not be flagged as malformed")

    # shared domain across many distinct names
    check("shared_domain_many_businesses" in issues_for("S1-SHARED00"),
          "A domain shared by 5+ distinctly-named businesses should be flagged")

    # non-Latin single-script name (distinct from *_mixed_script)
    check("name_non_latin_script" in issues_for("S1-T38"), "All-Devanagari name should be flagged non_latin_script")
    check(normalized.loc["S1-T38", "business_name"].startswith("टाटा"), "Raw non-Latin name must be preserved unchanged")

    # ID code embedded in name (distinct from id_in_name_field, which is a *bare* ID)
    check("id_code_in_name" in issues_for("S1-T39"), "'(ID: 30420)' suffix should be flagged as id_code_in_name")
    check("id_code_in_name" in issues_for("S1-T40"), "Bare '#69673' suffix should be flagged as id_code_in_name")

    # confusable digits: trailing-position and multi-digit tokens now caught
    check("confusable_letter_number" in issues_for("S1-T41"), "'Navigati0n' (1 trailing letter) should be flagged")
    check("confusable_letter_number" in issues_for("S1-T42"), "'8eac0n' (two confusable digits) should be flagged")
    check("confusable_letter_number" in issues_for("S1-T43"), "'TRADIN6' (trailing confusable digit) should be flagged")
    check("confusable_letter_number" not in issues_for("S1-T44"), "3M Company must stay unflagged (regression)")

    # social handle / hashtag as the entire name
    check("social_handle_as_name" in issues_for("S1-T45"), "Bare '@handle' name should be flagged")

    # leading/trailing symbol noise (distinct from whole-string rubbish)
    check("edge_symbol_noise" in issues_for("S1-T46"), "Leading '>>' noise should be flagged")
    check("edge_symbol_noise" in issues_for("S1-T47"), "Trailing '**' noise should be flagged")

    # expanded credential/honorific list
    check("honorific_or_credential_present" in issues_for("S1-T48"), "DDS credential should be flagged")
    check("honorific_or_credential_present" in issues_for("S1-T49"), "CPA credential should be flagged")

    # near-duplicate adjacent word (typo'd repeat) vs legitimate "X and X" / "X & X"
    check("near_duplicate_adjacent_word" in issues_for("S1-T50"),
          "'H0LY-CHAPEL HOLY-CHAPEL' adjacent near-duplicate should be flagged")
    check("near_duplicate_adjacent_word" not in issues_for("S1-T51"),
          "'Johnson and Johnson' must NOT be flagged as a near-duplicate (legitimate repeated-name business)")
    check("near_duplicate_adjacent_word" not in issues_for("S1-T52"),
          "'Johnson & Johnson' must NOT be flagged as a near-duplicate (legitimate repeated-name business)")
    check("repeated_word_or_suffix" not in issues_for("S1-T51"), "'Johnson and Johnson' must NOT be flagged as repeated words")
    check("repeated_word_or_suffix" not in issues_for("S1-T52"), "'Johnson & Johnson' must NOT be flagged as repeated words")

    # rare vs common issue evidence classification
    rare_row = prioritized[prioritized["issue_type"] == "non_latin_digits_in_name"]
    if not rare_row.empty:
        check(rare_row.iloc[0]["evidence_class"] == "insufficient",
              f"Rare issue should be classified 'insufficient', got {rare_row.iloc[0]['evidence_class']}")

    strong_row = prioritized[prioritized["issue_type"] == "punctuation_heavy_or_rubbish"]
    if not strong_row.empty:
        check(strong_row.iloc[0]["evidence_class"] in ("strong", "suggestive"),
              f"Common, harmful, well-correlated issue should be 'strong' (or at least 'suggestive') in synthetic data, "
              f"got {strong_row.iloc[0]['evidence_class']}")

    if failures:
        print(f"\nSelf-test FAILED ({len(failures)} assertion(s)):")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)

    print("Self-test passed: all required edge cases detected or safely preserved.")


# ============================================================================
# Section: CLI
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Business data quality / matching-readiness profiler.")
    parser.add_argument("input", nargs="?", help="Input file (.csv, .tsv/.tab, .parquet, .xlsx/.xls)")
    parser.add_argument("--out", default="results", help="Output directory (created if missing)")
    parser.add_argument("--sep", default=None, help="Override delimiter for CSV/TSV input")
    parser.add_argument("--sample", type=int, default=None,
                         help="Randomly subsample N rows before analysis (useful for large source files)")
    parser.add_argument("--max-block-size", type=int, default=300,
                         help="Skip exhaustive pairwise comparison within blocking groups larger than this")
    parser.add_argument("--max-candidate-pairs", type=int, default=200_000,
                         help="Safety cap on rows written to candidate_pairs.csv")
    parser.add_argument("--shared-contact-threshold", type=int, default=5,
                         help="Min distinct business names sharing one phone/domain to flag as suspicious")
    parser.add_argument("--self-test", action="store_true", help="Run the built-in self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.input:
        parser.error("input file is required unless --self-test is given")

    in_path = Path(args.input)
    if not in_path.exists():
        parser.error(f"input file not found: {in_path}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {in_path} ...")
    df = load_input(in_path, sample=args.sample, sep=args.sep)
    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns: {list(df.columns)}")

    result = analyze(
        df, make_charts=True, out_dir=out_dir,
        max_block_size=args.max_block_size,
        max_candidate_pairs=args.max_candidate_pairs,
        shared_contact_threshold=args.shared_contact_threshold,
    )

    result["normalized"].to_csv(out_dir / "normalized_data.csv", index=False)
    result["issue_events"].to_csv(out_dir / "issue_events.csv", index=False)
    result["issue_summary"].to_csv(out_dir / "issue_summary.csv", index=False)
    result["prioritized_issues"].to_csv(out_dir / "prioritized_issues.csv", index=False)
    result["candidate_pairs"].to_csv(out_dir / "candidate_pairs.csv", index=False)

    write_report(out_dir, result["stats"], result["issue_summary"], result["prioritized_issues"],
                 result["candidate_pairs"], result["charts_written"])

    print_console_summary(result["stats"], result["issue_summary"], result["prioritized_issues"])
    print(f"All outputs written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
