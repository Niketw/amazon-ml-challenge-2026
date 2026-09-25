"""Phone-candidate extraction and validation, shared by name and address text.

Regex finds candidate phone-like substrings; `phonenumbers` (a local,
deterministic library) validates/formats them. The `country` column is used
only as a region hint, and only when it maps to an ISO alpha-2 code via
`pycountry` (itself a local, static dataset) — never a hard-coded
country-name table. Nothing is fabricated: a candidate that doesn't validate
stays out of the E.164 list but is preserved in the candidates list.
"""

from __future__ import annotations

from functools import lru_cache

import phonenumbers
import pycountry
import regex

_PHONE_CANDIDATE_RE = regex.compile(r"(?<!\d)(\+?\(?\d[\d\-\.\s\(\)]{5,}\d)(?!\d)")
_MIN_DIGITS = 7
_MAX_DIGITS = 15


@lru_cache(maxsize=None)
def country_to_region(country: str | None) -> str | None:
    """Best-effort, local, deterministic country-string -> ISO alpha-2 code."""
    if not country or not country.strip():
        return None
    name = country.strip()
    try:
        matches = pycountry.countries.search_fuzzy(name)
    except LookupError:
        return None
    if not matches:
        return None
    return matches[0].alpha_2


def find_phone_candidates(text: str) -> list[str]:
    if not text:
        return []
    out = []
    for m in _PHONE_CANDIDATE_RE.finditer(text):
        raw = m.group(1)
        digit_count = sum(ch.isdigit() for ch in raw)
        if _MIN_DIGITS <= digit_count <= _MAX_DIGITS:
            out.append(raw.strip())
    return out


def extract_phone_info(name_text: str, address_text: str, country: str | None) -> dict:
    candidates: list[str] = []
    for text in (name_text, address_text):
        candidates.extend(find_phone_candidates(text))
    # de-dup, preserve order
    seen = set()
    deduped_candidates = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            deduped_candidates.append(c)

    if not deduped_candidates:
        return {
            "phone_candidates": [],
            "phone_e164": [],
            "phone_parse_status": "no_candidates",
        }

    region = country_to_region(country)
    e164_seen = set()
    e164: list[str] = []
    for cand in deduped_candidates:
        try:
            num = phonenumbers.parse(cand, region)
            if phonenumbers.is_valid_number(num):
                formatted = phonenumbers.format_number(
                    num, phonenumbers.PhoneNumberFormat.E164
                )
                if formatted not in e164_seen:
                    e164_seen.add(formatted)
                    e164.append(formatted)
        except phonenumbers.NumberParseException:
            continue

    status = "parsed" if e164 else "unparseable"
    return {
        "phone_candidates": deduped_candidates,
        "phone_e164": e164,
        "phone_parse_status": status,
    }
