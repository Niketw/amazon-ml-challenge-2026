# Clean Data — Field Reference

This describes the six processed parquet files produced by [`preprocessing.py`](../preprocessing.py):

```
data/processed/train_source1.parquet
data/processed/train_source2.parquet
data/processed/train_source3.parquet
data/processed/test_source1.parquet
data/processed/test_source2.parquet
data/processed/test_source3.parquet
```

All six files share the **same 37 columns**, in the same order. Nothing here is a
candidate, score, cluster, or match — this is cleaned, model-ready source data only.
Every column is stored as a string (JSON-encoded where the value is a list); there
are no numeric or boolean columns.

Row counts (one row per original input row, same order, same `entity_id`s):

| File | Rows |
|---|---|
| train_source1 | 2,206,821 |
| train_source2 | 5,034,616 |
| train_source3 | 5,285,603 |
| test_source1 | 1,732,544 |
| test_source2 | 4,887,273 |
| test_source3 | 5,082,316 |

`country` is an open-set string (observed values include `US`, `India`, `France`);
nothing in the pipeline branches on a specific country value.

---

## 1. Official columns (never modified)

These four are copied through **byte-for-byte identical** to the original input.
`entity_id` is read as plain text so leading zeros / large numbers are never
corrupted, and it is never regenerated, retyped, or deduplicated.

| Column | Meaning |
|---|---|
| `entity_id` | The original immutable ID (e.g. `S1-377745466`). |
| `business_name` | Original business name, unchanged. |
| `business_address` | Original address string, unchanged. |
| `country` | Original country string, unchanged. |

---

## 2. Raw copies

Exact duplicates of the two free-text official columns, kept alongside the derived
fields so downstream code never has to touch the official columns directly.

| Column | Meaning |
|---|---|
| `business_name_raw` | Exact copy of `business_name`. |
| `business_address_raw` | Exact copy of `business_address`. |

---

## 3. Name normalization

| Column | Meaning |
|---|---|
| `name_script` | Dominant Unicode script detected in the name (`Latin`, `Devanagari`, `Tamil`, `Telugu`, `Kannada`, `Gujarati`, `Bengali`, `Malayalam`, `Oriya`, `Gurmukhi`, `Common` for scriptless text like pure digits, etc.). |
| `business_name_latin` | Latin-script transliteration of the name. Uses Aksharamukha for the Indic scripts it supports, Unidecode as the deterministic fallback for everything else (including already-Latin text, to fold accents). Diacritics are kept (e.g. `rāma`, not `rama`) — this is a faithful transliteration, not the matching form. |
| `business_name_norm` | The main human-readable **normalized name**, in whatever script the original name was in. Unicode-cleaned, `&`→`and`, terminal legal designator expanded to its canonical long form when known, lowercased, non-semantic punctuation stripped. This is the field to use for name matching. |
| `name_expanded` | Always identical to `business_name_norm` (same value, kept as its own column because the handoff spec asks for both names). |
| `name_core` | Same as `business_name_norm` but with the terminal legal designator removed entirely (e.g. `"b retail incorporated"` → `"b retail"`). |

**Important nuance for non-Latin names:** `business_name_norm`/`name_core` stay in the
*original script* — they are not transliterated. Only `business_name_latin` is
Latin. So for a Devanagari name, `business_name_norm` is still Devanagari text
(cleaned/whitespace-normalized), and legal-designator detection (§4) does not fire
on it, because the designator vocabulary is Latin-script only. That is intentional:
we never invent an English legal-form for a name we can't confidently read as
containing one.

**Example — English name with a designator (`train_source1`, `S1-377745466`):**
```
business_name              = "B+ Retail Inc"
business_name_norm         = "b retail incorporated"
name_core                  = "b retail"
```

**Example — Devanagari name (`train_source2`, `S2-166376419`):**
```
business_name        = "राम मार्केटिंग प्राइवेट लिमिटेड"
business_name_norm   = "राम मार्केटिंग प्राइवेट लिमिटेड"   (unchanged script)
business_name_latin  = "rāma mārkēṭiṁga prāivēṭa limiṭēḍa"
name_script           = "Devanagari"
```

---

## 4. Legal designator fields

Detection is broad (uses `cleanco`'s bundled international legal-form vocabulary,
~65 countries' worth of suffixes); canonicalization to a long form is narrow — it
only fires for a curated, explicitly-unambiguous set defined in
[`preproc/legal_designators.yml`](../preproc/legal_designators.yml). A designator is
only ever recognized at the very *end* of the name, and matching there is
punctuation/spacing-insensitive (`ltd`, `ltd.`, `l.t.d.`, `L T D` all match the same
entry) — punctuation everywhere else in the name is left alone by this step.

| Column | Meaning |
|---|---|
| `legal_designator_raw` | The exact original trailing text that was recognized as a designator (e.g. `"Inc"`, `"P.V.T. L.T.D."`, `"SASU"`). Null if none was detected. |
| `legal_designator_canonical` | The canonical long form, only when the designator is in the curated unambiguous set (e.g. `"incorporated"`, `"private limited"`, `"societe par actions simplifiee unipersonnelle"`). Null if no designator was found, or if one was found but is ambiguous (see below) — never a guess. |
| `legal_designator_status` | One of: `"none_detected"` — no designator at the tail; `"canonical_mapped"` — detected and expanded; `"detected_ambiguous_no_canonical_mapping"` — detected via `cleanco`'s broader vocabulary or a YAML entry explicitly flagged `ambiguous: true` (e.g. `PLLC`, bare `SA`/`AG`/`NV` — short forms that collide with other common meanings), stripped from `name_core` but *not* expanded; `"detected_no_canonical_mapping"` — detected via `cleanco` only, not in our curated list at all. |

Observed distribution in `train_source1` (2.2M rows):
`canonical_mapped` 1,475,272 · `none_detected` 706,344 · `detected_ambiguous_no_canonical_mapping` 25,205.

**Example — ambiguous designator (`train_source1`, `S1-457935815`):**
```
business_name              = "Liberty Family Office PLLC"
name_core                  = "liberty family office"
legal_designator_raw       = "PLLC"
legal_designator_canonical = null
legal_designator_status    = "detected_ambiguous_no_canonical_mapping"
```

**Example — French designator (`test_source1`, `S1-913506265`):**
```
business_name              = "Thermal & Fils SASU"
business_name_norm         = "thermal and fils societe par actions simplifiee unipersonnelle"
legal_designator_raw       = "SASU"
legal_designator_canonical = "societe par actions simplifiee unipersonnelle"
```

---

## 5. Phone fields

Regex finds phone-*shaped* substrings in both the name and address text (before
punctuation is stripped); the `phonenumbers` library then validates/formats each
candidate, using `country` only as a region hint (mapped to an ISO code via
`pycountry`, not a hard-coded lookup table). Nothing is fabricated — a candidate
that fails validation stays in the candidates list but never reaches the E.164 list.

| Column | Meaning |
|---|---|
| `phone_candidates_json` | JSON array of raw substrings that *looked* phone-shaped (may include false positives like ZIP+4 codes — this is a deliberately loose net). |
| `phone_e164_json` | JSON array of candidates that actually validated, formatted as E.164 (e.g. `"+917046208000"`). Empty array if none validated. |
| `phone_parse_status` | `"no_candidates"` (nothing phone-shaped found), `"unparseable"` (candidates found, none validated), or `"parsed"` (at least one candidate validated). |

In `train_source1`: `no_candidates` 2,143,356 · `unparseable` 63,125 · `parsed` 340 —
phone numbers embedded in name/address text are rare, as expected.

**Example (`train_source1`, `S1-8328737`):**
```
business_address     = "Gujarat, Surat, D-303, Lake City, Karadva Mo: 7046208000, Karadva, Chorasi, Surat"
phone_candidates_json = ["7046208000"]
phone_e164_json       = ["+917046208000"]
phone_parse_status    = "parsed"
```

---

## 6. Address normalization and parsing

`business_address_norm` and the component columns come from **libpostal**, run via
a persistent worker process bridged into WSL (this repo's pipeline runs on Windows,
where libpostal has no native build — see
[`preproc/address_parser.py`](../preproc/address_parser.py) and
[`preproc/setup_libpostal_wsl.sh`](../preproc/setup_libpostal_wsl.sh)). Component
extraction never invents a value: a field libpostal (or the fallback) can't
confidently identify is left null, not guessed.

| Column | Meaning |
|---|---|
| `address_script` | Dominant Unicode script of the address text. |
| `business_address_latin` | Latin transliteration of the address (same policy as `business_name_latin`). |
| `business_address_norm` | Full, readable, normalized address. When libpostal parsed usable components, this is those components joined in a fixed order (`house, house_number, building, road, unit, po_box, suburb, city_district, city, state_district, state, postcode, country`), lowercased. When parsing produced nothing useful, this is a conservatively cleaned version of the full raw address instead (whitespace/case normalized only — punctuation like `/`, `#`, `-` is deliberately kept, since it can encode unit or house-range info). |
| `address_components_json` | The complete, raw libpostal parse: a JSON array of `{"value": ..., "label": ...}` objects, one per component libpostal found. This is the authoritative record — the individual `address_*` columns below are just a convenience projection of it. |
| `address_expansions_json` | JSON array of libpostal's deterministic address-expansion variants (abbreviation ↔ full form, e.g. `"drive"` ↔ `"dr"`). For downstream matching features, not used to generate matches here. |
| `address_parse_status` | `"libpostal_parsed"` (normal case — 2,206,820 / 2,206,821 rows in train_source1), `"empty_address"` (address field was blank), `"libpostal_parsed_empty_norm_fallback"` (libpostal returned components but none in the fixed join order, so the conservative full-address text was used instead), or `"fallback_conservative_clean_*"` (libpostal returned nothing usable for this one row, or the bridge was unavailable for the whole run — the suffix says which). |

### Component columns

Direct projections of specific libpostal labels (all null if not found):

| Column | libpostal label |
|---|---|
| `address_house` | `house` (named venue/building, e.g. "Empire State Building") |
| `address_house_number` | `house_number` |
| `address_unit` | `unit` |
| `address_po_box` | `po_box` |
| `address_road` | `road` |
| `address_suburb` | `suburb` |
| `address_city_district` | `city_district` |
| `address_city` | `city` |
| `address_state_district` | `state_district` |
| `address_state` | `state` |
| `address_postcode` | `postcode` |
| `address_country` | `country` (the country token *parsed out of the address text itself*, if present — a separate signal from the official `country` column) |
| `address_building` | **Always null.** libpostal has no distinct "building" label (it folds that concept into `house`), so this is never guessed. |

**Example — US address (`train_source1`, `S1-377745466`):**
```
business_address      = "1712 Montebello Avenue, Phoenix, AZ"
business_address_norm = "1712, montebello avenue, phoenix, az"
address_house_number  = "1712"
address_road          = "montebello avenue"
address_city          = "phoenix"
address_state         = "az"
```

**Example — French address (`test_source1`, `S1-913506265`):**
```
business_address      = "20 Rue Parmentier, Dunkerque, Hauts-de-France"
business_address_norm = "20, rue parmentier, dunkerque, hauts-de-france"
address_road          = "rue parmentier"
address_city          = "dunkerque"
address_state         = "hauts-de-france"
```

libpostal is a statistical parser and does occasionally mis-tag messy addresses
(e.g. tagging a sub-locality description as `house_number`) — those mistakes are
passed through honestly rather than corrected with hand-written heuristics, in
keeping with "no fabricated values."

---

## 7. Combined field

| Column | Meaning |
|---|---|
| `text_norm` | `business_name_norm + "\|" + business_address_norm`. A deterministic concatenation for later feature generation only — not used to generate any matches in this stage. |

---

## Script distribution (train sources)

For context — how much of the data is non-Latin script, by source:

| Source | Latin | Devanagari | Telugu | Kannada | Tamil | Gujarati | Bengali | Malayalam | Oriya | Gurmukhi | Common |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train_source1 | 2,206,821 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| train_source2 | 4,568,872 | 264,239 | 38,673 | 36,584 | 33,162 | 30,353 | 30,163 | 18,475 | 7,362 | 6,539 | 194 |
| train_source3 | 5,022,977 | 148,343 | 21,731 | 20,833 | 18,775 | 16,928 | 17,114 | 10,536 | 4,088 | 3,855 | 423 |

`test_source1` country breakdown: India 809,986 · US 663,106 · France 259,452 (all
names in that source happen to be Latin script; France appears only in the test
sources, as `SARL`/`SAS`/`SASU`-style names).

---

## 8. Ground truth (`train_ground_truth.tsv`)

```
data/processed/train_ground_truth.tsv
```

A **byte-for-byte identical copy** of the original `data/train/train_ground_truth.tsv`
— preprocessing never reads, uses, or alters this file (labels must never influence
normalization/mapping decisions, per the handoff contract). It is copied through
purely so the training labels sit next to the cleaned sources.

It is a separate 2-column TSV, *not* part of the six source parquet files, and it
only exists for `train` (there is no ground truth for `test`):

| Column | Meaning |
|---|---|
| `source1_entity_id` | An `entity_id` from `train_source1`. One row per Source-1 entity — 2,206,821 rows, matching `train_source1` exactly. |
| `matched_entity_ids` | Comma-separated list of the `entity_id`s (from `train_source2` and/or `train_source3`) that refer to the same real-world business as that Source-1 entity. Empty for 123,247 rows (that Source-1 entity has no known match in Source-2/3). |

Match-count distribution across the 2,206,821 rows: min 0, 25th pct 2, median 3,
75th pct 5, max 11, mean ≈3.46 matches per Source-1 entity (counting only the
non-empty rows' targets).

**Example:**
```
source1_entity_id   = "S1-965667"
matched_entity_ids  = "S2-681193310,S2-743505751,S3-775321672,S3-11291185,S3-860443364"
```
— this `S1` entity has 2 matches in `train_source2` and 3 in `train_source3`.

---

## Provenance

Full run details (dependency versions, per-file hashes, validation results,
transformations applied) are recorded in `data/processed/manifest.json`, written
by the same run that produced these files.
