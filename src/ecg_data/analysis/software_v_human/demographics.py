"""Normalize, stream-aggregate, and export ECG cohort demographics (age, sex, race)."""

import bisect
import csv
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ecg_data.analysis.software_v_human.edits import SOURCE_NAMES
from ecg_data.analysis.software_v_human.statistics import (
    DAYS_PER_YEAR,
    format_ci_pct,
    format_pct,
    wilson_ci,
)

SEX_COLUMNS = ("Sex", "SexDSC", "SexAssignedAtBirthDSC")
HEEDB_AGE_COLUMN = "AgeAtAcquisition"
HEEDB_RACE_COLUMN = "PatientRace"
HEEDB_METADATA_COLUMNS = (HEEDB_AGE_COLUMN, HEEDB_RACE_COLUMN, *SEX_COLUMNS)

AGH_AGE_FIELD = "PatientAge"
AGH_SEX_FIELD = "Gender"
AGH_RACE_FIELD = "Race"

# Default unit for bare numeric age fields by dataset:
# AGH PatientAge is in years; HEEDB AgeAtAcquisition is in days (Koscova et al., 2026).
AGE_UNITS_BY_SOURCE = {
    "agh": "years",
    "heedb_old": "days",
}
AGE_MIN_YEARS = 0.0
AGE_MAX_YEARS = 120.0
AGE_BIN_SCALE = 10  # Tenths of a year: lossless for integer ages, <= 0.05 yr error for decimals.
HIPAA_TOP_CODED_AGE = 90.0  # HIPAA Safe Harbor top-code for ages >89 / 90+.

SEX_CATEGORIES = ("Female", "Male", "Other")
RACE_CATEGORIES = (
    "White",
    "Black or African American",
    "Asian",
    "Hispanic or Latino",
    "American Indian or Alaska Native",
    "Native Hawaiian or Other Pacific Islander",
    "Multiracial",
    "Other",
)

MISSING_TOKENS = frozenset({
    "",
    "na",
    "n a",
    "nan",
    "none",
    "null",
})

UNKNOWN_TOKENS = frozenset({
    "u",
    "unk",
    "unknown",
    "unavailable",
    "unspecified",
    "unreported",
    "not recorded",
    "not reported",
    "not specified",
    "not available",
    "not given",
    "not stated",
    "not disclosed",
    "not provided",
    "not applicable",
    "declined",
    "patient declined",
    "declined to answer",
    "declined to specify",
    "patient declined to answer",
    "patient declined to specify",
    "patient refused",
    "refused",
    "choose not to disclose",
    "chose not to disclose",
    "prefer not to answer",
    "prefer not to say",
    "unable to obtain",
    "unable to assess",
    "unable to provide",
    "missing",
    "indeterminate",
    "undetermined",
    "no information",
    "asked but unknown",
    "unknown not reported",
    "unknown or not reported",
})

SEX_MAP = {
    "f": "Female",
    "female": "Female",
    "woman": "Female",
    "female f": "Female",
    "m": "Male",
    "male": "Male",
    "man": "Male",
    "male m": "Male",
}

EXPLICIT_OTHER_SEX_TOKENS = frozenset({
    "other",
    "x",
    "non binary",
    "nonbinary",
    "intersex",
})

RACE_MAP = {
    "white": "White",
    "caucasian": "White",
    "white or caucasian": "White",
    "white caucasian": "White",
    "w": "White",
    "white non hispanic": "White",
    "non hispanic white": "White",
    "european": "White",
    "black": "Black or African American",
    "black or african american": "Black or African American",
    "black african american": "Black or African American",
    "african american": "Black or African American",
    "b": "Black or African American",
    "aa": "Black or African American",
    "black non hispanic": "Black or African American",
    "non hispanic black": "Black or African American",
    "african": "Black or African American",
    "asian": "Asian",
    "asian american": "Asian",
    "asian indian": "Asian",
    "chinese": "Asian",
    "japanese": "Asian",
    "korean": "Asian",
    "vietnamese": "Asian",
    "filipino": "Asian",
    "other asian": "Asian",
    "east asian": "Asian",
    "south asian": "Asian",
    "southeast asian": "Asian",
    "a": "Asian",
    "hispanic": "Hispanic or Latino",
    "latino": "Hispanic or Latino",
    "latina": "Hispanic or Latino",
    "latinx": "Hispanic or Latino",
    "hispanic or latino": "Hispanic or Latino",
    "hispanic latino": "Hispanic or Latino",
    "hispanic or spanish origin": "Hispanic or Latino",
    "spanish": "Hispanic or Latino",
    "h": "Hispanic or Latino",
    "american indian": "American Indian or Alaska Native",
    "alaska native": "American Indian or Alaska Native",
    "american indian or alaska native": "American Indian or Alaska Native",
    "american indian alaska native": "American Indian or Alaska Native",
    "american indian or native american": "American Indian or Alaska Native",
    "native american": "American Indian or Alaska Native",
    "indigenous": "American Indian or Alaska Native",
    "ai an": "American Indian or Alaska Native",
    "native hawaiian": "Native Hawaiian or Other Pacific Islander",
    "pacific islander": "Native Hawaiian or Other Pacific Islander",
    "native hawaiian or other pacific islander": "Native Hawaiian or Other Pacific Islander",
    "native hawaiian other pacific islander": "Native Hawaiian or Other Pacific Islander",
    "native hawaiian or pacific islander": "Native Hawaiian or Other Pacific Islander",
    "native hawaiian pacific islander": "Native Hawaiian or Other Pacific Islander",
    "other pacific islander": "Native Hawaiian or Other Pacific Islander",
    "hawaiian": "Native Hawaiian or Other Pacific Islander",
    "nhpi": "Native Hawaiian or Other Pacific Islander",
    "nhopi": "Native Hawaiian or Other Pacific Islander",
    "multiracial": "Multiracial",
    "multi racial": "Multiracial",
    "multiple": "Multiracial",
    "multiple races": "Multiracial",
    "two or more": "Multiracial",
    "two or more races": "Multiracial",
    "more than one race": "Multiracial",
    "mixed": "Multiracial",
    "mixed race": "Multiracial",
    "other": "Other",
    "other race": "Other",
    "some other race": "Other",
    "other not listed": "Other",
    "o": "Other",
}

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_AGE_WITH_UNIT = re.compile(
    r"^([+-]?\d+(?:\.\d+)?)\s*"
    r"(y|yr|yrs|year|years|m|mo|mos|month|months|w|wk|wks|week|weeks|d|day|days)\.?$",
    re.IGNORECASE,
)
_AGE_TOP_CODE = re.compile(
    r"^(?:(?:>|>=)\s*89(?:\.0+)?|>=\s*90(?:\.0+)?|89\+|90\+)$",
    re.IGNORECASE,
)

RAW_EXPORT_LIMIT = 100
INVALID_EXPORT_LIMIT = 20


def _canonical_key(text: str) -> str:
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def clean_text(value) -> str | None:
    """Return stripped text for non-empty values, or None for nulls, blanks, and NaNs."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return str(value)
    text = str(value).strip()
    if not text:
        return None
    key = _canonical_key(text)
    if key in MISSING_TOKENS:
        return None
    return text


def normalize_sex(value) -> tuple[str | None, str | None, bool]:
    """Map raw sex text to (category, cleaned_raw, is_unmapped).

    Returns (None, None, False) when empty/missing and ("unknown", raw, False) for
    explicit unknown/declined strings.
    """
    raw = clean_text(value)
    if raw is None:
        return None, None, False
    key = _canonical_key(raw)
    if key in UNKNOWN_TOKENS:
        return "unknown", raw, False
    if key in SEX_MAP:
        return SEX_MAP[key], raw, False
    if key in EXPLICIT_OTHER_SEX_TOKENS:
        return "Other", raw, False
    return "Other", raw, True


def coalesce_sex(*values) -> str | None:
    """Return the first non-empty sex value across candidate columns.

    Prefers a known sex value when an earlier column contains an explicit unknown
    placeholder; returns None when all candidate columns are missing or empty.
    """
    first_non_empty = None
    for value in values:
        category, raw, _ = normalize_sex(value)
        if raw is None:
            continue
        if category != "unknown":
            return raw
        if first_non_empty is None:
            first_non_empty = raw
    return first_non_empty


def _normalize_race_token(token: str) -> tuple[str | None, bool]:
    """Map one race token to (category_or_unknown, is_unmapped)."""
    key = _canonical_key(token)
    if not key or key in MISSING_TOKENS:
        return None, False
    if key in UNKNOWN_TOKENS:
        return "unknown", False
    if key in RACE_MAP:
        return RACE_MAP[key], False
    return "Other", True


def normalize_race(value) -> tuple[str | None, str | None, bool]:
    """Map raw race text to (category, cleaned_raw, is_unmapped).

    Splits semicolon-delimited multi-value entries (used in HEEDB PatientRace),
    ignoring unknown/declined tokens when a known race is present and mapping
    two or more distinct known categories to Multiracial.
    """
    raw = clean_text(value)
    if raw is None:
        return None, None, False
    if ";" not in raw:
        category, unmapped = _normalize_race_token(raw)
        return category, raw, unmapped

    categories = set()
    saw_unknown = False
    any_unmapped = False
    for part in raw.split(";"):
        category, unmapped = _normalize_race_token(part)
        if category is None:
            continue
        if category == "unknown":
            saw_unknown = True
            continue
        categories.add(category)
        any_unmapped = any_unmapped or unmapped

    if not categories:
        return ("unknown", raw, False) if saw_unknown else (None, None, False)
    if len(categories) == 1:
        return next(iter(categories)), raw, any_unmapped
    return "Multiracial", raw, any_unmapped


def parse_age(value, *, default_unit: str = "years") -> tuple[float | None, str, str | None]:
    """Parse age in years into (age_years, status, cleaned_raw).

    default_unit ('years' or 'days') applies to bare numeric values; explicit
    string units (e.g. '65 years', '30 days') and HIPAA top-codes ('>89', '90+')
    take precedence. status is 'valid', 'missing', or 'invalid'.
    """
    if default_unit not in ("years", "days"):
        raise ValueError(f"Unsupported default_unit: {default_unit!r}")

    if value is None or isinstance(value, bool):
        return None, "missing", None

    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        if math.isnan(numeric):
            return None, "missing", None
        if not math.isfinite(numeric):
            return None, "invalid", str(value)
        years = numeric / DAYS_PER_YEAR if default_unit == "days" else numeric
        if not (AGE_MIN_YEARS <= years <= AGE_MAX_YEARS):
            return None, "invalid", str(value)
        return years, "valid", str(value)

    raw = clean_text(value)
    if raw is None:
        return None, "missing", None
    if _canonical_key(raw) in UNKNOWN_TOKENS:
        return None, "missing", None

    years = _parse_age_string(raw, default_unit=default_unit)
    if years is None or not math.isfinite(years) or not (AGE_MIN_YEARS <= years <= AGE_MAX_YEARS):
        return None, "invalid", raw
    return years, "valid", raw


def _parse_age_string(raw: str, *, default_unit: str = "years") -> float | None:
    try:
        numeric = float(raw)
        return numeric / DAYS_PER_YEAR if default_unit == "days" else numeric
    except ValueError:
        pass

    match = _AGE_WITH_UNIT.match(raw)
    if match:
        amount = float(match.group(1))
        unit = match.group(2).lower()
        if unit.startswith("y"):
            return amount
        if unit.startswith("m"):
            return amount / 12.0
        if unit.startswith("w"):
            return amount * 7.0 / DAYS_PER_YEAR
        return amount / DAYS_PER_YEAR

    if _AGE_TOP_CODE.match(raw):
        return HIPAA_TOP_CODED_AGE
    return None


def _quantiles_from_bins(bins: Counter, probabilities=(0.25, 0.50, 0.75)):
    """Compute linear-interpolated quantiles from scaled integer age bins."""
    total = sum(bins.values())
    if total == 0:
        return tuple(None for _ in probabilities)

    ordered = sorted(bins.items())
    values = [key / AGE_BIN_SCALE for key, _ in ordered]
    cumulative = []
    running = 0
    for _, count in ordered:
        running += count
        cumulative.append(running)

    def at_rank(rank: int) -> float:
        return values[bisect.bisect_right(cumulative, rank)]

    quantiles = []
    for prob in probabilities:
        pos = prob * (total - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        v_lo = at_rank(lo)
        v_hi = at_rank(hi)
        quantiles.append(v_lo + (pos - lo) * (v_hi - v_lo))
    return tuple(quantiles)


@dataclass
class _SourceDemographics:
    age_unit: str = "years"
    included: int = 0
    age_n: int = 0
    age_missing: int = 0
    age_invalid: int = 0
    age_mean: float = 0.0
    age_m2: float = 0.0
    age_min: float | None = None
    age_max: float | None = None
    age_bins: Counter = field(default_factory=Counter)
    age_invalid_examples: Counter = field(default_factory=Counter)
    sex_known: int = 0
    sex_missing: int = 0
    sex_unknown: int = 0
    sex_categories: Counter = field(default_factory=Counter)
    sex_raw: Counter = field(default_factory=Counter)
    sex_unmapped: Counter = field(default_factory=Counter)
    race_known: int = 0
    race_missing: int = 0
    race_unknown: int = 0
    race_categories: Counter = field(default_factory=Counter)
    race_raw: Counter = field(default_factory=Counter)
    race_unmapped: Counter = field(default_factory=Counter)

    def add(self, age, sex, race):
        self.included += 1
        self._add_age(age)
        self._add_sex(sex)
        self._add_race(race)

    def _add_age(self, value):
        age_years, status, raw = parse_age(value, default_unit=self.age_unit)
        if status == "missing":
            self.age_missing += 1
            return
        if status == "invalid":
            self.age_invalid += 1
            if raw is not None:
                self.age_invalid_examples[raw] += 1
            return

        self.age_n += 1
        delta = age_years - self.age_mean
        self.age_mean += delta / self.age_n
        self.age_m2 += delta * (age_years - self.age_mean)
        self.age_min = age_years if self.age_min is None else min(self.age_min, age_years)
        self.age_max = age_years if self.age_max is None else max(self.age_max, age_years)
        self.age_bins[int(round(age_years * AGE_BIN_SCALE))] += 1

    def _add_sex(self, value):
        category, raw, unmapped = normalize_sex(value)
        if category is None:
            self.sex_missing += 1
            return
        self.sex_raw[raw] += 1
        if category == "unknown":
            self.sex_unknown += 1
            return
        self.sex_known += 1
        self.sex_categories[category] += 1
        if unmapped:
            self.sex_unmapped[raw] += 1

    def _add_race(self, value):
        category, raw, unmapped = normalize_race(value)
        if category is None:
            self.race_missing += 1
            return
        self.race_raw[raw] += 1
        if category == "unknown":
            self.race_unknown += 1
            return
        self.race_known += 1
        self.race_categories[category] += 1
        if unmapped:
            self.race_unmapped[raw] += 1

    def summarize(self) -> dict:
        q1, median, q3 = _quantiles_from_bins(self.age_bins)
        mean = self.age_mean if self.age_n else None
        sd = math.sqrt(self.age_m2 / (self.age_n - 1)) if self.age_n >= 2 else None
        return {
            "included": self.included,
            "age": {
                "n": self.age_n,
                "missing": self.age_missing,
                "invalid": self.age_invalid,
                "coverage": wilson_ci(self.age_n, self.included),
                "median": median,
                "q1": q1,
                "q3": q3,
                "mean": mean,
                "sd": sd,
                "min": self.age_min,
                "max": self.age_max,
                "invalid_examples": dict(self.age_invalid_examples.most_common(INVALID_EXPORT_LIMIT)),
            },
            "sex": {
                "n": self.sex_known,
                "missing": self.sex_missing,
                "unknown": self.sex_unknown,
                "coverage": wilson_ci(self.sex_known, self.included),
                "categories": {
                    cat: wilson_ci(self.sex_categories[cat], self.sex_known)
                    for cat in SEX_CATEGORIES
                },
                "raw_counts": dict(self.sex_raw.most_common(RAW_EXPORT_LIMIT)),
                "unmapped_counts": dict(self.sex_unmapped.most_common(RAW_EXPORT_LIMIT)),
            },
            "race": {
                "n": self.race_known,
                "missing": self.race_missing,
                "unknown": self.race_unknown,
                "coverage": wilson_ci(self.race_known, self.included),
                "categories": {
                    cat: wilson_ci(self.race_categories[cat], self.race_known)
                    for cat in RACE_CATEGORIES
                },
                "raw_counts": dict(self.race_raw.most_common(RAW_EXPORT_LIMIT)),
                "unmapped_counts": dict(self.race_unmapped.most_common(RAW_EXPORT_LIMIT)),
            },
        }


class DemographicCounts:
    """Stream-aggregate per-ECG age, sex, and race summaries without storing records."""

    def __init__(self):
        self._sources = {}

    def add(self, source: str, *, age, sex, race):
        if source not in SOURCE_NAMES:
            return
        bucket = self._sources.get(source)
        if bucket is None:
            bucket = _SourceDemographics(age_unit=AGE_UNITS_BY_SOURCE[source])
            self._sources[source] = bucket
        bucket.add(age, sex, race)

    def summarize(self) -> dict:
        return {
            source: self._sources[source].summarize()
            for source in SOURCE_NAMES
            if source in self._sources
        }


def _fmt_float(value):
    return "" if value is None else f"{value:.2f}"


def write_demographics_csv(demographics: dict, tables_dir: Path):
    """Write normalized demographic summaries and raw value audit tables."""
    if not demographics:
        return

    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    raw_rows = []
    for source, name in SOURCE_NAMES.items():
        block = demographics.get(source)
        if not block:
            continue

        age = block["age"]
        summary_rows.append({
            "dataset": name,
            "variable": "age",
            "category": "years",
            "k": "",
            "n": age["n"],
            "included": block["included"],
            "pct": "",
            "ci_low_pct": "",
            "ci_high_pct": "",
            "ehj_pct": "",
            "median": _fmt_float(age["median"]),
            "q1": _fmt_float(age["q1"]),
            "q3": _fmt_float(age["q3"]),
            "mean": _fmt_float(age["mean"]),
            "sd": _fmt_float(age["sd"]),
            "missing": age["missing"],
            "unknown": "",
            "invalid": age["invalid"],
        })

        for var, categories, normalize_fn in (
            ("sex", SEX_CATEGORIES, normalize_sex),
            ("race", RACE_CATEGORIES, normalize_race),
        ):
            section = block[var]
            for cat in categories:
                ci = section["categories"][cat]
                pct, lo, hi = format_ci_pct(ci)
                summary_rows.append({
                    "dataset": name,
                    "variable": var,
                    "category": cat,
                    "k": ci["k"],
                    "n": ci["n"],
                    "included": block["included"],
                    "pct": pct,
                    "ci_low_pct": lo,
                    "ci_high_pct": hi,
                    "ehj_pct": format_pct(ci["k"], ci["n"]) if ci["n"] else "",
                    "median": "",
                    "q1": "",
                    "q3": "",
                    "mean": "",
                    "sd": "",
                    "missing": section["missing"],
                    "unknown": section["unknown"],
                    "invalid": "",
                })
            for raw_value, count in section.get("raw_counts", {}).items():
                mapped, _, unmapped = normalize_fn(raw_value)
                label = f"{mapped} (unmapped)" if unmapped else (mapped or "missing")
                raw_rows.append({
                    "dataset": name,
                    "variable": var,
                    "raw_value": raw_value,
                    "normalized_category": label,
                    "count": count,
                })

    summary_fields = [
        "dataset", "variable", "category", "k", "n", "included",
        "pct", "ci_low_pct", "ci_high_pct", "ehj_pct",
        "median", "q1", "q3", "mean", "sd",
        "missing", "unknown", "invalid",
    ]
    with (tables_dir / "table_demographics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    if raw_rows:
        raw_fields = ["dataset", "variable", "raw_value", "normalized_category", "count"]
        with (tables_dir / "table_demographics_raw.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=raw_fields)
            writer.writeheader()
            writer.writerows(raw_rows)
