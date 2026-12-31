"""Audit AGH OverreaderID and AnalysisSoftwareVersion values against saved pairs.jsonl."""

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from ecg_data.analysis.software_v_human.cohort import (
    POST_HOC_SKIP_PHRASES,
    _matches_skip_phrases,
    _normalize_skip_phrases,
    classification_path,
    read_pairs,
)
from ecg_data.analysis.software_v_human.demographics import clean_text
from ecg_data.analysis.software_v_human.software_overreaders import (
    AGH_OVERREADER_FIELD,
    AGH_SOFTWARE_VERSION_FIELD,
    _clean_identifier,
    physician_label,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_YEAR_RE = re.compile(r"(\d{4})$")

# Non-PHI device/software keys worth inspecting when characterizing unusual versions like NO SERIAL.
_SAFE_CONTEXT_KEY_PARTS = ("version", "software", "device", "cart", "model", "machine", "acquisition")

# Tokens that suggest a placeholder, role, or unrecorded overreader rather than an individual physician.
_PLACEHOLDER_WORDS = frozenset({
    "admin",
    "auto",
    "blank",
    "computer",
    "default",
    "dr",
    "ed",
    "empty",
    "er",
    "fellow",
    "generic",
    "machine",
    "md",
    "misc",
    "missing",
    "na",
    "no",
    "none",
    "null",
    "other",
    "pending",
    "resident",
    "serial",
    "staff",
    "stat",
    "system",
    "temp",
    "test",
    "unassigned",
    "unk",
    "unknown",
})


def _parse_year(edit_date) -> int | None:
    raw = clean_text(edit_date)
    if raw is None:
        return None
    match = _YEAR_RE.search(raw)
    if not match:
        return None
    year = int(match.group(1))
    return year if 1900 <= year < 2030 else None


def _id_format_family(raw: str) -> str:
    if raw.isdigit():
        return "digits"
    if raw.isalpha():
        return "alpha"
    if raw.isalnum():
        return "alnum"
    if any(ch.isalnum() for ch in raw):
        return "mixed"
    return "punct"


def _describe_id(raw: str, *, modal_family: str | None = None) -> tuple[str, list[str]]:
    """Return a non-identifying format tag and any placeholder/outlier flags for an OverreaderID."""
    family = _id_format_family(raw)
    flags = []

    if family == "digits":
        if set(raw) == {"0"}:
            flags.append(f"all_zeros(len={len(raw)})")
        elif len(raw) >= 2 and len(set(raw)) == 1:
            flags.append(f"repeated_digit('{raw[0]}'*{len(raw)})")
    elif family == "punct":
        flags.append("punct_only")

    tokens = _TOKEN_RE.findall(raw.lower())
    hits = sorted(set(tokens) & _PLACEHOLDER_WORDS)
    if hits:
        flags.append("placeholder_word:" + ",".join(hits))

    if modal_family and family != modal_family:
        flags.append(f"non_modal_format({family}!={modal_family})")

    return f"{family}({len(raw)})", flags


def _pct(k: int, n: int) -> str:
    return f"{100.0 * k / n:5.1f}%" if n else "  n/a"


def _year_span(first_year: int | None, last_year: int | None) -> str:
    if first_year is None or last_year is None:
        return "unknown"
    return str(first_year) if first_year == last_year else f"{first_year}-{last_year}"


@dataclass
class _EntityStats:
    retained: int = 0
    edited: int = 0
    factual: int = 0
    preferential: int = 0
    first_year: int | None = None
    last_year: int | None = None
    no_serial: int = 0
    versions: Counter = field(default_factory=Counter)

    def add(self, *, edited: bool, category: str | None, year: int | None, version: str | None):
        self.retained += 1
        if edited:
            self.edited += 1
            if category == "factual":
                self.factual += 1
            elif category == "preferential":
                self.preferential += 1
        if year is not None:
            if self.first_year is None or year < self.first_year:
                self.first_year = year
            if self.last_year is None or year > self.last_year:
                self.last_year = year
        if version is not None:
            self.versions[version] += 1
            if version.upper() == "NO SERIAL":
                self.no_serial += 1


@dataclass
class _VersionAudit:
    retained: int = 0
    edited: int = 0
    factual: int = 0
    preferential: int = 0
    first_year: int | None = None
    last_year: int | None = None
    missing_overreader: int = 0
    overreaders: Counter = field(default_factory=Counter)

    def add(self, *, edited: bool, category: str | None, year: int | None, overreader: str | None):
        self.retained += 1
        if edited:
            self.edited += 1
            if category == "factual":
                self.factual += 1
            elif category == "preferential":
                self.preferential += 1
        if year is not None:
            if self.first_year is None or year < self.first_year:
                self.first_year = year
            if self.last_year is None or year > self.last_year:
                self.last_year = year
        if overreader is None:
            self.missing_overreader += 1
        else:
            self.overreaders[overreader] += 1


@lru_cache(maxsize=1)
def _load_agh_rows(path: Path):
    rows = json.loads(path.read_text())
    out = []
    for row in rows:
        context = {
            k: clean_text(v)
            for k, v in row.items()
            if k not in (AGH_SOFTWARE_VERSION_FIELD, AGH_OVERREADER_FIELD)
            and any(part in k.lower() for part in _SAFE_CONTEXT_KEY_PARTS)
        }
        out.append((
            _parse_year(row.get("EditDate")),
            row.get(AGH_SOFTWARE_VERSION_FIELD),
            row.get(AGH_OVERREADER_FIELD),
            context,
        ))
    return out


def audit_pairs(path: Path, *, target_version="NO SERIAL", post_hoc_skip=POST_HOC_SKIP_PHRASES):
    """Stream retained AGH pairs and audit OverreaderID and AnalysisSoftwareVersion."""
    skip_phrases = _normalize_skip_phrases(post_hoc_skip)
    target_upper = target_version.upper()

    overreaders = defaultdict(_EntityStats)
    missing_overreader_tokens = Counter()
    versions = defaultdict(_VersionAudit)
    missing_version_tokens = Counter()

    target_by_year = defaultdict(Counter)
    target_pref_statements = Counter()
    target_context = defaultdict(Counter)
    retained_total = 0
    missing_files = 0

    def consume(record):
        nonlocal retained_total, missing_files
        if record.get("source") != "agh" or record.get("change") is None:
            return
        if _matches_skip_phrases(record, skip_phrases):
            return

        retained_total += 1
        source_path = Path(record["file"])
        if not source_path.is_file():
            missing_files += 1
            return

        rows = _load_agh_rows(source_path)
        idx = record["pair_index"]
        if not 0 <= idx < len(rows):
            raise ValueError(f"AGH pair index {idx} outside {source_path}")
        year, raw_ver, raw_reader, context = rows[idx]

        edited = record["change"] != "unchanged"
        category = record.get("category")

        ver = _clean_identifier(raw_ver)
        reader = _clean_identifier(raw_reader)

        if ver is None:
            missing_version_tokens[repr(raw_ver)] += 1
        else:
            versions[ver].add(edited=edited, category=category, year=year, overreader=reader)

        if reader is None:
            missing_overreader_tokens[repr(raw_reader)] += 1
        else:
            overreaders[reader].add(edited=edited, category=category, year=year, version=ver)

        if ver is not None and ver.upper() == target_upper:
            yr_key = year if year is not None else -1
            target_by_year[yr_key]["retained"] += 1
            if edited:
                target_by_year[yr_key]["edited"] += 1
                if category in ("factual", "preferential"):
                    target_by_year[yr_key][category] += 1
            for key, val in context.items():
                if val is not None:
                    target_context[key][val] += 1
            if edited and category == "preferential":
                for kind, field_name in (("ADD", "added"), ("DEL", "deleted")):
                    for stmt in set(record.get(field_name) or ()):
                        target_pref_statements[f"{kind}: {stmt.lower()}"] += 1

    read_pairs(path, consume, sources=("agh",))
    return {
        "retained_total": retained_total,
        "missing_files": missing_files,
        "overreaders": overreaders,
        "missing_overreader_tokens": missing_overreader_tokens,
        "versions": versions,
        "missing_version_tokens": missing_version_tokens,
        "target_version": target_version,
        "target_by_year": target_by_year,
        "target_pref_statements": target_pref_statements,
        "target_context": target_context,
    }


def _print_report(audit, *, top_n: int, show_raw: bool):
    overreaders = audit["overreaders"]
    ranked = sorted(
        overreaders.items(),
        key=lambda item: (-item[1].retained, -item[1].edited, -item[1].factual, item[0]),
    )
    rank_labels = {raw_id: physician_label(rank) for rank, (raw_id, _) in enumerate(ranked, 1)}

    families = Counter(_id_format_family(raw_id) for raw_id, _ in ranked)
    modal_family = families.most_common(1)[0][0] if families else None

    print(f"Retained AGH pairs scanned: {audit['retained_total']:,} (missing source files: {audit['missing_files']:,})")
    print(f"Unique cleaned OverreaderIDs: {len(ranked):,} | format families: {dict(families)}")
    if audit["missing_overreader_tokens"]:
        print("Excluded missing/unknown OverreaderID tokens:")
        for tok, cnt in audit["missing_overreader_tokens"].most_common(15):
            print(f"  {tok:<24} {cnt:>9,}")

    print(f"\n=== Top {min(top_n, len(ranked))} OverreaderIDs by volume ===")
    raw_col = "  RawID" if show_raw else ""
    print(
        f"{'Label':<14} {'Format':<12} {'Retained':>9} {'Years':<10} "
        f"{'Edit':>6} {'Fact':>6} {'Pref':>6} {'NoSer':>6}  Flags{raw_col}"
    )
    print("-" * (96 + (16 if show_raw else 0)))
    for raw_id, st in ranked[:top_n]:
        fmt, flags = _describe_id(raw_id, modal_family=modal_family)
        raw_txt = f"  {raw_id!r}" if show_raw else ""
        print(
            f"{rank_labels[raw_id]:<14} {fmt:<12} {st.retained:>9,} "
            f"{_year_span(st.first_year, st.last_year):<10} "
            f"{_pct(st.edited, st.retained)} {_pct(st.factual, st.retained)} "
            f"{_pct(st.preferential, st.retained)} {_pct(st.no_serial, st.retained)}  "
            f"{'; '.join(flags) or '-'}{raw_txt}"
        )

    flagged = []
    for raw_id, st in ranked:
        fmt, flags = _describe_id(raw_id, modal_family=modal_family)
        if flags:
            flagged.append((raw_id, st, fmt, flags))

    print(f"\n=== Flagged OverreaderIDs ({len(flagged)} of {len(ranked)}) ===")
    if not flagged:
        print("None matched placeholder or non-modal format rules.")
    else:
        for raw_id, st, fmt, flags in flagged[:40]:
            raw_txt = f"  {raw_id!r}" if show_raw else ""
            print(
                f"{rank_labels[raw_id]:<14} {fmt:<12} {st.retained:>9,} "
                f"{_year_span(st.first_year, st.last_year):<10} "
                f"{_pct(st.edited, st.retained)}  {'; '.join(flags)}{raw_txt}"
            )
        if len(flagged) > 40:
            print(f"... ({len(flagged) - 40} more flagged IDs omitted)")

    print("\n=== AnalysisSoftwareVersion overview ===")
    print(
        f"{'Version':<12} {'Retained':>9} {'Years':<10} {'Edit':>6} {'Fact':>6} {'Pref':>6} "
        f"{'Phys':>5} {'MissID':>7} {'TopPhys':>14} {'Top%':>6}"
    )
    print("-" * 92)
    ordered_versions = sorted(
        audit["versions"].items(),
        key=lambda item: (item[1].first_year or 9999, -item[1].retained, item[0]),
    )
    for ver, st in ordered_versions:
        top_label, top_pct = "-", "  n/a"
        if st.overreaders:
            top_raw, top_cnt = st.overreaders.most_common(1)[0]
            top_label = rank_labels.get(top_raw, "unknown")
            top_pct = _pct(top_cnt, st.retained - st.missing_overreader)
        print(
            f"{ver:<12} {st.retained:>9,} {_year_span(st.first_year, st.last_year):<10} "
            f"{_pct(st.edited, st.retained)} {_pct(st.factual, st.retained)} {_pct(st.preferential, st.retained)} "
            f"{len(st.overreaders):>5,} {_pct(st.missing_overreader, st.retained):>7} "
            f"{top_label:>14} {top_pct}"
        )

    target = audit["target_version"]
    print(f"\n=== Deep dive: AnalysisSoftwareVersion == {target!r} ===")
    if not audit["target_by_year"]:
        print("No retained pairs matched this version.")
        return

    print("By year:")
    print(f"{'Year':<8} {'Retained':>9} {'Edit':>6} {'Fact':>6} {'Pref':>6}")
    for yr in sorted(audit["target_by_year"]):
        c = audit["target_by_year"][yr]
        yr_lbl = str(yr) if yr > 0 else "missing"
        print(
            f"{yr_lbl:<8} {c['retained']:>9,} {_pct(c['edited'], c['retained'])} "
            f"{_pct(c['factual'], c['retained'])} {_pct(c['preferential'], c['retained'])}"
        )

    ver_obj = next((v for k, v in audit["versions"].items() if k.upper() == target.upper()), None)
    if ver_obj and ver_obj.overreaders:
        known = ver_obj.retained - ver_obj.missing_overreader
        print(f"\nTop 10 physicians reading {target!r} (unique={len(ver_obj.overreaders):,}, known={known:,}):")
        for raw_id, cnt in ver_obj.overreaders.most_common(10):
            raw_txt = f"  {raw_id!r}" if show_raw else ""
            print(f"  {rank_labels.get(raw_id, 'unknown'):<14} {cnt:>8,} ({_pct(cnt, known).strip()}){raw_txt}")

    if audit["target_context"]:
        print(f"\nDevice/software context fields on {target!r} rows (top 5 values each):")
        for key in sorted(audit["target_context"]):
            top_vals = ", ".join(f"{val!r} ({cnt:,})" for val, cnt in audit["target_context"][key].most_common(5))
            print(f"  {key}: {top_vals}")

    if audit["target_pref_statements"]:
        print(f"\nTop 10 statement changes in {target!r} preferential edits:")
        for stmt, cnt in audit["target_pref_statements"].most_common(10):
            print(f"  {cnt:>7,}  {stmt}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs", type=Path, default=None,
        help="Path to AGH pairs.jsonl (defaults to llm_edits_sglang.yaml).",
    )
    parser.add_argument("--version", default="NO SERIAL", help="Software version to deep-dive (default: NO SERIAL).")
    parser.add_argument("--top", type=int, default=20, help="Number of top OverreaderIDs to display.")
    parser.add_argument(
        "--show-raw", action="store_true",
        help="Print raw OverreaderID strings on stdout (omit when sharing output externally).",
    )
    args = parser.parse_args()

    path = args.pairs
    if path is None:
        config = Path(__file__).resolve().parents[1] / "config/llm_edits_sglang.yaml"
        path = classification_path(config)

    audit = audit_pairs(path, target_version=args.version)
    _print_report(audit, top_n=args.top, show_raw=args.show_raw)


if __name__ == "__main__":
    main()
