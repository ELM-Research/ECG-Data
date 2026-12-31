"""Stream-aggregate AGH AnalysisSoftwareVersion and OverreaderID edit patterns."""

import csv
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ecg_data.analysis.software_v_human.demographics import UNKNOWN_TOKENS, clean_text
from ecg_data.analysis.software_v_human.edits import CHANGES, EDIT_CHANGES
from ecg_data.analysis.software_v_human.statistics import (
    CATEGORIES,
    compare_distributions,
    format_ci_pct,
    format_pct,
    patient_cluster_summary,
    wilson_ci,
)

AGH_SOFTWARE_VERSION_FIELD = "AnalysisSoftwareVersion"
AGH_OVERREADER_FIELD = "OverreaderID"
OVERREADER_MIN_VOLUMES = (1, 100, 1000)

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_OUTCOME_COLUMNS = ("unchanged", "skipped", *CATEGORIES)


def physician_label(rank: int) -> str:
    """Map 1-based rank to 'Physician A'..'Physician Z', 'Physician AA'..'Physician LX', etc."""
    if rank < 1:
        raise ValueError(f"Expected positive physician rank, got {rank}")
    letters = []
    n = rank
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters.append(chr(ord("A") + rem))
    return "Physician " + "".join(reversed(letters))


def _clean_identifier(value) -> str | None:
    """Return stripped text for a known version/ID, or None for missing/unknown tokens."""
    raw = clean_text(value)
    if raw is None:
        return None
    key = _NON_ALNUM.sub(" ", raw.lower()).strip()
    if not key or key in UNKNOWN_TOKENS:
        return None
    return raw


def _binary_icc(denominators, events):
    """One-way random-effects ANOVA intraclass correlation for binary cluster outcomes."""
    n_arr = np.asarray(denominators, dtype=float)
    k_arr = np.asarray(events, dtype=float)
    valid = n_arr > 0
    n_arr = n_arr[valid]
    k_arr = k_arr[valid]
    groups = len(n_arr)
    total_n = float(n_arr.sum())
    if groups < 2 or total_n <= groups:
        return None

    total_k = float(k_arr.sum())
    if total_k <= 0.0 or total_k >= total_n:
        return 0.0

    p_bar = total_k / total_n
    p_j = k_arr / n_arr
    ssb = float(np.sum(n_arr * (p_j - p_bar) ** 2))
    ssw = float(np.sum(k_arr * (1.0 - p_j)))
    msb = ssb / (groups - 1.0)
    msw = ssw / (total_n - groups)
    n0 = (total_n - float(np.sum(n_arr ** 2)) / total_n) / (groups - 1.0)
    denom = msb + (n0 - 1.0) * msw
    if denom <= 0.0:
        return None
    return max(0.0, float((msb - msw) / denom))


def _distribution_summary(values):
    if len(values) == 0:
        return None
    arr = np.asarray(values, dtype=float)
    p10, q1, median, q3, p90 = (float(v) for v in np.percentile(arr, [10, 25, 50, 75, 90]))
    return {
        "n_physicians": int(len(arr)),
        "median": median,
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "p10": p10,
        "p90": p90,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) >= 2 else None,
    }


@dataclass
class VersionBucket:
    """Counts and active quarter span for one AnalysisSoftwareVersion."""

    n: int = 0
    changes: Counter = field(default_factory=Counter)
    categories: Counter = field(default_factory=Counter)
    skipped: int = 0
    first_quarter: str | None = None
    last_quarter: str | None = None

    def add(self, change, category, status, quarter):
        self.n += 1
        self.changes[change] += 1
        if change in EDIT_CHANGES:
            if category in CATEGORIES:
                self.categories[category] += 1
            elif status == "skipped":
                self.skipped += 1
        if quarter is not None:
            q_iso = quarter.isoformat()
            if self.first_quarter is None or q_iso < self.first_quarter:
                self.first_quarter = q_iso
            if self.last_quarter is None or q_iso > self.last_quarter:
                self.last_quarter = q_iso

    def to_cache(self):
        return {
            "n": self.n,
            "changes": dict(self.changes),
            "categories": dict(self.categories),
            "skipped": self.skipped,
            "first_quarter": self.first_quarter,
            "last_quarter": self.last_quarter,
        }

    @classmethod
    def from_cache(cls, payload):
        return cls(
            n=payload["n"],
            changes=Counter(payload.get("changes", {})),
            categories=Counter(payload.get("categories", {})),
            skipped=payload.get("skipped", 0),
            first_quarter=payload.get("first_quarter"),
            last_quarter=payload.get("last_quarter"),
        )


class AghMetadataCounts:
    """Stream-aggregate AGH AnalysisSoftwareVersion and OverreaderID outcomes."""

    def __init__(self):
        self.included = 0
        self.version_missing = 0
        self.versions = defaultdict(VersionBucket)
        self.overreader_missing = 0
        self.overreaders = {}  # raw OverreaderID -> [unchanged, skipped, pref, fact, unc]
        self._cached_summary = None

    def add(self, *, version, overreader, change, category, status, quarter):
        self.included += 1
        self._cached_summary = None

        ver = _clean_identifier(version)
        if ver is None:
            self.version_missing += 1
        else:
            self.versions[ver].add(change, category, status, quarter)

        reader = _clean_identifier(overreader)
        if reader is None:
            self.overreader_missing += 1
        else:
            counts = self.overreaders.get(reader)
            if counts is None:
                counts = [0] * len(_OUTCOME_COLUMNS)
                self.overreaders[reader] = counts
            outcome = "unchanged" if change == "unchanged" else (category or status)
            if outcome in _OUTCOME_COLUMNS:
                counts[_OUTCOME_COLUMNS.index(outcome)] += 1

    def summarize(self):
        if self._cached_summary is not None:
            return self._cached_summary
        if not self.included:
            return {}
        return {
            "included": self.included,
            "software_versions": self._summarize_versions(),
            "overreaders": self._summarize_overreaders(),
        }

    def _summarize_versions(self):
        known = sum(bucket.n for bucket in self.versions.values())
        ordered = sorted(
            self.versions.items(),
            key=lambda item: (item[1].first_quarter or "9999", -item[1].n, item[0]),
        )

        rows = []
        edit_contingency = []
        cat_contingency = []
        for name, b in ordered:
            unchanged = b.changes["unchanged"]
            edited = b.n - unchanged
            classified = sum(b.categories[c] for c in CATEGORIES)
            outcome_n = unchanged + classified
            edit_contingency.append([unchanged, edited])
            if classified:
                cat_contingency.append([b.categories["preferential"], b.categories["factual"]])

            rows.append({
                "version": name,
                "n": b.n,
                "share_of_known_pct": round(100.0 * b.n / known, 4) if known else 0.0,
                "first_quarter": b.first_quarter,
                "last_quarter": b.last_quarter,
                "unchanged": unchanged,
                "edited": edited,
                "classified": classified,
                "skipped": b.skipped,
                "change_types": {ch: b.changes[ch] for ch in CHANGES},
                "edit_rate": wilson_ci(edited, b.n),
                "factual_rate_of_retained": wilson_ci(b.categories["factual"], outcome_n),
                "preferential_rate_of_retained": wilson_ci(b.categories["preferential"], outcome_n),
                "llm_categories": {c: wilson_ci(b.categories[c], classified) for c in CATEGORIES},
            })

        return {
            "known": known,
            "missing": self.version_missing,
            "coverage": wilson_ci(known, self.included),
            "n_versions": len(rows),
            "edit_rate_homogeneity": compare_distributions(edit_contingency),
            "factual_share_homogeneity": compare_distributions(cat_contingency),
            "versions": rows,
        }

    def _summarize_overreaders(self):
        # Sort descending by ECG volume and discard raw OverreaderIDs immediately.
        ranked = sorted(
            (counts for counts in self.overreaders.values() if sum(counts) > 0),
            key=lambda c: (-sum(c), -(sum(c) - c[0]), -c[3]),
        )
        known = int(sum(sum(c) for c in ranked))
        if not ranked:
            return {
                "known": 0,
                "missing": self.overreader_missing,
                "coverage": wilson_ci(0, self.included),
                "n_physicians": 0,
                "ecgs_per_physician": None,
                "top10_share_of_known": wilson_ci(0, 0),
                "cluster_summary": {},
                "icc": {},
                "by_min_volume": {},
                "physicians": [],
            }

        counts = np.asarray(ranked, dtype=np.int64)
        totals = counts.sum(axis=1)
        unchanged = counts[:, 0]
        edited = totals - unchanged
        pref = counts[:, 2]
        fact = counts[:, 3]
        unc = counts[:, 4]
        classified = pref + fact + unc
        outcome_n = unchanged + classified

        top10_ecgs = int(totals[:10].sum())

        icc = {
            "any_edit": _binary_icc(totals, edited),
            "factual_of_retained": _binary_icc(outcome_n, fact),
            "preferential_of_retained": _binary_icc(outcome_n, pref),
            "preferential_of_edited": _binary_icc(classified, pref),
        }

        by_min_volume = {}
        for min_n in OVERREADER_MIN_VOLUMES:
            mask = totals >= min_n
            if not np.any(mask):
                continue
            sub_t = totals[mask]
            sub_e = edited[mask]
            sub_o = outcome_n[mask]
            sub_f = fact[mask]
            sub_p = pref[mask]
            sub_c = classified[mask]
            edit_mask = sub_c >= min_n
            by_min_volume[f"min_{min_n}"] = {
                "min_ecgs": min_n,
                "n_physicians": int(mask.sum()),
                "n_ecgs": int(sub_t.sum()),
                "share_of_known_ecgs_pct": round(100.0 * float(sub_t.sum()) / known, 2) if known else 0.0,
                "edit_rate": _distribution_summary(100.0 * sub_e / sub_t),
                "factual_rate": _distribution_summary(100.0 * sub_f[sub_o > 0] / sub_o[sub_o > 0]),
                "preferential_rate": _distribution_summary(100.0 * sub_p[sub_o > 0] / sub_o[sub_o > 0]),
                "preferential_share_of_edited": _distribution_summary(
                    100.0 * sub_p[edit_mask] / sub_c[edit_mask]
                ) if np.any(edit_mask) else None,
                "icc": {
                    "any_edit": _binary_icc(sub_t, sub_e),
                    "factual_of_retained": _binary_icc(sub_o, sub_f),
                    "preferential_of_retained": _binary_icc(sub_o, sub_p),
                    "preferential_of_edited": _binary_icc(sub_c, sub_p),
                },
            }

        physicians = []
        for rank, row in enumerate(counts, 1):
            t = int(row.sum())
            u = int(row[0])
            sk = int(row[1])
            p = int(row[2])
            f = int(row[3])
            un = int(row[4])
            ed = t - u
            cl = p + f + un
            on = u + cl
            physicians.append({
                "physician_id": physician_label(rank),
                "retained": t,
                "unchanged": u,
                "edited": ed,
                "classified": cl,
                "skipped": sk,
                "factual": f,
                "preferential": p,
                "uncertain": un,
                "edit_rate": wilson_ci(ed, t),
                "factual_rate": wilson_ci(f, on),
                "preferential_rate": wilson_ci(p, on),
                "factual_share": wilson_ci(f, cl),
                "preferential_share": wilson_ci(p, cl),
            })

        return {
            "known": known,
            "missing": self.overreader_missing,
            "coverage": wilson_ci(known, self.included),
            "n_physicians": len(ranked),
            "ecgs_per_physician": _distribution_summary(totals),
            "top10_share_of_known": wilson_ci(top10_ecgs, known),
            "cluster_summary": patient_cluster_summary(ranked),
            "icc": icc,
            "by_min_volume": by_min_volume,
            "physicians": physicians,
        }

    def discard_identities(self):
        """Freeze anonymized summaries and release raw OverreaderID keys."""
        self._cached_summary = self.summarize()
        self.overreaders.clear()

    def to_cache(self):
        summary = self.summarize()
        return {
            "included": self.included,
            "version_missing": self.version_missing,
            "versions": {name: b.to_cache() for name, b in self.versions.items()},
            "overreader_missing": self.overreader_missing,
            "summary": summary,
        }

    def load_cache(self, payload):
        if not payload:
            return
        self.included = payload.get("included", 0)
        self.version_missing = payload.get("version_missing", 0)
        for name, data in payload.get("versions", {}).items():
            self.versions[name] = VersionBucket.from_cache(data)
        self.overreader_missing = payload.get("overreader_missing", 0)
        self._cached_summary = payload.get("summary")


def write_agh_metadata_csvs(agh_metadata, tables_dir):
    """Export AGH AnalysisSoftwareVersion and anonymized OverreaderID tables."""
    if not agh_metadata:
        return
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    sw = agh_metadata.get("software_versions") or {}
    version_rows = []
    for item in sw.get("versions") or []:
        er, er_lo, er_hi = format_ci_pct(item["edit_rate"])
        fr, fr_lo, fr_hi = format_ci_pct(item["factual_rate_of_retained"])
        pr, pr_lo, pr_hi = format_ci_pct(item["preferential_rate_of_retained"])
        fs, fs_lo, fs_hi = format_ci_pct(item["llm_categories"]["factual"])
        ps, ps_lo, ps_hi = format_ci_pct(item["llm_categories"]["preferential"])
        version_rows.append({
            "version": item["version"],
            "retained": item["n"],
            "share_of_known_pct": item["share_of_known_pct"],
            "first_quarter": (item["first_quarter"] or "")[:10],
            "last_quarter": (item["last_quarter"] or "")[:10],
            "unchanged": item["unchanged"],
            "edited": item["edited"],
            "edit_rate_pct": er,
            "edit_rate_ci_low": er_lo,
            "edit_rate_ci_high": er_hi,
            "edit_rate_ehj": format_pct(item["edit_rate"]["k"], item["edit_rate"]["n"]),
            "factual": item["llm_categories"]["factual"]["k"],
            "preferential": item["llm_categories"]["preferential"]["k"],
            "uncertain": item["llm_categories"]["uncertain"]["k"],
            "factual_rate_pct": fr,
            "factual_rate_ci_low": fr_lo,
            "factual_rate_ci_high": fr_hi,
            "preferential_rate_pct": pr,
            "preferential_rate_ci_low": pr_lo,
            "preferential_rate_ci_high": pr_hi,
            "factual_share_pct": fs,
            "factual_share_ci_low": fs_lo,
            "factual_share_ci_high": fs_hi,
            "preferential_share_pct": ps,
            "preferential_share_ci_low": ps_lo,
            "preferential_share_ci_high": ps_hi,
        })
    if version_rows:
        with (tables_dir / "table_software_versions.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(version_rows[0]))
            writer.writeheader()
            writer.writerows(version_rows)

    ov = agh_metadata.get("overreaders") or {}
    phys_rows = []
    for item in ov.get("physicians") or []:
        er, er_lo, er_hi = format_ci_pct(item["edit_rate"])
        fr, fr_lo, fr_hi = format_ci_pct(item["factual_rate"])
        pr, pr_lo, pr_hi = format_ci_pct(item["preferential_rate"])
        fs, fs_lo, fs_hi = format_ci_pct(item["factual_share"])
        ps, ps_lo, ps_hi = format_ci_pct(item["preferential_share"])
        phys_rows.append({
            "physician_id": item["physician_id"],
            "retained": item["retained"],
            "unchanged": item["unchanged"],
            "edited": item["edited"],
            "factual": item["factual"],
            "preferential": item["preferential"],
            "uncertain": item["uncertain"],
            "edit_rate_pct": er,
            "edit_rate_ci_low": er_lo,
            "edit_rate_ci_high": er_hi,
            "factual_rate_pct": fr,
            "factual_rate_ci_low": fr_lo,
            "factual_rate_ci_high": fr_hi,
            "preferential_rate_pct": pr,
            "preferential_rate_ci_low": pr_lo,
            "preferential_rate_ci_high": pr_hi,
            "factual_share_pct": fs,
            "factual_share_ci_low": fs_lo,
            "factual_share_ci_high": fs_hi,
            "preferential_share_pct": ps,
            "preferential_share_ci_low": ps_lo,
            "preferential_share_ci_high": ps_hi,
        })
    if phys_rows:
        with (tables_dir / "table_overreaders.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(phys_rows[0]))
            writer.writeheader()
            writer.writerows(phys_rows)

    summary_rows = []
    for key, block in (ov.get("by_min_volume") or {}).items():
        for metric_key, icc_key in (
            ("edit_rate", "any_edit"),
            ("factual_rate", "factual_of_retained"),
            ("preferential_rate", "preferential_of_retained"),
            ("preferential_share_of_edited", "preferential_of_edited"),
        ):
            dist = block.get(metric_key)
            if not dist:
                continue
            icc_val = (block.get("icc") or {}).get(icc_key)
            summary_rows.append({
                "cohort": key,
                "min_ecgs": block["min_ecgs"],
                "n_physicians": dist["n_physicians"],
                "n_ecgs": block["n_ecgs"],
                "share_of_known_ecgs_pct": block["share_of_known_ecgs_pct"],
                "metric": metric_key,
                "median_pct": round(dist["median"], 2),
                "q1_pct": round(dist["q1"], 2),
                "q3_pct": round(dist["q3"], 2),
                "iqr_pct": round(dist["iqr"], 2),
                "p10_pct": round(dist["p10"], 2),
                "p90_pct": round(dist["p90"], 2),
                "min_pct": round(dist["min"], 2),
                "max_pct": round(dist["max"], 2),
                "icc": round(icc_val, 4) if icc_val is not None else "",
            })
    if summary_rows:
        with (tables_dir / "table_overreader_summary.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)
