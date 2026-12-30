"""Stream saved LLM edit runs, join source metadata, aggregate statistics, and export CSVs."""

import csv
import json
import sys
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
import pandas as pd
from tqdm import tqdm

from ecg_data.analysis.software_v_human.software_overreaders import (
    AGH_OVERREADER_FIELD,
    AGH_SOFTWARE_VERSION_FIELD,
    AghMetadataCounts,
    write_agh_metadata_csvs,
)
from ecg_data.analysis.software_v_human.demographics import (
    AGH_AGE_FIELD,
    AGH_RACE_FIELD,
    AGH_SEX_FIELD,
    HEEDB_AGE_COLUMN,
    HEEDB_METADATA_COLUMNS,
    HEEDB_RACE_COLUMN,
    SEX_COLUMNS,
    DemographicCounts,
    clean_text,
    coalesce_sex,
    write_demographics_csv,
)
from ecg_data.analysis.software_v_human.edits import (
    CHANGES,
    EDIT_CHANGES,
    OTHER_CATEGORY,
    SOURCE_NAMES,
)
from ecg_data.analysis.software_v_human.llm_edits import CATEGORIES, SOURCES, _count, summarize
from ecg_data.analysis.software_v_human.other_statements import (
    OtherStatementCounts,
    build_other_statement_rows,
)
from ecg_data.analysis.software_v_human.statistics import (
    ALPHA,
    compare_distributions,
    compare_proportions,
    fit_quarterly_trend,
    format_ci_pct,
    format_p,
    format_pct,
    patient_cluster_summary,
    software_versions,
    wilson_ci,
)
from ecg_data.analysis.software_v_human.terms import TERMS
from ecg_data.preprocess.config.load import load_config

HEED_ROOT = Path("/p01/whan/data/HEED")  # Metadata location in the reference analysis.
MIN_N = 5
# Bump when cached counts or their analysis change; styling can reuse them.
ANALYSIS_VERSION = 8
# Additional AGH ED-note deferral variants excluded post hoc from saved pairs.jsonl.
POST_HOC_SKIP_PHRASES = (
    "see ed notes for md interpretation",
    "see ed t-system notes for md interpretation",
    "see emergency department report for ekg results",
)


def _normalize_skip_phrases(phrases):
    return tuple(dict.fromkeys(p.strip().lower() for p in (phrases or ()) if p and p.strip()))


def _record_statements(record):
    statements = []
    for key in ("software_report", "physician_report"):
        vals = record.get(key)
        if vals:
            statements.extend(vals)
    if statements:
        return statements
    for key in ("retained", "added", "deleted"):
        vals = record.get(key)
        if vals:
            statements.extend(vals)
    return statements


def _matches_skip_phrases(record, skip_phrases):
    if not skip_phrases or record.get("change") is None:
        return False
    return any(
        phrase in statement.lower()
        for statement in _record_statements(record)
        for phrase in skip_phrases
    )


def _exclude_record(record):
    return {
        **record,
        "input_status": "skip_statement",
        "status": "excluded",
        "change": None,
        "retained": None,
        "added": None,
        "deleted": None,
        "category": None,
        "explanation": None,
        "attempts": [],
    }


@dataclass
class StatementCounts:
    labels: Counter = field(default_factory=Counter)
    added_labels: Counter = field(default_factory=Counter)
    deleted_labels: Counter = field(default_factory=Counter)


class ExtraCounts:
    """Pair-level cross-tabulations not stored in llm_edits._count."""

    def __init__(self, selections=TERMS):
        self.term_to_category = {
            term: category
            for category, terms in selections.items()
            if category
            for term in terms
        }
        self.categories = [category for category in selections if category]
        self.change_by_category = defaultdict(lambda: defaultdict(Counter))
        self.change_skipped = defaultdict(Counter)
        self.clinical = defaultdict(lambda: defaultdict(Counter))
        self.other_statements = OtherStatementCounts(self.term_to_category)

    def count(self, record):
        source = record["source"]
        change = record.get("change")
        if source not in SOURCE_NAMES or change is None:
            return

        category = record.get("category")
        status = record.get("status")
        if change in EDIT_CHANGES:
            if category in CATEGORIES:
                self.change_by_category[source][change][category] += 1
            elif status == "skipped":
                self.change_skipped[source][change] += 1

        if not self.term_to_category:
            return

        added = {s.lower() for s in record.get("added") or []}
        deleted = {s.lower() for s in record.get("deleted") or []}
        retained = {s.lower() for s in record.get("retained") or []}

        added_cats = {self.term_to_category[s] for s in added if s in self.term_to_category}
        deleted_cats = {self.term_to_category[s] for s in deleted if s in self.term_to_category}
        retained_cats = {self.term_to_category[s] for s in retained if s in self.term_to_category}
        mentioned_cats = added_cats | deleted_cats | retained_cats
        edited_cats = added_cats | deleted_cats

        for cat in mentioned_cats:
            bucket = self.clinical[source][cat]
            bucket["mentioned"] += 1
            if cat in added_cats and cat in deleted_cats:
                bucket["both"] += 1
            elif cat in added_cats:
                bucket["added_only"] += 1
            elif cat in deleted_cats:
                bucket["deleted_only"] += 1
            else:
                bucket["retained_only"] += 1

            if cat in edited_cats:
                bucket["edited"] += 1
                if category in CATEGORIES:
                    bucket["classified"] += 1
                    bucket[category] += 1
                elif status == "skipped":
                    bucket["skipped"] += 1

        if change != "unchanged" and not edited_cats:
            other = self.clinical[source][OTHER_CATEGORY]
            other["edited"] += 1
            other[change] += 1
            if category in CATEGORIES:
                other["classified"] += 1
                other[category] += 1
                self.other_statements.count_other_only(source, change, category, added, deleted)
            elif status == "skipped":
                other["skipped"] += 1

    def to_cache(self):
        return {
            "change_by_category": {
                source: {ch: dict(cnt) for ch, cnt in by_change.items()}
                for source, by_change in self.change_by_category.items()
            },
            "change_skipped": {source: dict(cnt) for source, cnt in self.change_skipped.items()},
            "clinical": {
                source: {cat: dict(cnt) for cat, cnt in by_cat.items()}
                for source, by_cat in self.clinical.items()
            },
            "other_statements": self.other_statements.to_cache(),
        }

    def load_cache(self, payload):
        for source, by_change in payload.get("change_by_category", {}).items():
            for ch, cnt in by_change.items():
                self.change_by_category[source][ch].update(cnt)
        for source, cnt in payload.get("change_skipped", {}).items():
            self.change_skipped[source].update(cnt)
        for source, by_cat in payload.get("clinical", {}).items():
            for cat, cnt in by_cat.items():
                self.clinical[source][cat].update(cnt)
        self.other_statements.load_cache(payload.get("other_statements", {}))


def count_statements(record, groups, statements):
    """Count each pair once per changed predefined statement."""
    source = record["source"]
    if source not in SOURCE_NAMES:
        return
    group = groups.setdefault(source, {})
    added = {s.lower() for s in record.get("added") or []}
    deleted = {s.lower() for s in record.get("deleted") or []}
    label = record.get("category")

    for statement in (added | deleted) & statements:
        current = group.setdefault(statement, StatementCounts())
        current.labels[label] += 1
        if label in CATEGORIES:
            if statement in added:
                current.added_labels[label] += 1
            if statement in deleted:
                current.deleted_labels[label] += 1


def read_pairs(path, consume, *, sources=SOURCE_NAMES):
    """Read a fixed file snapshot; ignore an unfinished final record, as the run writer does."""
    incomplete, ignored = False, 0
    with path.open("rb") as file:
        file.seek(0, 2)
        size = file.tell()
        file.seek(0)
        with tqdm(total=size, desc=f"Reading {path.parent.name}", unit="B", unit_scale=True) as progress:
            number = 0
            while file.tell() < size:
                line = file.readline(size - file.tell())
                progress.update(len(line))
                number += 1
                if not line.endswith(b"\n"):
                    incomplete = True
                    break
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError as error:
                    raise ValueError(f"Invalid JSON in {path}:{number}") from error
                if record["source"] not in sources:
                    ignored += 1
                    continue
                consume(record)
    if ignored:
        tqdm.write(f"{path}: excluded {ignored:,} pairs outside the AGH / HEEDB study.")
    if incomplete:
        tqdm.write(f"{path}: ignored the unfinished final record.")
    return incomplete


def _ordered_sources(mapping):
    return [source for source in SOURCE_NAMES if source in mapping]


def _quarter(value):
    if not isinstance(value, (str, datetime, np.datetime64)):
        return None
    date = pd.to_datetime(value, format="ISO8601", errors="coerce")
    if pd.isna(date):
        return None
    return datetime(date.year, 3 * ((date.month - 1) // 3) + 1, 1)


@lru_cache(maxsize=1)
def _agh_metadata(path, patient_field):
    rows = json.loads(path.read_text())
    dates = pd.to_datetime([row.get("EditDate") for row in rows],
                           format="%m-%d-%Y", errors="coerce")
    # The reference script excludes AGH dates from 2030 onward.
    quarters = dates.where(dates < "2030-01-01").to_period("Q").to_timestamp()
    return [
        (
            None if pd.isna(date) else date.to_pydatetime(),
            row.get(patient_field) if patient_field else None,
            row.get(AGH_AGE_FIELD),
            row.get(AGH_SEX_FIELD),
            row.get(AGH_RACE_FIELD),
            row.get(AGH_SOFTWARE_VERSION_FIELD),
            row.get(AGH_OVERREADER_FIELD),
        )
        for date, row in zip(quarters, rows)
    ]


def _heed_key(value):
    """Match legacy records to institution metadata, retaining the WFDB relative path."""
    parts = Path(value).parts
    if "WFDB" in parts:
        index = parts.index("WFDB")
        return parts[index - 1], Path(*parts[index + 1:]).as_posix()
    if "HEED" in parts:
        index = parts.index("HEED")
        return parts[index + 1], Path(*parts[index + 2:]).as_posix()
    raise ValueError(f"Cannot identify the HEED institution in {value}")


def _file_name(value):
    return str(value).strip().removeprefix("./").removeprefix("/").removeprefix("WFDB/").removesuffix(".hea")


def _heed_time(path, link_metadata):
    instance = np.load(path, allow_pickle=True).item()
    quarter = _quarter(instance.get("ECGAcquisitionTime"))
    legacy = None
    if (quarter is None or link_metadata) and instance.get("file_path"):
        try:
            institution, name = _heed_key(instance["file_path"])
        except ValueError:
            if quarter is None:
                raise
        else:
            legacy = institution, _file_name(name)
    return quarter, legacy


def _metadata_lookup(path, names, link_metadata):
    columns = {"FileID", "FileName", "ECGAcquisitionTime"}
    if link_metadata:
        columns.update({"BDSPPatientID", *HEEDB_METADATA_COLUMNS})
    lookup, ids, key = {}, None, "FileName"
    with pd.read_csv(path, dtype=str, chunksize=100_000, usecols=columns.__contains__) as chunks:
        for chunk in chunks:
            key = "FileName" if "FileName" in chunk else "FileID"
            if key not in chunk or "ECGAcquisitionTime" not in chunk:
                raise ValueError(f"{path} requires FileName or FileID, and ECGAcquisitionTime.")
            if key == "FileID" and ids is None:
                ids = {Path(name).name for name in names}
            chunk[key] = chunk[key].map(_file_name)
            wanted = names if key == "FileName" else ids
            matched = chunk[chunk[key].map(wanted.__contains__)]
            if matched.empty:
                continue
            empty = [None] * len(matched)
            patients = matched["BDSPPatientID"].tolist() if "BDSPPatientID" in matched else empty
            ages = matched[HEEDB_AGE_COLUMN].tolist() if HEEDB_AGE_COLUMN in matched else empty
            races = matched[HEEDB_RACE_COLUMN].tolist() if HEEDB_RACE_COLUMN in matched else empty
            present_sex = [matched[col].tolist() for col in SEX_COLUMNS if col in matched]
            sex_iter = (coalesce_sex(*vals) for vals in zip(*present_sex)) if present_sex else iter(empty)
            dates = pd.to_datetime(matched["ECGAcquisitionTime"], format="ISO8601", errors="coerce")
            quarters = dates.dt.to_period("Q").dt.start_time
            for name, quarter, patient, age, sex, race in zip(
                matched[key].tolist(), quarters, patients, ages, sex_iter, races
            ):
                race_raw = clean_text(race)
                metadata = (
                    None if pd.isna(quarter) else quarter.to_pydatetime(),
                    None if pd.isna(patient) else patient,
                    clean_text(age),
                    sys.intern(sex) if sex is not None else None,
                    sys.intern(race_raw) if race_raw is not None else None,
                )
                if name in lookup and lookup[name] != metadata:
                    raise ValueError(f"Conflicting metadata for {name} in {path}")
                lookup[name] = metadata
    return lookup, key


class TimeCounts:
    """Aggregate quarterly counts, patient clusters, and per-ECG demographics."""

    def __init__(self, statements, heed_root=HEED_ROOT, workers=8, *, patient_field="PatientID"):
        self.statements = set(statements)
        self.heed_root = Path(heed_root)
        self.counts = defaultdict(lambda: defaultdict(Counter))
        self.coverage = defaultdict(Counter)
        self.pending = {}
        self.patient_field = patient_field
        self.patients = defaultdict(dict)
        self.cluster_summary = {}
        self.demographics = DemographicCounts() if patient_field else None
        self.demographics_summary = {}
        self.agh_metadata = AghMetadataCounts() if patient_field else None
        self.agh_metadata_summary = {}
        self.workers = workers
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.queue = deque()

    def _count_patient(self, source, patient, category, status):
        if self.patient_field is None or patient is None or pd.isna(patient) or not str(patient).strip():
            return
        subjects = self.patients[source]
        patient = str(patient).strip()
        if patient not in subjects:
            subjects[patient] = [0] * (2 + len(CATEGORIES))
        column = ("unchanged", "skipped", *CATEGORIES).index(category or status)
        subjects[patient][column] += 1

    def _add(self, source, quarter, changes, llm_category, status):
        self.coverage[source]["dated"] += 1
        for term, edited in changes:
            bucket = self.counts[source, term][quarter]
            bucket["n"] += 1
            if edited:
                bucket["edited"] += 1
                if llm_category in CATEGORIES:
                    bucket["classified"] += 1
                    bucket[llm_category] += 1
                elif status == "skipped":
                    bucket["skipped"] += 1
            else:
                bucket["unchanged"] += 1

    def count(self, record):
        source = record["source"]
        if source not in SOURCE_NAMES or record["change"] is None:
            return
        self.coverage[source]["included"] += 1
        changed = {s.lower() for key in ("added", "deleted") for s in record[key]}
        present = changed | {s.lower() for s in record["retained"]}
        changes = [(None, record["change"] != "unchanged")]
        changes.extend((term, term in changed) for term in present & self.statements)
        llm_category = record.get("category")
        status = record.get("status")
        path = Path(record["file"])
        if not path.is_file():
            self.coverage[source]["missing_source_file"] += 1
            if self.demographics is not None:
                self.demographics.add(source, age=None, sex=None, race=None)
            if source == "agh" and self.agh_metadata is not None:
                self.agh_metadata.add(
                    version=None, overreader=None, change=record["change"],
                    category=llm_category, status=status, quarter=None,
                )
            return
        if source == "heedb_old":
            self.queue.append((changes, llm_category, status, self.pool.submit(_heed_time, path, bool(self.patient_field))))
            if len(self.queue) >= self.workers:
                self._collect()
            return
        dates = _agh_metadata(path, self.patient_field)
        index = record["pair_index"]
        if not 0 <= index < len(dates):
            raise ValueError(f"AGH pair index {index} is outside {path}")
        quarter, patient, age, sex, race, software_version, overreader = dates[index]
        self._count_patient(source, patient, llm_category, status)
        if self.demographics is not None:
            self.demographics.add(source, age=age, sex=sex, race=race)
        if self.agh_metadata is not None:
            self.agh_metadata.add(
                version=software_version, overreader=overreader, change=record["change"],
                category=llm_category, status=status, quarter=quarter,
            )
        if quarter is None:
            self.coverage[source]["invalid_or_missing_date"] += 1
            return
        self._add(source, quarter, changes, llm_category, status)

    def _collect(self):
        changes, llm_category, status, future = self.queue.popleft()
        quarter, legacy = future.result()
        if quarter is not None:
            self._add("heedb_old", quarter, changes, llm_category, status)
        if legacy is None:
            if quarter is None:
                self.coverage["heedb_old"]["invalid_or_missing_date"] += 1
            if self.demographics is not None:
                self.demographics.add("heedb_old", age=None, sex=None, race=None)
            return
        institution, name = legacy
        if institution not in self.pending:
            self.pending[institution] = TemporaryFile(mode="w+t", encoding="utf-8")
        # A disk spool avoids retaining millions of report-level records during the metadata join.
        pending = [name, changes if quarter is None else None, llm_category, status]
        self.pending[institution].write(json.dumps(pending) + "\n")

    def finish(self):
        """Read each institution's metadata once; discard patient identities after aggregation."""
        with self.pool:
            while self.queue:
                self._collect()
        for institution, records in tqdm(self.pending.items(), desc="Reading HEEDB metadata", unit="institution",
                                         disable=not self.pending):
            path = self.heed_root / institution / "metadata/metadata.csv"
            with records:
                records.seek(0)
                lookup, key = {}, "FileName"
                if path.is_file():
                    names = {json.loads(line)[0] for line in records}
                    lookup, key = _metadata_lookup(path, names, bool(self.patient_field))
                    del names
                else:
                    tqdm.write(f"Missing HEEDB metadata: {path}")
                records.seek(0)
                missing = "unmatched_or_invalid_metadata_date" if path.is_file() else "missing_metadata"
                for line in records:
                    name, changes, category, status = json.loads(line)
                    quarter, patient, age, sex, race = lookup.get(
                        name if key == "FileName" else Path(name).name,
                        (None, None, None, None, None),
                    )
                    # BDSPPatientID identifies a subject across the HEEDB source files.
                    self._count_patient("heedb_old", patient, category, status)
                    if self.demographics is not None:
                        self.demographics.add("heedb_old", age=age, sex=sex, race=race)
                    if changes is not None:
                        if quarter is None:
                            self.coverage["heedb_old"][missing] += 1
                        else:
                            self._add("heedb_old", quarter, changes, category, status)
                del lookup
        if self.patient_field:
            self.cluster_summary = {s: patient_cluster_summary(self.patients[s].values()) for s in self.coverage}
            self.patients.clear()
        if self.demographics is not None:
            self.demographics_summary = self.demographics.summarize()
        if self.agh_metadata is not None:
            self.agh_metadata.discard_identities()
            self.agh_metadata_summary = self.agh_metadata.summarize()
        self.pending.clear()
        for source, counts in self.coverage.items():
            exclusions = {key: n for key, n in counts.items() if key not in ("included", "dated")}
            tqdm.write(f"{source} time coverage: {counts['dated']:,} / {counts['included']:,} included pairs; "
                       f"exclusions: {exclusions}")
        for source, block in self.demographics_summary.items():
            tqdm.write(
                f"{source} demographics coverage: "
                f"age {block['age']['n']:,}/{block['included']:,} (invalid {block['age']['invalid']:,}), "
                f"sex {block['sex']['n']:,}/{block['included']:,} (unknown {block['sex']['unknown']:,}), "
                f"race {block['race']['n']:,}/{block['included']:,} (unknown {block['race']['unknown']:,})"
            )
        if self.agh_metadata_summary:
            sw = self.agh_metadata_summary["software_versions"]
            ov = self.agh_metadata_summary["overreaders"]
            tqdm.write(
                f"agh metadata coverage: "
                f"software version {sw['known']:,}/{self.agh_metadata_summary['included']:,} ({sw['n_versions']} versions), "
                f"overreader {ov['known']:,}/{self.agh_metadata_summary['included']:,} ({ov['n_physicians']} physicians)"
            )

    def series(self, source, term):
        bins = []
        for quarter, values in sorted(self.counts[source, term].items()):
            n = values["n"]
            edited = values["edited"]
            unchanged = n - edited
            classified = values["classified"]
            preferential = values["preferential"]
            factual = values["factual"]
            uncertain = values["uncertain"]
            skipped = values["skipped"]
            # Outcome denominator excludes skipped LLM responses from factual/preferential rates.
            # Require at least one classified edit when edits exist, avoiding false 0% when all edits were skipped.
            outcome_n = unchanged + classified
            has_outcome = outcome_n >= MIN_N and (edited == 0 or classified > 0)
            bins.append({
                "quarter": quarter.isoformat(),
                "n": n,
                "edited": edited,
                "rate": edited / n,
                "used": n >= MIN_N,
                "classified": classified,
                "preferential": preferential,
                "factual": factual,
                "uncertain": uncertain,
                "skipped": skipped,
                "outcome_n": outcome_n,
                "factual_rate": (factual / outcome_n) if has_outcome else None,
                "preferential_rate": (preferential / outcome_n) if has_outcome else None,
                "factual_share": (factual / classified) if classified >= MIN_N else None,
                "preferential_share": (preferential / classified) if classified >= MIN_N else None,
            })
        return {
            "bins": bins,
            "fit": fit_quarterly_trend(bins, rate_key="rate", n_key="n"),
            "fit_factual_rate": fit_quarterly_trend(bins, rate_key="factual_rate", n_key="outcome_n"),
            "fit_preferential_rate": fit_quarterly_trend(bins, rate_key="preferential_rate", n_key="outcome_n"),
            "fit_factual_share": fit_quarterly_trend(bins, rate_key="factual_share", n_key="classified"),
            "fit_preferential_share": fit_quarterly_trend(bins, rate_key="preferential_share", n_key="classified"),
        }


def _cache_key(paths, selections, heed_root, agh_patient_field, post_hoc_skip=()):
    files = []
    for path in paths:
        for file in (path, path.parent / "run.json"):
            stamp = file.stat() if file.exists() else None
            files.append([str(file.resolve()), [stamp.st_size, stamp.st_mtime_ns] if stamp else None])
    return {
        "version": ANALYSIS_VERSION,
        "files": files,
        "selections": {cat: list(terms) for cat, terms in selections.items()},
        "heed_root": str(heed_root.resolve()),
        "agh_patient_field": agh_patient_field,
        "post_hoc_skip": list(post_hoc_skip),
    }


def _load_cache(path, key, times, extras):
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        tqdm.write(f"Invalid analysis cache; rebuilding {path}")
        return None
    if data.get("key") != key:
        return None
    counts = {source: {name: Counter(dict(items)) for name, items in current.items()}
              for source, current in data["counts"].items()}
    groups = {}
    for source, terms in data["groups"].items():
        groups[source] = {}
        for term, current in terms.items():
            saved = StatementCounts()
            saved.labels.update(dict(current["labels"]))
            saved.added_labels.update(dict(current.get("added_labels", [])))
            saved.deleted_labels.update(dict(current.get("deleted_labels", [])))
            groups[source][term] = saved
    extras.load_cache(data.get("extras", {}))
    times.cluster_summary = data.get("patient_clusters", {})
    times.demographics_summary = data.get("demographics", {})
    if times.agh_metadata is not None and data.get("agh_metadata"):
        times.agh_metadata.load_cache(data["agh_metadata"])
        times.agh_metadata_summary = times.agh_metadata.summarize()
    post_hoc_excluded = defaultdict(Counter)
    for source, cnt in data.get("post_hoc_excluded", {}).items():
        post_hoc_excluded[source].update(cnt)
    times.coverage.update({source: Counter(values) for source, values in data["coverage"].items()})
    for source, term, quarter, values in data["times"]:
        times.counts[source, term][datetime.fromisoformat(quarter)].update(values)
    tqdm.write(f"Using analysis cache: {path}")
    return counts, groups, post_hoc_excluded


def _save_cache(path, key, counts, groups, times, extras, post_hoc_excluded):
    data = {
        "key": key,
        "counts": {source: {name: list(counter.items()) for name, counter in current.items()}
                   for source, current in counts.items()},
        "groups": {source: {term: {
            "labels": list(current.labels.items()),
            "added_labels": list(current.added_labels.items()),
            "deleted_labels": list(current.deleted_labels.items()),
        } for term, current in terms.items()} for source, terms in groups.items()},
        "extras": extras.to_cache(),
        "coverage": dict(times.coverage),
        "patient_clusters": times.cluster_summary,
        "demographics": times.demographics_summary,
        "agh_metadata": times.agh_metadata.to_cache() if times.agh_metadata is not None else {},
        "post_hoc_excluded": {source: dict(cnt) for source, cnt in post_hoc_excluded.items()},
        "times": [[source, term, quarter.isoformat(), dict(values)]
                  for (source, term), quarters in times.counts.items() for quarter, values in quarters.items()],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False))
    temporary.replace(path)


def quarterly_statistics(counts, sources, selections):
    def series(term):
        return {source: counts.series(source, term) for source in sources}

    overall = series(None)
    terms = {term: series(term) for statements in selections.values() for term in statements}
    return {
        "method": {
            "bin": "calendar quarter",
            "min_n": MIN_N,
            "primary_fit": "volume-weighted least squares (WLS) with Newey-West HAC SEs (Bartlett kernel)",
            "sensitivity_fit": "equal-weight OLS of quarterly rates",
            "slope_unit": "percentage points per year",
            "confidence_level": 1.0 - ALPHA,
            "two_sided_alpha": ALPHA,
            "dates": {"agh": "EditDate (before 2030-01-01)", "heedb_old": "ECGAcquisitionTime"},
        },
        "coverage": {source: dict(counts.coverage[source]) for source in sources},
        "overall": overall,
        "terms": terms,
    }


def build_statistics(results, groups, extras, trends_payload, selections):
    """Assemble cohort, edit-type, clinical-category, and statement summaries."""
    sources = _ordered_sources(results)
    overall = {}
    for source in sources:
        m = results[source]
        included = m["included_reports"]
        edited = m["edited_reports"]
        classified = m["classified_reports"]
        overall[source] = {
            "dataset": SOURCE_NAMES[source],
            "input_reports": m["input_reports"],
            "excluded_reports": m["excluded_reports"],
            "included_reports": included,
            "input_status_counts": m["input_status_counts"],
            "attempt_counts": m["attempt_counts"],
            "api_attempts": m["api_attempts"],
            "edit_rate": wilson_ci(edited, included),
            "classification_coverage": wilson_ci(classified, edited),
            "skip_rate": wilson_ci(m["skipped_reports"], edited),
            "change_types": {ch: wilson_ci(m["report_counts"][ch], included) for ch in CHANGES},
            "llm_categories": {cat: wilson_ci(m["category_counts"][cat], classified) for cat in CATEGORIES},
            "llm_categories_of_included": {
                cat: wilson_ci(m["category_counts"][cat], m["report_counts"]["unchanged"] + classified)
                for cat in CATEGORIES
            },
        }

    dataset_comparisons = {}
    if len(sources) == 2:
        s1, s2 = sources
        m1, m2 = results[s1], results[s2]
        dataset_comparisons = {
            "pair": [SOURCE_NAMES[s1], SOURCE_NAMES[s2]],
            "edit_rate": compare_proportions(
                m1["edited_reports"], m1["included_reports"],
                m2["edited_reports"], m2["included_reports"],
            ),
            "change_types_homogeneity": compare_distributions([
                [m1["report_counts"][ch] for ch in CHANGES],
                [m2["report_counts"][ch] for ch in CHANGES],
            ]),
            "change_types": {
                ch: compare_proportions(
                    m1["report_counts"][ch], m1["included_reports"],
                    m2["report_counts"][ch], m2["included_reports"],
                )
                for ch in CHANGES
            },
            "llm_categories_homogeneity": compare_distributions([
                [m1["category_counts"][c] for c in CATEGORIES],
                [m2["category_counts"][c] for c in CATEGORIES],
            ]),
            "llm_categories": {
                c: compare_proportions(
                    m1["category_counts"][c], m1["classified_reports"],
                    m2["category_counts"][c], m2["classified_reports"],
                )
                for c in CATEGORIES
            },
        }

    edit_type_by_category = {}
    for source in sources:
        rows = {}
        contingency = []
        for ch in EDIT_CHANGES:
            cnt = extras.change_by_category[source][ch]
            total = sum(cnt[c] for c in CATEGORIES)
            contingency.append([cnt[c] for c in CATEGORIES])
            rows[ch] = {
                "classified": total,
                "skipped": extras.change_skipped[source][ch],
                **{c: wilson_ci(cnt[c], total) for c in CATEGORIES},
            }
        edit_type_by_category[source] = {
            "by_change_type": rows,
            "homogeneity_test": compare_distributions(contingency),
        }

    clinical_categories = {}
    cat_list = [cat for cat in selections if cat] + [OTHER_CATEGORY]
    for source in sources:
        clinical_categories[source] = {}
        total_edited = results[source]["edited_reports"]
        for cat in cat_list:
            b = extras.clinical[source][cat]
            classified = b["classified"]
            clinical_categories[source][cat] = {
                "mentioned": b["mentioned"] if cat != OTHER_CATEGORY else None,
                "edited": b["edited"],
                "edit_rate": wilson_ci(b["edited"], b["mentioned"]) if cat != OTHER_CATEGORY else None,
                "share_of_all_edits": wilson_ci(b["edited"], total_edited),
                "change_counts": {k: b[k] for k in ("retained_only", "added_only", "deleted_only", "both")},
                "classified": classified,
                "skipped": b["skipped"],
                "llm_categories": {c: wilson_ci(b[c], classified) for c in CATEGORIES},
                "factual_vs_preferential": wilson_ci(b["factual"], b["preferential"] + b["factual"]),
            }

    terms_stats = {}
    for source in sources:
        terms_stats[source] = {}
        for category, statements in selections.items():
            for statement in statements:
                vals = results[source]["terms"].get(statement, {})
                mentioned = vals.get("mentioned_report_count", 0)
                added = vals.get("added", 0)
                deleted = vals.get("deleted", 0)
                retained = vals.get("retained", 0)
                edited = added + deleted
                stmt_counts = groups.get(source, {}).get(statement, StatementCounts())
                llm_c = stmt_counts.labels
                n_pref, n_fact, n_unc = llm_c["preferential"], llm_c["factual"], llm_c["uncertain"]
                n_decisive = n_pref + n_fact
                add_c = stmt_counts.added_labels
                del_c = stmt_counts.deleted_labels
                terms_stats[source][statement] = {
                    "clinical_category": category,
                    "retained": retained,
                    "added": added,
                    "deleted": deleted,
                    "mentioned": mentioned,
                    "edited": edited,
                    "edit_rate": wilson_ci(edited, mentioned),
                    "false_negative_share": wilson_ci(added, mentioned),
                    "false_positive_share": wilson_ci(deleted, mentioned),
                    "ppv": wilson_ci(retained, retained + deleted),
                    "sensitivity": wilson_ci(retained, retained + added),
                    "specificity": wilson_ci(vals.get("absent_from_both", 0),
                                             deleted + vals.get("absent_from_both", 0)),
                    "npv": wilson_ci(vals.get("absent_from_both", 0),
                                     added + vals.get("absent_from_both", 0)),
                    "llm_preferential": n_pref,
                    "llm_factual": n_fact,
                    "llm_uncertain": n_unc,
                    "llm_factual_of_decisive": wilson_ci(n_fact, n_decisive),
                    "llm_preferential_of_decisive": wilson_ci(n_pref, n_decisive),
                    "added_factual_of_decisive": wilson_ci(
                        add_c["factual"], add_c["preferential"] + add_c["factual"]
                    ),
                    "deleted_factual_of_decisive": wilson_ci(
                        del_c["factual"], del_c["preferential"] + del_c["factual"]
                    ),
                }

    return {
        "metadata": {
            "analysis_version": ANALYSIS_VERSION,
            "two_sided_alpha": ALPHA,
            "confidence_level": 1.0 - ALPHA,
            "min_quarter_n": MIN_N,
            "software": software_versions(),
        },
        "overall": overall,
        "dataset_comparisons": dataset_comparisons,
        "edit_type_by_category": edit_type_by_category,
        "clinical_categories": clinical_categories,
        "other_statements": build_other_statement_rows(extras.other_statements),
        "terms": terms_stats,
        "time_trends_summary": {
            source: {
                key: trends_payload["overall"][source].get(key)
                for key in ("fit", "fit_factual_rate", "fit_preferential_rate",
                            "fit_factual_share", "fit_preferential_share")
            }
            for source in sources
        } if trends_payload else {},
    }


def _write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_tables(stats_payload, output):
    """Write flat CSV tables under output/tables."""
    tables_dir = Path(output) / "tables"
    sources = list(stats_payload["overall"])

    rows = []
    for source in sources:
        item = stats_payload["overall"][source]
        ds = item["dataset"]
        for metric, ci in [
            ("edit_rate", item["edit_rate"]),
            ("classification_coverage", item["classification_coverage"]),
            ("skip_rate", item["skip_rate"]),
            *[(f"change_{ch}", item["change_types"][ch]) for ch in CHANGES],
            *[(f"llm_{cat}", item["llm_categories"][cat]) for cat in CATEGORIES],
            *[(f"llm_of_included_{cat}", item["llm_categories_of_included"][cat]) for cat in CATEGORIES],
        ]:
            rate, lo, hi = format_ci_pct(ci)
            rows.append({
                "dataset": ds, "metric": metric, "k": ci["k"], "n": ci["n"],
                "pct": rate, "ci_low_pct": lo, "ci_high_pct": hi,
                "ehj_pct": format_pct(ci["k"], ci["n"]),
            })
    _write_csv(tables_dir / "table_overall.csv",
               ["dataset", "metric", "k", "n", "pct", "ci_low_pct", "ci_high_pct", "ehj_pct"], rows)

    rows = []
    for source in sources:
        ds = SOURCE_NAMES[source]
        block = stats_payload["edit_type_by_category"][source]
        hom = block["homogeneity_test"]
        for ch in EDIT_CHANGES:
            entry = block["by_change_type"][ch]
            for cat in CATEGORIES:
                ci = entry[cat]
                rate, lo, hi = format_ci_pct(ci)
                rows.append({
                    "dataset": ds, "change_type": ch, "llm_category": cat,
                    "k": ci["k"], "n": ci["n"], "pct": rate,
                    "ci_low_pct": lo, "ci_high_pct": hi,
                    "ehj_pct": format_pct(ci["k"], ci["n"]),
                    "cramers_v": f"{hom['cramers_v']:.4f}" if hom["cramers_v"] is not None else "",
                    "homogeneity_p": format_p(hom["p_value"]) if hom["p_value"] is not None else "",
                })
    _write_csv(
        tables_dir / "table_edit_type_by_category.csv",
        ["dataset", "change_type", "llm_category", "k", "n", "pct", "ci_low_pct",
         "ci_high_pct", "ehj_pct", "cramers_v", "homogeneity_p"],
        rows,
    )

    rows = []
    for source in sources:
        ds = SOURCE_NAMES[source]
        for cat, entry in stats_payload["clinical_categories"][source].items():
            er, er_lo, er_hi = format_ci_pct(entry["edit_rate"])
            sh, sh_lo, sh_hi = format_ci_pct(entry["share_of_all_edits"])
            fa, fa_lo, fa_hi = format_ci_pct(entry["llm_categories"]["factual"])
            pr, pr_lo, pr_hi = format_ci_pct(entry["llm_categories"]["preferential"])
            rows.append({
                "dataset": ds, "clinical_category": cat,
                "mentioned": entry["mentioned"] if entry["mentioned"] is not None else "",
                "edited": entry["edited"], "classified": entry["classified"],
                "edit_rate_pct": er, "edit_rate_ci_low": er_lo, "edit_rate_ci_high": er_hi,
                "share_of_edits_pct": sh, "share_ci_low": sh_lo, "share_ci_high": sh_hi,
                "preferential_pct": pr, "preferential_ci_low": pr_lo, "preferential_ci_high": pr_hi,
                "factual_pct": fa, "factual_ci_low": fa_lo, "factual_ci_high": fa_hi,
                "uncertain_n": entry["llm_categories"]["uncertain"]["k"],
            })
    _write_csv(
        tables_dir / "table_clinical_categories.csv",
        ["dataset", "clinical_category", "mentioned", "edited", "classified",
         "edit_rate_pct", "edit_rate_ci_low", "edit_rate_ci_high",
         "share_of_edits_pct", "share_ci_low", "share_ci_high",
         "preferential_pct", "preferential_ci_low", "preferential_ci_high",
         "factual_pct", "factual_ci_low", "factual_ci_high", "uncertain_n"],
        rows,
    )

    rows = []
    for source in sources:
        ds = SOURCE_NAMES[source]
        for term, entry in stats_payload["terms"][source].items():
            er, er_lo, er_hi = format_ci_pct(entry["edit_rate"])
            ppv, ppv_lo, ppv_hi = format_ci_pct(entry["ppv"])
            fa, fa_lo, fa_hi = format_ci_pct(entry["llm_factual_of_decisive"])
            add_fa, _, _ = format_ci_pct(entry["added_factual_of_decisive"])
            del_fa, _, _ = format_ci_pct(entry["deleted_factual_of_decisive"])
            rows.append({
                "dataset": ds, "clinical_category": entry["clinical_category"], "term": term,
                "mentioned": entry["mentioned"], "retained": entry["retained"],
                "added": entry["added"], "deleted": entry["deleted"], "edited": entry["edited"],
                "edit_rate_pct": er, "edit_rate_ci_low": er_lo, "edit_rate_ci_high": er_hi,
                "ppv_pct": ppv, "ppv_ci_low": ppv_lo, "ppv_ci_high": ppv_hi,
                "llm_preferential": entry["llm_preferential"], "llm_factual": entry["llm_factual"],
                "llm_uncertain": entry["llm_uncertain"],
                "factual_of_decisive_pct": fa, "factual_ci_low": fa_lo, "factual_ci_high": fa_hi,
                "added_factual_pct": add_fa, "deleted_factual_pct": del_fa,
            })
    _write_csv(
        tables_dir / "table_terms.csv",
        ["dataset", "clinical_category", "term", "mentioned", "retained", "added", "deleted", "edited",
         "edit_rate_pct", "edit_rate_ci_low", "edit_rate_ci_high",
         "ppv_pct", "ppv_ci_low", "ppv_ci_high",
         "llm_preferential", "llm_factual", "llm_uncertain",
         "factual_of_decisive_pct", "factual_ci_low", "factual_ci_high",
         "added_factual_pct", "deleted_factual_pct"],
        rows,
    )

    rows = []
    for source, series_fits in stats_payload.get("time_trends_summary", {}).items():
        ds = SOURCE_NAMES[source]
        for series_name, fit in series_fits.items():
            if not fit:
                continue
            wls = fit.get("wls_hac") or {}
            rows.append({
                "dataset": ds, "series": series_name,
                "quarters": fit["bins"], "total_n": fit["total_n"],
                "start_quarter": fit["origin"][:10], "end_quarter": fit["end"][:10],
                "ols_slope_pp_yr": f"{fit['slope_pp_per_year']:+.3f}",
                "ols_ci_low": f"{fit['ci_low']:+.3f}" if fit["ci_low"] is not None else "",
                "ols_ci_high": f"{fit['ci_high']:+.3f}" if fit["ci_high"] is not None else "",
                "ols_p": format_p(fit["p_value"]),
                "ols_durbin_watson": f"{fit['durbin_watson']:.2f}" if fit["durbin_watson"] is not None else "",
                "wls_hac_slope_pp_yr": f"{wls['slope_pp_per_year']:+.3f}" if wls.get("slope_pp_per_year") is not None else "",
                "wls_hac_ci_low": f"{wls['ci_low']:+.3f}" if wls.get("ci_low") is not None else "",
                "wls_hac_ci_high": f"{wls['ci_high']:+.3f}" if wls.get("ci_high") is not None else "",
                "wls_hac_p": format_p(wls.get("p_value")),
                "wls_hac_lag": wls.get("hac_lag", ""),
            })
    _write_csv(
        tables_dir / "table_time_trends.csv",
        ["dataset", "series", "quarters", "total_n", "start_quarter", "end_quarter",
         "ols_slope_pp_yr", "ols_ci_low", "ols_ci_high", "ols_p", "ols_durbin_watson",
         "wls_hac_slope_pp_yr", "wls_hac_ci_low", "wls_hac_ci_high", "wls_hac_p", "wls_hac_lag"],
        rows,
    )
    if stats_payload.get("demographics"):
        write_demographics_csv(stats_payload["demographics"], tables_dir)
    if stats_payload.get("agh_metadata"):
        write_agh_metadata_csvs(stats_payload["agh_metadata"], tables_dir)


def classification_path(config):
    cfg = load_config(config)
    if cfg["experiment"] != "llm_edits":
        raise ValueError("Expected experiment: llm_edits.")
    return Path(cfg["save_path"]) / "llm_edits" / cfg["data_name"] / cfg["plots"]["run_id"] / "pairs.jsonl"


@dataclass
class CohortResults:
    results: dict
    groups: dict
    times: TimeCounts
    extras: ExtraCounts
    run_ids: dict
    methods: dict
    post_hoc_skip: tuple = ()
    post_hoc_excluded: dict = field(default_factory=dict)

    def statistics(self, trends, selections):
        stats = build_statistics(self.results, self.groups, self.extras, trends, selections)
        if self.run_ids:
            stats["metadata"].update(
                run_ids=self.run_ids,
                methods=self.methods,
                post_hoc_skip=list(self.post_hoc_skip),
                post_hoc_excluded={s: dict(cnt) for s, cnt in self.post_hoc_excluded.items()},
            )
            stats["patient_clusters"] = self.times.cluster_summary
            stats["demographics"] = self.times.demographics_summary
            if self.times.agh_metadata_summary:
                stats["agh_metadata"] = self.times.agh_metadata_summary
        return stats


def collect_results(paths, selections, *, cache, heed_root, workers, agh_patient_field, refresh_cache,
                    post_hoc_skip=POST_HOC_SKIP_PHRASES):
    """Stream completed LLM runs and reuse the private aggregate cache when inputs match."""
    statements = {statement for terms in selections.values() for statement in terms}
    skip_phrases = _normalize_skip_phrases(post_hoc_skip)
    counts, groups = {}, {}
    post_hoc_excluded = defaultdict(Counter)
    times = TimeCounts(statements, heed_root, workers, patient_field=agh_patient_field)
    extras = ExtraCounts(selections)

    study_runs = {}
    methods = {}
    study_sources = {}
    for path in paths:
        run = json.loads((path.parent / "run.json").read_text())
        if not run.get("completed"):
            raise ValueError(f"Run is incomplete: {path.parent}")
        source, = SOURCES[run["data_name"]]
        if source in study_runs:
            raise ValueError(f"More than one run for {source}.")
        study_runs[source] = run["run_id"]
        study_sources[path] = source
        # Retain study settings without local paths, endpoints, or credentials.
        methods[source] = {key: run[key] for key in (
            "normalization", "llm_input_normalization", "empty_reports",
            "truncate", "remove", "skip", "prompt",
        ) if key in run}
        if skip_phrases:
            methods[source]["post_hoc_skip"] = list(skip_phrases)
        llm = run.get("llm", {})
        methods[source]["llm"] = {key: llm[key] for key in (
            "backend", "model", "temperature", "max_tokens", "max_attempts",
        ) if key in llm}

    key = _cache_key(paths, selections, heed_root, agh_patient_field, skip_phrases)
    cached = _load_cache(cache, key, times, extras) if not refresh_cache else None

    def consume(record):
        if _matches_skip_phrases(record, skip_phrases):
            bucket = post_hoc_excluded[record["source"]]
            bucket["total"] += 1
            if record["change"] == "unchanged":
                bucket["unchanged"] += 1
            else:
                bucket["edited"] += 1
                cat = record.get("category")
                if cat in CATEGORIES:
                    bucket["classified"] += 1
                    bucket[cat] += 1
                elif record.get("status") == "skipped":
                    bucket["skipped"] += 1
            record = _exclude_record(record)
        count_statements(record, groups, statements)
        extras.count(record)
        times.count(record)
        if record["change"] is not None:
            selected = {k: [t for t in record[k] if t in statements] for k in ("added", "deleted", "retained")}
            record = {**record, **selected}
        _count(counts, record)

    if cached is not None:
        counts, groups, post_hoc_excluded = cached
    else:
        for path in paths:
            if read_pairs(path, consume, sources=(study_sources[path],)):
                raise ValueError(f"Unfinished last record in {path}")
        times.finish()
        _save_cache(cache, key, counts, groups, times, extras, post_hoc_excluded)

    if not counts:
        raise ValueError("No AGH or HEEDB pairs found.")
    results = summarize(counts, empty_reports="saved pairs", undefined_ratio=None)
    for path, source in study_sources.items():
        saved_summary = path.parent / "summary.json"
        if saved_summary.is_file():
            with saved_summary.open() as handle:
                original = json.load(handle)[source]
            excl = post_hoc_excluded[source]
            if excl["total"]:
                tqdm.write(
                    f"{source} post-hoc skip excluded {excl['total']:,} pairs "
                    f"(unchanged {excl['unchanged']:,}, edited {excl['edited']:,}, "
                    f"factual {excl['factual']:,}, preferential {excl['preferential']:,})."
                )
            expected = {
                "input_reports": original["input_reports"],
                "included_reports": original["included_reports"] - excl["total"],
                "edited_reports": original["edited_reports"] - excl["edited"],
                "category_counts": {
                    cat: original["category_counts"][cat] - excl[cat]
                    for cat in CATEGORIES
                },
            }
            for field, target in expected.items():
                if target != results[source][field]:
                    raise ValueError(f"{source}: {field} differs from {saved_summary}")
            del original
    return CohortResults(
        results, groups, times, extras, study_runs, methods,
        post_hoc_skip=skip_phrases,
        post_hoc_excluded={s: dict(cnt) for s, cnt in post_hoc_excluded.items()},
    )
