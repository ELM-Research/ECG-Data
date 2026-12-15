"""Compute EHJ-DH statistics, groupings, trends, and publication figures from saved pairs."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache, partial
from itertools import combinations
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryFile
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import offset_copy
from tqdm import tqdm

from ecg_data.analysis.software_v_human.edits import CHANGES
from ecg_data.analysis.software_v_human.llm_edits import CATEGORIES, SOURCES, STATUSES, TERM_METRICS, _count, summarize
from ecg_data.analysis.software_v_human.other_statements import (
    OtherStatementCounts,
    build_other_statement_rows,
)
from ecg_data.analysis.software_v_human.statistics import (
    ALPHA,
    compare_distributions,
    compare_proportions,
    fit_quarterly_trend,
    format_p,
    format_pct,
    ols_confidence_band,
    patient_cluster_summary,
    software_versions,
    wilson_ci,
)
from ecg_data.analysis.software_v_human.terms import TERMS
from ecg_data.preprocess.config.load import load_config

SOURCE_NAMES = {"agh": "AGH", "heedb_old": "HEEDB"}
CHANGE_NAMES = {
    "unchanged": "Unchanged",
    "added_only": "Added only",
    "deleted_only": "Deleted only",
    "both": "Added and deleted",
}
EDIT_CHANGES = ("added_only", "deleted_only", "both")
INPUT_NAMES = {
    "software_empty": "Automated report empty only",
    "physician_empty": "Physician report empty only",
    "both_empty": "Both reports empty",
    "missing": "Missing report",
    "invalid": "Malformed report",
    "skip_statement": "ED note phrase",
}
OTHER_CATEGORY = "Other statements only"

# Colorblind-safe, high-contrast EHJ-DH palette.
CRIMSON = "#B12929"
SLATE = "#4B5563"
INK = "#111827"
MUTED = "#6B7280"
GRID = "#E5E7EB"
BLUE_PREF = "#1F5A8A"
RED_FACT = "#C0392B"
GRAY_UNC = "#616870"
CHANGE_COLORS = {
    "unchanged": "#D1D5DB",
    "added_only": "#985604",
    "deleted_only": "#1F5A8A",
    "both": "#1F2937",
}
CATEGORY_COLORS = {
    "preferential": BLUE_PREF,
    "factual": RED_FACT,
    "uncertain": GRAY_UNC,
}
SOURCE_COLORS = {"agh": CRIMSON, "heedb_old": SLATE}
STATEMENT_CATEGORIES = ("preferential", "factual")
EXTENDED_TERM_METRICS = {
    "edit_rate": ("edited_report_count", "mentioned_report_count"),
    **{k: v for k, v in TERM_METRICS.items()},
}
METRIC_LABELS = {
    "edit_rate": "Statement edit rate",
    "ppv": "Statement retention rate",
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "npv": "Negative predictive value (NPV)",
}
_ACRONYM_PATTERN = re.compile(r"\b(stemi|wpw|qrs|ecg|st|qt|av|mi)\b", re.IGNORECASE)


def format_statement_label(statement):
    """Capitalize clinical acronyms for figure labels without changing exact lookup keys."""
    return _ACRONYM_PATTERN.sub(lambda match: match.group(0).upper(), statement)
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Gill Sans", "Myriad Pro", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}

HEED_ROOT = Path("/p01/whan/data/HEED")  # Metadata location in the reference analysis.
MIN_N = 5
DAYS_PER_YEAR = 365.25
# Bump when cached counts or their analysis change; styling can reuse them.
ANALYSIS_VERSION = 5


@dataclass
class StatementCounts:
    labels: dict = field(default_factory=lambda: defaultdict(Counter))
    added_labels: Counter = field(default_factory=Counter)
    deleted_labels: Counter = field(default_factory=Counter)
    agreements: dict = field(default_factory=dict)
    examples: dict = field(default_factory=lambda: defaultdict(list))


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


def count_statements(record, groups, labels, statements, examples=0):
    """Count each pair once per changed statement; retained statements do not qualify."""
    source = record["source"]
    if source not in SOURCE_NAMES:
        return
    group = groups.setdefault(source, {})
    added = {s.lower() for s in record.get("added") or []}
    deleted = {s.lower() for s in record.get("deleted") or []}
    changed = added | deleted
    primary_key = next(iter(labels.values()))
    primary_label = record.get(primary_key)

    for statement in changed & statements:
        if statement not in group:
            group[statement] = StatementCounts()
        current = group[statement]
        for key in labels.values():
            current.labels[key][record.get(key)] += 1
        if primary_label in CATEGORIES:
            if statement in added:
                current.added_labels[primary_label] += 1
            if statement in deleted:
                current.deleted_labels[primary_label] += 1
        for first, second in combinations(labels, 2):
            a, b = record.get(labels[first]), record.get(labels[second])
            if a is None or b is None:
                continue
            agreement = current.agreements.setdefault((first, second), [0, 0])
            agreement[0] += a == b
            agreement[1] += 1
        if examples and primary_label in CATEGORIES and len(current.examples[primary_label]) < examples:
            current.examples[primary_label].append(record)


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


def _snapshot(root, *, consume=None, keep_pairs=True, path=None, totals=None):
    root = Path(root)
    path = path or root / "pairs.jsonl"
    metadata = root / "run.json"
    run = json.loads(metadata.read_text()) if metadata.exists() else {
        "empty_reports": "unspecified", "undefined_ratio": None,
    }
    pairs, counts = [], {}

    def collect(record):
        _count(counts, record)
        if keep_pairs:
            pairs.append(record)
        if consume is not None:
            consume(record)

    incomplete = read_pairs(path, collect, sources=SOURCES.get(run.get("data_name"), SOURCE_NAMES))
    if totals is not None:
        for source, current in counts.items():
            total = totals.setdefault(source, {key: Counter() for key in current})
            for key, counter in current.items():
                total[key].update(counter)
    return {
        "run": run, "pairs": pairs, "incomplete_tail": incomplete,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "summary": summarize(counts, empty_reports=run["empty_reports"],
                             undefined_ratio=run["undefined_ratio"],
                             **{key: run.get(key, ()) for key in ("truncate", "remove", "skip")}),
        "names": {"source": SOURCE_NAMES, "change": CHANGE_NAMES, "input": INPUT_NAMES},
    }


def load_annotations(paths):
    results = []
    for path in tqdm(paths, desc="Reading annotations", unit="file"):
        data = json.loads(path.read_text())
        results.extend(data["annotators"] if "annotators" in data else [data])
    records, labels = {}, {"LLM": "model_category"}
    for number, result in enumerate(results, 1):
        name = f"Annotator {number}"
        labels[name] = name
        seen = set()
        for record in result["records"]:
            if record["source"] not in SOURCE_NAMES:
                continue
            key = record["source"], record["file"], record["pair_index"]
            if key in seen:
                raise ValueError(f"Duplicate pair in {name}: {key}")
            seen.add(key)
            saved = records.setdefault(key, dict(record))
            if any(saved.get(field) != record.get(field) for field in (
                "model_category", "software_report", "physician_report", "added", "deleted",
            )):
                raise ValueError(f"Reports or LLM labels differ for {key} in {name}.")
            saved[name] = record.get("human_category")
    return records.values(), labels


def clean_ax(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9CA3AF")
    ax.grid(axis=axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, color="#9CA3AF", pad=5)


def save_figure(fig, output, *, also_pdf=True):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor="white", bbox_inches="tight", dpi=300)
    if also_pdf and output.suffix.lower() == ".png":
        fig.savefig(output.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _ordered_sources(mapping):
    return [source for source in SOURCE_NAMES if source in mapping]


def _term_ratio(values, metric):
    if metric == "edit_rate":
        return values["edited_report_count"], values["mentioned_report_count"]
    numerator, denominator = TERM_METRICS[metric]
    return values[numerator], sum(values[key] for key in denominator)


# ---------------------------------------------------------------------------
# Publication Main Figures (EHJ-DH: compact, multi-panel, <= 4 main figures)
# ---------------------------------------------------------------------------


def plot_proportions(groups, output, *, heading, outcome, counts, count_format):
    """One row per dataset, with the same percentage scale for each group."""
    n_rows = sum(len(rows) for _, rows in groups)
    height = 0.39 * n_rows + 0.86
    fig, ax = plt.subplots(figsize=(7.5, height))
    fig.subplots_adjust(left=0.345, right=0.725, top=1 - 0.48 / height, bottom=0.38 / height)
    ax.set(xlim=(0, 100), xticks=range(0, 101, 25))
    ax.xaxis.set_major_formatter(PercentFormatter())
    clean_ax(ax, axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])

    for x, label, align in ((-0.88, heading, "left"), (-0.30, "Dataset", "left"),
                            (0.50, outcome, "center"), (1.36, counts, "right"),
                            (1.68, "Rate", "right")):
        ax.annotate(label, (x, 1), xycoords="axes fraction", xytext=(0, 10),
                    textcoords="offset points", ha=align, weight="bold", fontsize=10.5)

    labels = dict(transform=ax.get_yaxis_transform(), ha="right", va="center")
    y = 0
    for label, rows in groups:
        if y:
            ax.axhline(y - 0.5, xmin=-0.88, xmax=1.68, color=GRID, clip_on=False)
        ax.text(-0.88, y + (len(rows) - 1) / 2, label, transform=ax.get_yaxis_transform(),
                va="center", fontsize=10.5)
        for source, ci in rows.items():
            color = SOURCE_COLORS.get(source, INK)
            ax.text(-0.30, y, SOURCE_NAMES.get(source, source), va="center",
                    transform=ax.get_yaxis_transform(), color=color)
            if ci["n"]:
                ax.hlines(y, 100 * ci["ci_low"], 100 * ci["ci_high"], color=color, lw=2.2)
                marker = "o" if source == "agh" else "s"
                ax.plot(100 * ci["rate"], y, marker, color=color, ms=6.5, clip_on=False)
            ax.text(1.36, y, count_format.format(**ci) if ci["n"] else "–", **labels)
            ax.text(1.68, y, format_pct(ci["k"], ci["n"]), weight="bold", **labels)
            y += 1
    ax.set_ylim(y - 0.5, -0.5)
    save_figure(fig, output)


def _format_rate_with_ci(ci):
    if not ci or not ci.get("n"):
        return "–"
    digits = 0 if ci["n"] < 200 else 1
    lo = f"{100.0 * ci['ci_low']:.{digits}f}"
    hi = f"{100.0 * ci['ci_high']:.{digits}f}"
    return f"{format_pct(ci['k'], ci['n'])} ({lo}–{hi})"


def plot_grouped_proportions(sections, output, *, outcome, counts, count_format,
                             rate_heading="Rate", show_ci_text=False):
    """Multi-section proportion plot with shared percentage axis and tabular annotations."""
    row_counts = [sum(len(rows) for _, rows in groups) for _, _, groups in sections]
    row_h = 0.38
    top_in = 0.72
    bottom_in = 0.42
    gap_in = 0.86
    panel_heights = [n * row_h for n in row_counts]
    fig_w = 8.2 if show_ci_text else 7.8
    fig_h = top_in + sum(panel_heights) + gap_in * max(0, len(sections) - 1) + bottom_in
    avg_h = sum(panel_heights) / len(panel_heights)

    fig, axes = plt.subplots(
        len(sections), 1,
        figsize=(fig_w, fig_h),
        gridspec_kw={"height_ratios": row_counts, "hspace": gap_in / avg_h},
        squeeze=False,
    )
    if show_ci_text:
        left, right = 0.33, 0.70
        x_group, x_ds, x_count, x_rate = -0.88, -0.28, 1.24, 1.74
    else:
        left, right = 0.34, 0.71
        x_group, x_ds, x_count, x_rate = -0.90, -0.32, 1.42, 1.76
    fig.subplots_adjust(left=left, right=right, top=1 - top_in / fig_h, bottom=bottom_in / fig_h)

    for idx, (ax, (title, heading, groups)) in enumerate(zip(axes[:, 0], sections)):
        is_bottom = idx == len(sections) - 1
        ax.set(xlim=(0, 100), xticks=range(0, 101, 25))
        ax.xaxis.set_major_formatter(PercentFormatter())
        clean_ax(ax, axis="x")
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        if not is_bottom:
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x", length=0, labelbottom=False)

        title_tr = offset_copy(ax.transAxes, fig=fig, y=30, units="points")
        rule_tr = offset_copy(ax.transAxes, fig=fig, y=24, units="points")
        header_tr = offset_copy(ax.transAxes, fig=fig, y=8, units="points")

        ax.text(x_group, 1.0, title, transform=title_tr, ha="left", va="bottom",
                fontsize=11.0, fontweight="bold", color=INK)
        ax.plot([x_group, x_rate], [1.0, 1.0], transform=rule_tr, color=INK,
                linewidth=0.8, clip_on=False)
        for x_pos, col_label, align in (
            (x_group, heading, "left"),
            (x_ds, "Dataset", "left"),
            (0.50, outcome, "center"),
            (x_count, counts, "right"),
            (x_rate, rate_heading, "right"),
        ):
            ax.text(x_pos, 1.0, col_label, transform=header_tr, ha=align, va="bottom",
                    fontsize=9.8, fontweight="bold", color=SLATE)

        right_text = dict(transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=10.0)
        y = 0
        for label, rows in groups:
            if y:
                ax.axhline(y - 0.5, xmin=x_group, xmax=x_rate, color=GRID, linewidth=0.9, clip_on=False)
            ax.text(x_group, y + (len(rows) - 1) / 2.0, label, transform=ax.get_yaxis_transform(),
                    va="center", fontsize=10.0, fontweight="bold", color=INK)
            for source, ci in rows.items():
                color = SOURCE_COLORS.get(source, INK)
                ax.text(x_ds, y, SOURCE_NAMES.get(source, source), va="center",
                        transform=ax.get_yaxis_transform(), color=color, fontweight="bold", fontsize=10.0)
                if ci and ci.get("n"):
                    ax.hlines(y, 100.0 * ci["ci_low"], 100.0 * ci["ci_high"], color=color, lw=2.2)
                    marker = "o" if source == "agh" else "s"
                    ax.plot(100.0 * ci["rate"], y, marker, color=color, ms=6.5, clip_on=False)
                count_str = count_format.format(**ci) if (ci and ci.get("n")) else "–"
                rate_str = _format_rate_with_ci(ci) if show_ci_text else (
                    format_pct(ci["k"], ci["n"]) if (ci and ci.get("n")) else "–"
                )
                ax.text(x_count, y, count_str, color=INK, **right_text)
                ax.text(x_rate, y, rate_str, weight="bold", color=INK, **right_text)
                y += 1
        ax.set_ylim(y - 0.5, -0.5)
    save_figure(fig, output)


def plot_figure_1_overall(stats_payload, output):
    """Print-scaled Figure 1: literal edits (A), LLM categories (B), and category by edit type (C)."""
    overall = stats_payload["overall"]
    by_type = stats_payload["edit_type_by_category"]
    sources = _ordered_sources(overall)

    fig = plt.figure(figsize=(7.4, 6.8), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 0.95], hspace=0.14, wspace=0.18)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # Panel A: Literal report edit types (100% stack over all retained reports).
    positions = np.arange(len(sources)) * 1.15
    bar_w = 0.48
    min_inside_height = 12  # Percent of a vertical stack needed for label clearance.
    change_rows = [(key, CHANGE_NAMES[key], CHANGE_COLORS[key]) for key in CHANGES]
    for pos, source in zip(positions, sources):
        item = overall[source]
        total = item["included_reports"]
        bottom = 0.0
        small = []
        for key, _, color in change_rows:
            count = item["change_types"][key]["k"]
            height = 100.0 * count / total if total else 0.0
            ax_a.bar(pos, height, bar_w, bottom=bottom, color=color, edgecolor="white", linewidth=0.9)
            if height >= min_inside_height:
                text_color = INK if key == "unchanged" else "white"
                ax_a.text(pos, bottom + height / 2.0, format_pct(count, total),
                          ha="center", va="center", color=text_color, fontsize=7.5)
            elif count:
                small.append((count, color, bottom + height / 2.0, None))
            bottom += height
        _annotate_small_segments(ax_a, pos, small, total, half_width=bar_w / 2.0, show_count=False)
        edited = item["edit_rate"]["k"]
        ax_a.text(pos, 102.5, f"Edited: {format_pct(edited, total)}\n(n={total:,})",
                  ha="center", va="bottom", fontsize=8.5, color=MUTED)

    ax_a.set(ylim=(0, 118), ylabel="Retained report pairs (%)",
             xticks=positions, xticklabels=[SOURCE_NAMES[s] for s in sources],
             xlim=(-0.50, positions[-1] + 0.78))
    ax_a.set_yticks(range(0, 101, 20))
    ax_a.yaxis.set_major_formatter(PercentFormatter())
    ax_a.set_title("A   Report edit types", loc="left", fontsize=11.5, fontweight="bold", pad=10)
    ax_a.legend(handles=[Patch(facecolor=c, label=lbl) for _, lbl, c in change_rows],
                loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False,
                fontsize=9.5, columnspacing=0.9, handlelength=1.1)
    clean_ax(ax_a)

    # Panel B: LLM categories (100% stack over classified edited reports).
    cat_rows = [(key, key.title(), CATEGORY_COLORS[key]) for key in CATEGORIES]
    for pos, source in zip(positions, sources):
        item = overall[source]
        total = item["classification_coverage"]["k"]
        bottom = 0.0
        small = []
        for key, lbl, color in cat_rows:
            count = item["llm_categories"][key]["k"]
            height = 100.0 * count / total if total else 0.0
            ax_b.bar(pos, height, bar_w, bottom=bottom, color=color, edgecolor="white", linewidth=0.9)
            if height >= min_inside_height:
                ax_b.text(pos, bottom + height / 2.0, format_pct(count, total),
                          ha="center", va="center", color="white", fontsize=7.5)
            elif count:
                prefix = lbl if height < 0.5 else None
                small.append((count, color, bottom + height / 2.0, prefix))
            bottom += height
        _annotate_small_segments(ax_b, pos, small, total, half_width=bar_w / 2.0, show_count=False)
        ax_b.text(pos, 102.5, f"n={total:,}" if total else "n=0",
                  ha="center", va="bottom", fontsize=8.5, color=MUTED)

    ax_b.set(ylim=(0, 118), ylabel="Classified edited pairs (%)",
             xticks=positions, xticklabels=[SOURCE_NAMES[s] for s in sources],
             xlim=(-0.50, positions[-1] + 0.78))
    ax_b.set_yticks(range(0, 101, 20))
    ax_b.yaxis.set_major_formatter(PercentFormatter())
    ax_b.set_title("B   Model labels", loc="left", fontsize=11.5, fontweight="bold", pad=10)
    ax_b.legend(handles=[Patch(facecolor=c, label=lbl) for _, lbl, c in cat_rows],
                loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False,
                fontsize=9.5, columnspacing=0.9, handlelength=1.1)
    clean_ax(ax_b)

    # Panel C: LLM categories stratified by literal edit type (horizontal 100% stacked bars).
    y_coords, y_labels, group_centers = [], [], []
    bar_h = 0.40 if len(sources) > 1 else 0.48
    gap = 1.38 if len(sources) > 1 else 1.0
    for idx, change in enumerate(EDIT_CHANGES):
        base = idx * gap
        group_centers.append(base)
        top_bar_y = base - ((len(sources) - 1) / 2.0) * (bar_h + 0.06)
        if len(sources) > 1:
            ax_c.text(0.0, top_bar_y - bar_h / 2.0 - 0.10, CHANGE_NAMES[change],
                      ha="left", va="bottom", fontsize=9.5, fontweight="bold", color=INK)
        for s_idx, source in enumerate(sources):
            offset = (s_idx - (len(sources) - 1) / 2.0) * (bar_h + 0.06)
            y = base + offset
            y_coords.append(y)
            y_labels.append(SOURCE_NAMES[source])
            entry = by_type[source]["by_change_type"][change]
            total = entry["classified"]
            left = 0.0
            for cat in CATEGORIES:
                cnt = entry[cat]["k"]
                pct = 100.0 * cnt / total if total else 0.0
                ax_c.barh(y, pct, left=left, height=bar_h, color=CATEGORY_COLORS[cat],
                          edgecolor="white", linewidth=0.8)
                if pct >= 9.0:
                    ax_c.text(left + pct / 2.0, y, format_pct(cnt, total),
                              ha="center", va="center", color="white", fontsize=7.5)
                left += pct
            ax_c.text(101.5, y, f"n={total:,}" if total else "n=0",
                      va="center", ha="left", fontsize=9, color=MUTED)

    ax_c.set_xlim(0, 124)
    ax_c.set_ylim(group_centers[-1] + 0.62, -0.72)
    ax_c.set_xticks((0, 25, 50, 75, 100))
    ax_c.xaxis.set_major_formatter(PercentFormatter())
    ax_c.set_xlabel("Classified edited pairs (%)")
    if len(sources) > 1:
        ax_c.set_yticks(y_coords)
        ax_c.set_yticklabels(y_labels, fontsize=10, color=MUTED)
    else:
        ax_c.set_yticks(group_centers)
        ax_c.set_yticklabels([CHANGE_NAMES[c] for c in EDIT_CHANGES], fontsize=10)
    ax_c.set_title("C   Model label by edit type", loc="left", fontsize=11.5, fontweight="bold", pad=10)
    clean_ax(ax_c, axis="x")
    ax_c.spines["left"].set_visible(False)
    ax_c.spines["bottom"].set_bounds(0, 100)

    save_figure(fig, output)


def _annotate_small_segments(ax, pos, small, total, *, half_width=0.28, show_count=True):
    """Label small nonzero stack segments cleanly beside a vertical bar."""
    if not small:
        return
    step = 11.0 if show_count else 7.8
    label_heights = []
    for item in small:
        center = item[2]
        label_heights.append(max(center, label_heights[-1] + step if label_heights else 8.0))
    ceiling = 93.0
    for item, y_text in reversed(list(zip(small, label_heights))):
        count, color, center = item[:3]
        prefix = item[3] if len(item) > 3 else None
        y_text = min(y_text, ceiling)
        pct = format_pct(count, total)
        if show_count:
            text = f"{pct}\n(n={count:,})"
        elif prefix:
            text = f"{prefix}\n{pct}"
        else:
            text = pct
        ax.annotate(
            text,
            xy=(pos + half_width, center),
            xytext=(pos + half_width + 0.07, y_text),
            ha="left", va="center", color=color if prefix else INK,
            fontsize=7.0 if prefix else (8.0 if show_count else 7.5),
            linespacing=1.05,
            arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.9},
        )
        ceiling = y_text - step


def _slope_summary(fit):
    if fit is None:
        return "trend unavailable"
    slope = f"{fit['slope_pp_per_year']:+.2f} pp/yr"
    if fit["ci_low"] is None:
        return slope
    return f"{slope} (95% CI {fit['ci_low']:+.2f} to {fit['ci_high']:+.2f}; {format_p(fit['p_value'])})"


def _plot_trend_series(ax, bins, rate_key, fit, *, color, label, marker="o"):
    eligible = sorted(
        (row for row in bins if row["used"] and row.get(rate_key) is not None),
        key=lambda row: row["quarter"],
    )
    if not eligible:
        return False
    rates = _time_rates(bins, rate_key=rate_key)
    ax.plot(rates.index, rates.values, marker=marker, markersize=2.0, linewidth=1.3,
            color=color, alpha=0.90, label=label)
    if fit is None:
        return True

    dates = pd.to_datetime([row["quarter"] for row in eligible])
    timestamps = np.array([np.datetime64(row["quarter"][:10], "D") for row in eligible])
    x_obs = (timestamps - timestamps[0]).astype("timedelta64[D]").astype(float) / DAYS_PER_YEAR
    y_obs = np.array([100.0 * row[rate_key] for row in eligible], dtype=float)
    x_grid = np.linspace(0.0, x_obs[-1], 80)
    date_grid = dates[0] + pd.to_timedelta(x_grid * DAYS_PER_YEAR, unit="D")

    band = ols_confidence_band(x_grid, x_obs, y_obs) if fit["ci_low"] is not None else None

    if band is not None:
        y_pred, lo, hi = band
        ax.fill_between(date_grid, np.clip(lo, 0, 100), np.clip(hi, 0, 100),
                        color=color, alpha=0.14, linewidth=0)
        ax.plot(date_grid, np.clip(y_pred, 0, 100), linestyle="--", color=color, linewidth=1.8)
    else:
        y_end = [fit["intercept"], fit["intercept"] + fit["slope_pp_per_year"] * x_obs[-1]]
        ax.plot([dates[0], dates[-1]], np.clip(y_end, 0, 100), linestyle="--", color=color, linewidth=1.8)
    return True


def plot_figure_2_temporal(overall_trends, output):
    """Quarterly observed edit rates by dataset."""
    sources = _ordered_sources(overall_trends)
    fig, axes = plt.subplots(len(sources), 1, figsize=(7.4, 2.55 * len(sources) + 0.65),
                             sharex=False, sharey=True, squeeze=False, layout="constrained")
    specs = [
        ("rate", INK, "All edits", "o"),
        ("factual_rate", RED_FACT, "Factual edits", "s"),
        ("preferential_rate", BLUE_PREF, "Preferential edits", "^"),
    ]
    for idx, (ax, source) in enumerate(zip(axes[:, 0], sources)):
        series = overall_trends[source]
        for key, color, label, marker in specs:
            _plot_trend_series(ax, series["bins"], key, None, color=color, label=label, marker=marker)
        timestamp = "report edit date" if source == "agh" else "privacy-shifted acquisition date"
        ax.set_title(f"{chr(65 + idx)}   {SOURCE_NAMES[source]} ({timestamp})",
                     loc="left", fontsize=11.5, fontweight="bold", pad=8)
        ax.set(ylim=(0, 100), yticks=(0, 25, 50, 75, 100), ylabel="Edited (% of retained pairs)")
        ax.yaxis.set_major_formatter(PercentFormatter())
        clean_ax(ax)
        if any(row["used"] for row in series["bins"]):
            locator = AutoDateLocator(minticks=5, maxticks=9)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        else:
            ax.text(0.5, 0.5, "No eligible quarters", transform=ax.transAxes, ha="center", color=MUTED)
    axes[-1, 0].set_xlabel("Calendar year")
    handles = [Line2D([], [], color=c, marker=m, markersize=5, linewidth=1.6, label=label)
               for _, c, label, m in specs]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False,
               fontsize=10, columnspacing=1.4)
    save_figure(fig, output)


def plot_figure_3_categories(clinical, output):
    """Print-scaled clinical-category comparison sorted by mean edit rate."""
    sources = _ordered_sources(clinical)
    named = [c for c in clinical[sources[0]] if c != OTHER_CATEGORY]

    def _mean_edit_rate(cat):
        rates = [clinical[s][cat]["edit_rate"]["rate"] for s in sources
                 if clinical[s][cat]["edit_rate"] and clinical[s][cat]["edit_rate"]["rate"] is not None]
        return sum(rates) / len(rates) if rates else -1.0

    named.sort(key=lambda c: (-_mean_edit_rate(c), c))
    has_other = any(OTHER_CATEGORY in clinical[s] and clinical[s][OTHER_CATEGORY]["classified"] for s in sources)
    categories = named + ([OTHER_CATEGORY] if has_other else [])

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 5.4), sharey=True, layout="constrained")
    markers = {"agh": "o", "heedb_old": "s"}
    panels = (
        ("A   Category edit rate", "Edited (% of report pairs\ncontaining any statement in category)"),
        ("B   Classified as factual", "Factual (% of edited report pairs)"),
    )
    for panel, (ax, (title, xlabel)) in enumerate(zip(axes, panels)):
        for row in range(len(categories)):
            if row % 2 == 1:
                ax.axhspan(row - 0.5, row + 0.5, color="#F9FAFB", zorder=0)
        if has_other:
            ax.axhline(len(named) - 0.5, color="#9CA3AF", linestyle="--", linewidth=0.9, zorder=1)
        for i, source in enumerate(sources):
            for row, category in enumerate(categories):
                entry = clinical[source][category]
                ci = entry["edit_rate"] if panel == 0 else entry["llm_categories"]["factual"]
                if not ci or ci["rate"] is None:
                    if panel == 0 and i == 0 and category == OTHER_CATEGORY:
                        ax.text(50, row, "N/A*", ha="center", va="center", fontsize=9.5, color=MUTED)
                    continue
                y = row + 0.28 * (i - (len(sources) - 1) / 2.0)
                ax.hlines(y, 100 * ci["ci_low"], 100 * ci["ci_high"],
                          color=SOURCE_COLORS[source], linewidth=1.8, zorder=3)
                ax.plot(100 * ci["rate"], y, markers[source], ms=6.2,
                        color=SOURCE_COLORS[source], zorder=4)
        ax.set(xlim=(-3, 103), xticks=(0, 25, 50, 75, 100))
        ax.set_xlabel(xlabel, fontsize=9.8)
        ax.xaxis.set_major_formatter(PercentFormatter())
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=8)
        clean_ax(ax, axis="x")

    axes[0].set(yticks=range(len(categories)), ylim=(len(categories) - 0.5, -0.5))
    axes[0].set_yticklabels([fill(c, 26) for c in categories], fontsize=10)
    handles = [Line2D([], [], color=SOURCE_COLORS[s], marker=markers[s], markersize=6.5,
                      linestyle="none", label=SOURCE_NAMES[s]) for s in sources]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(sources),
               frameon=False, fontsize=10.5, handletextpad=0.35, columnspacing=1.5)
    save_figure(fig, output)


def top_edited_terms(terms_stats, sources, *, top_n=15):
    """Return top_n statements by combined edited pairs, ordered by mean edit rate."""
    all_terms = list(terms_stats[sources[0]])
    ranked = sorted(
        (t for t in all_terms if sum(terms_stats[s][t]["edited"] for s in sources) > 0),
        key=lambda t: (-sum(terms_stats[s][t]["edited"] for s in sources), t),
    )[:top_n]

    def _mean_edit_rate(term):
        rates = [terms_stats[s][term]["edit_rate"]["rate"] for s in sources
                 if terms_stats[s][term]["edit_rate"]["rate"] is not None]
        return sum(rates) / len(rates) if rates else -1.0

    return sorted(ranked, key=lambda t: (-_mean_edit_rate(t), t))


def plot_figure_statements(terms_stats, output, *, top_n=15):
    """Print-scaled top edited predefined statements: edit rate and retention rate."""
    sources = _ordered_sources(terms_stats)
    ranked = top_edited_terms(terms_stats, sources, top_n=top_n)
    if not ranked:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(7.8, max(4.6, 0.36 * len(ranked) + 1.1)),
                             sharey=True, layout="constrained")
    markers = {"agh": "o", "heedb_old": "s"}
    panels = (
        ("edit_rate", "A   Statement edit rate", "Edited (% of report pairs\ncontaining statement in either report)"),
        ("ppv", "B   Statement retention rate", "Retained (% of automated reports\ncontaining statement)"),
    )
    for ax, (metric_key, title, xlabel) in zip(axes, panels):
        for row in range(len(ranked)):
            if row % 2 == 1:
                ax.axhspan(row - 0.5, row + 0.5, color="#F9FAFB", zorder=0)
        for i, source in enumerate(sources):
            for row, term in enumerate(ranked):
                ci = terms_stats[source][term][metric_key]
                if not ci or ci["rate"] is None:
                    continue
                y = row + 0.28 * (i - (len(sources) - 1) / 2.0)
                ax.hlines(y, 100 * ci["ci_low"], 100 * ci["ci_high"],
                          color=SOURCE_COLORS[source], linewidth=1.6, zorder=3)
                ax.plot(100 * ci["rate"], y, markers[source], ms=5.8,
                        color=SOURCE_COLORS[source], zorder=4)
        ax.set(xlim=(-3, 103), xticks=(0, 25, 50, 75, 100))
        ax.set_xlabel(xlabel, fontsize=9.8)
        ax.xaxis.set_major_formatter(PercentFormatter())
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=8)
        clean_ax(ax, axis="x")

    axes[0].set(yticks=range(len(ranked)), ylim=(len(ranked) - 0.5, -0.5))
    axes[0].set_yticklabels([fill(format_statement_label(t), 28) for t in ranked], fontsize=9.8)
    handles = [Line2D([], [], color=SOURCE_COLORS[s], marker=markers[s], markersize=6.5,
                      linestyle="none", label=SOURCE_NAMES[s]) for s in sources]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(sources),
               frameon=False, fontsize=10.5, handletextpad=0.35, columnspacing=1.5)
    save_figure(fig, output)
    return True


def plot_rates(results, rows, values, *, title, output, also_pdf=True):
    """Compare dataset percentages with grouped bars and 95% Wilson CIs."""
    sources = _ordered_sources(results)
    fig, ax = plt.subplots(figsize=(max(7.5, len(rows) * 2.4), 5.4))
    width = 0.68 / len(sources)
    single_rate = len(rows) == 1
    for index, source in enumerate(sources):
        for position, (key, _) in enumerate(rows):
            n, d = values(results[source], key)
            ci = wilson_ci(n, d)
            x = index if single_rate else position + (index - (len(sources) - 1) / 2) * width
            rate = 100.0 * ci["rate"] if ci["rate"] is not None else 0.0
            ax.bar(x, rate, 0.52 if single_rate else width * 0.88,
                   color=SOURCE_COLORS[source], edgecolor="white",
                   label=SOURCE_NAMES[source] if position == 0 else None)
            if ci["rate"] is not None:
                lo = rate - 100.0 * ci["ci_low"]
                hi = 100.0 * ci["ci_high"] - rate
                ax.errorbar(x, rate, yerr=[[lo], [hi]], fmt="none",
                            ecolor=INK, elinewidth=1.2, capsize=3)
            ax.text(x, min(109.0, rate + 2.2), f"{format_pct(n, d)}\n(n={n:,})",
                    ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    tick_labels = [SOURCE_NAMES[s] for s in sources] if single_rate else [fill(label, 18) for _, label in rows]
    ax.set(ylim=(0, 118), ylabel="Report pairs (%)", xticks=range(len(tick_labels)),
           xticklabels=tick_labels, xlim=(-0.6, len(tick_labels) - 0.4))
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_title(title, loc="left", fontweight="bold", pad=14)
    if len(sources) > 1 and not single_rate:
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=len(sources))
    elif not single_rate:
        ax.set_xlabel(SOURCE_NAMES[sources[0]], labelpad=10)
    clean_ax(ax)
    save_figure(fig, output, also_pdf=also_pdf)


def plot_distribution(results, rows, denominator, *, title, output, spacing=1.0, also_pdf=True):
    """A 100% stack per dataset; the same label always has the same color."""
    sources = _ordered_sources(results)
    width = max(7.0, 3.6 * len(sources)) + 2.4 * (spacing - 1) * max(0, len(sources) - 1)
    fig, ax = plt.subplots(figsize=(width, 5.6))
    positions = [index * spacing for index in range(len(sources))]
    for position, source in zip(positions, sources):
        metrics = results[source]
        total = metrics[denominator]
        bottom = 0.0
        small = []
        for key, _, color, field in rows:
            count = metrics[field].get(key, 0)
            height = 100.0 * count / total if total else 0.0
            ax.bar(position, height, 0.56, bottom=bottom, color=color, edgecolor="white", linewidth=1.0)
            if height >= 8.5:
                text_color = INK if key == "unchanged" else "white"
                ax.text(position, bottom + height / 2.0, format_pct(count, total),
                        ha="center", va="center", color=text_color, fontsize=11, fontweight="bold")
            elif count:
                small.append((count, color, bottom + height / 2.0))
            bottom += height
        _annotate_small_segments(ax, position, small, total)
        ax.text(position, 102.5, f"n={total:,}" if total else "No eligible pairs",
                ha="center", va="bottom", fontsize=10.5, color=MUTED)
    ax.set(ylim=(0, 114), ylabel="Report pairs (%)", xticks=positions,
           xticklabels=[SOURCE_NAMES[s] for s in sources],
           xlim=(-0.55, positions[-1] + 0.85))
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_title(title, loc="left", fontweight="bold", pad=14)
    ax.legend(handles=[Patch(facecolor=color, label=label) for _, label, color, _ in rows],
              loc="upper center", bbox_to_anchor=(0.5, -0.14),
              ncol=min(2, len(rows)), frameon=False)
    clean_ax(ax)
    save_figure(fig, output, also_pdf=also_pdf)


def qc_plots(results, output, *, also_pdf=True):
    """Pipeline quality-control plots for Supplementary Material."""
    jobs = [
        partial(
            plot_rates, results, list(INPUT_NAMES.items()),
            lambda metrics, key: (metrics["input_status_counts"].get(key, 0), metrics["input_reports"]),
            title="Input report exclusions",
            output=output / "01_input_quality.png",
            also_pdf=also_pdf,
        ),
        partial(
            plot_distribution, results,
            [(key, key.title(), color, "status_counts") for key, color in zip(
                STATUSES, (INK, "#D1D5DB", BLUE_PREF, RED_FACT))],
            "input_reports", title="Processing outcomes",
            output=output / "02_processing_status.png",
            also_pdf=also_pdf,
        ),
        partial(
            plot_rates, results,
            [("classified_reports", "Successfully classified"), ("skipped_reports", "Skipped")],
            lambda metrics, key: (metrics[key], metrics["edited_reports"]),
            title="LLM classification coverage",
            output=output / "03_classification_coverage.png",
            also_pdf=also_pdf,
        ),
    ]
    attempts = sorted({number for metrics in results.values() for number in metrics["attempt_counts"]})
    if attempts:
        jobs.append(partial(
            plot_rates, results,
            [(number, f"{number} attempt{'s' if number != 1 else ''}") for number in attempts],
            lambda metrics, key: (metrics["attempt_counts"].get(key, 0), metrics["edited_reports"]),
            title="LLM classification attempts",
            output=output / "04_attempts.png",
            also_pdf=also_pdf,
        ))
    return jobs


def main_plots(results, output, *, also_pdf=True):
    """Retain individual legacy summary figures (used by annotate_llm_edits and single-dataset views)."""
    jobs = [
        partial(
            plot_rates, results, [("edited", "Any physician edit")],
            lambda metrics, _: (metrics["edited_reports"], metrics["included_reports"]),
            title="Physician edit rate",
            output=output / "01_edit_rate.png",
            also_pdf=also_pdf,
        ),
        partial(
            plot_distribution, results,
            [(key, CHANGE_NAMES[key], CHANGE_COLORS[key], "report_counts") for key in CHANGES],
            "included_reports", title="Report edit types",
            output=output / "02_change_types.png",
            spacing=1.25 if len(results) > 1 else 1.0,
            also_pdf=also_pdf,
        ),
        partial(
            plot_distribution, results,
            [(key, key.title(), CATEGORY_COLORS[key], "category_counts") for key in CATEGORIES],
            "classified_reports", title="Model labels",
            output=output / "04_category_rates.png",
            also_pdf=also_pdf,
        ),
        *qc_plots(results, output / "qc", also_pdf=also_pdf),
    ]
    return jobs


def plot_jobs(jobs, desc="Plotting figures"):
    with plt.rc_context(STYLE):
        for job in tqdm(jobs, desc=desc, unit="figure"):
            job()


def _plot_llm(results, output):
    """Keep the annotation export's plotting entry point."""
    plot_jobs(main_plots(results, Path(output), also_pdf=False), desc="Plotting main figures")


def plot_statements(groups, labels, statements, output, category=""):
    """Supplementary 69-term preferential vs. factual breakdown (EHJ percentage precision)."""
    sources = _ordered_sources(groups)
    comparisons = list(combinations(labels, 2))
    row_height = 0.58 * len(labels) + 0.36 * len(comparisons) + 0.30
    label_width = 4.6 if comparisons else 3.8
    column_width = 6.2
    width = label_width + column_width * len(sources) + 0.5
    height = 1.5 + row_height * len(statements) + 0.5
    fig, axes = plt.subplots(len(statements), len(sources), figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=label_width / width, right=1 - 2.2 / width,
                        top=1 - 1.5 / height, bottom=0.45 / height, wspace=0.95, hspace=0.28)
    title = category or ("Annotation labels and agreement" if comparisons else "Model labels by statement")
    fig.text(0.2 / width, 1 - 0.18 / height, title, fontsize=16, fontweight="bold", va="top")
    fig.legend(handles=[Patch(color=CATEGORY_COLORS[key], label=key.title()) for key in STATEMENT_CATEGORIES],
               loc="upper left", bbox_to_anchor=(0.15 / width, 1 - 0.58 / height), ncol=2, frameon=False)
    for column, source in enumerate(sources):
        axes[0, column].set_title(SOURCE_NAMES[source], loc="left", fontsize=13, fontweight="bold", pad=12)
        for row, statement in enumerate(statements):
            ax = axes[row, column]
            current = groups[source].get(statement, StatementCounts())
            ax.set(xlim=(0, 100), ylim=(len(labels) + 0.5 * len(comparisons) - 0.35, -0.6))
            ax.set_xticks((0, 50, 100))
            ax.xaxis.set_major_formatter(PercentFormatter())
            ax.set_yticks([])
            ax.tick_params(axis="x", labelbottom=row == len(statements) - 1)
            clean_ax(ax, "x")
            ax.spines[["left", "bottom"]].set_visible(False)
            if column == 0:
                fig.text(0.2 / width, (ax.get_position().y0 + ax.get_position().y1) / 2.0,
                         fill(statement, 28), fontsize=11, va="center")
            for y, (name, key) in enumerate(labels.items()):
                counts = current.labels[key]
                total = sum(counts[cat] for cat in STATEMENT_CATEGORIES)
                left = 0.0
                for label in STATEMENT_CATEGORIES:
                    pct = 100.0 * counts[label] / total if total else 0.0
                    ax.barh(y, pct, left=left, height=0.52, color=CATEGORY_COLORS[label], edgecolor="white")
                    if pct >= 15.0:
                        ax.text(left + pct / 2.0, y, format_pct(counts[label], total),
                                ha="center", va="center", color="white", fontsize=10, fontweight="bold")
                    left += pct
                if len(labels) > 1:
                    ax.text(-0.03, y, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=10)
                detail = (f"n={total:,}  (Pref: {counts['preferential']:,}; Fact: {counts['factual']:,})"
                          if total else "n=0")
                ax.text(1.03, y, detail, transform=ax.get_yaxis_transform(), va="center", fontsize=9.5, color=MUTED)
                if not total:
                    ax.text(50, y, "N/A", ha="center", va="center", fontsize=10.5, color=MUTED)
            for index, comparison in enumerate(comparisons):
                n, d = current.agreements.get(comparison, (0, 0))
                detail = f"{' / '.join(comparison)}: {format_pct(n, d)}"
                ax.text(0, len(labels) - 0.25 + 0.5 * index, detail, fontsize=9.5, color=MUTED, va="center")
    save_figure(fig, output)


def category_slug(category):
    return category.lower().replace(" / ", "_").replace(" ", "_") or "selected_statements"


def statement_plots(groups, labels, selections, output):
    if not groups:
        return []
    return [partial(plot_statements, groups, labels, statements, output / f"{category_slug(category)}.png", category)
            for category, statements in selections.items()]


def plot_term_metrics(results, statements, metric, output, category="", *, also_pdf=True):
    """Supplementary 69-term statement metrics with 95% Wilson confidence intervals."""
    sources = _ordered_sources(results)
    title = METRIC_LABELS[metric]
    label_width, column_width = 4.0, 5.8
    width = label_width + column_width * len(sources) + 0.6
    title = fill(f"{category} — {title}" if category else title, int(width * 5))
    header = 1.0 + 0.35 * title.count("\n")
    height = header + 0.62 * len(statements) + 0.55
    fig, axes = plt.subplots(1, len(sources), figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=label_width / width, right=1 - 2.0 / width,
                        top=1 - header / height, bottom=0.45 / height, wspace=0.72)
    fig.text(0.2 / width, 1 - 0.16 / height, title, fontsize=15, fontweight="bold", va="top")

    for column, source in enumerate(sources):
        metrics = results[source]
        ax = axes[0, column]
        ax.set_title(SOURCE_NAMES[source], loc="left", fontsize=12.5, fontweight="bold", pad=10)
        ax.set(xlim=(0, 104), ylim=(len(statements) - 0.5, -0.5), yticks=[])
        ax.set_xticks((0, 25, 50, 75, 100))
        ax.xaxis.set_major_formatter(PercentFormatter())
        clean_ax(ax, "x")
        ax.spines[["left", "bottom"]].set_visible(False)
        for row, statement in enumerate(statements):
            values = metrics["terms"].get(statement, {
                "retained": 0, "added": 0, "deleted": 0,
                "absent_from_both": metrics["included_reports"],
                "edited_report_count": 0, "mentioned_report_count": 0,
            })
            n, d = _term_ratio(values, metric)
            ci = wilson_ci(n, d)
            if ci["rate"] is not None:
                rate = 100.0 * ci["rate"]
                lo = rate - 100.0 * ci["ci_low"]
                hi = 100.0 * ci["ci_high"] - rate
                ax.barh(row, rate, height=0.52, color=SOURCE_COLORS[source], alpha=0.88)
                ax.errorbar(rate, row, xerr=[[lo], [hi]], fmt="none",
                            ecolor=INK, elinewidth=1.2, capsize=2.5)
                ci_text = f"{format_pct(n, d)} [{100 * ci['ci_low']:.1f}–{100 * ci['ci_high']:.1f}%]" if d >= 200 else (
                    f"{format_pct(n, d)} [{100 * ci['ci_low']:.0f}–{100 * ci['ci_high']:.0f}%]"
                )
                ax.text(1.03, row, f"{ci_text}\n{n:,} / {d:,}",
                        transform=ax.get_yaxis_transform(), va="center", fontsize=8.8, color=MUTED)
            else:
                ax.text(1.03, row, "N/A (0 / 0)", transform=ax.get_yaxis_transform(),
                        va="center", fontsize=8.8, color=MUTED)
            if column == 0:
                ax.text(-0.04, row, fill(format_statement_label(statement), 28), transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=10.5)
    save_figure(fig, output, also_pdf=also_pdf)


def term_plots(results, selections, output, *, also_pdf=True):
    return [
        partial(plot_term_metrics, results, statements, metric,
                output / category_slug(category) / f"{metric}.png", category, also_pdf=also_pdf)
        for category, statements in selections.items()
        for metric in EXTENDED_TERM_METRICS
    ]


# ---------------------------------------------------------------------------
# Temporal Aggregation & Trend Plots
# ---------------------------------------------------------------------------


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
    return [(None if pd.isna(date) else date.to_pydatetime(), row.get(patient_field))
            for date, row in zip(quarters, rows)]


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


def _heed_time(path, link_patients):
    instance = np.load(path, allow_pickle=True).item()
    quarter = _quarter(instance.get("ECGAcquisitionTime"))
    legacy = None
    if (quarter is None or link_patients) and instance.get("file_path"):
        try:
            institution, name = _heed_key(instance["file_path"])
        except ValueError:
            if quarter is None:
                raise
        else:
            legacy = institution, _file_name(name)
    return quarter, legacy


def _metadata_lookup(path, names, link_patients):
    columns = {"FileID", "FileName", "ECGAcquisitionTime"}
    if link_patients:
        columns.add("BDSPPatientID")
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
            patients = matched.get("BDSPPatientID", pd.Series(None, index=matched.index, dtype=object))
            dates = pd.to_datetime(matched["ECGAcquisitionTime"], format="ISO8601", errors="coerce")
            quarters = dates.dt.to_period("Q").dt.start_time
            for name, quarter, patient in zip(matched[key], quarters, patients):
                metadata = (None if pd.isna(quarter) else quarter.to_pydatetime(),
                            None if pd.isna(patient) else patient)
                if name in lookup and lookup[name] != metadata:
                    raise ValueError(f"Conflicting metadata for {name} in {path}")
                lookup[name] = metadata
    return lookup, key


class TimeCounts:
    def __init__(self, statements, heed_root=HEED_ROOT, workers=8, *, patient_field=None):
        self.statements = set(statements)
        self.heed_root = Path(heed_root)
        self.counts = defaultdict(lambda: defaultdict(Counter))
        self.coverage = defaultdict(Counter)
        self.pending = {}
        self.patient_field = patient_field
        self.patients = defaultdict(dict)
        self.cluster_summary = {}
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
        quarter, patient = dates[index]
        self._count_patient(source, patient, llm_category, status)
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
                    quarter, patient = lookup.get(name if key == "FileName" else Path(name).name, (None, None))
                    # BDSPPatientID identifies a subject across the HEEDB source files.
                    self._count_patient("heedb_old", patient, category, status)
                    if changes is not None:
                        if quarter is None:
                            self.coverage["heedb_old"][missing] += 1
                        else:
                            self._add("heedb_old", quarter, changes, category, status)
                del lookup
        if self.patient_field:
            self.cluster_summary = {s: patient_cluster_summary(self.patients[s].values()) for s in self.coverage}
            self.patients.clear()
        self.pending.clear()
        for source, counts in self.coverage.items():
            exclusions = {key: n for key, n in counts.items() if key not in ("included", "dated")}
            tqdm.write(f"{source} time coverage: {counts['dated']:,} / {counts['included']:,} included pairs; "
                       f"exclusions: {exclusions}")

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


def _cache_key(paths, selections, examples, keep_pairs, heed_root):
    files = []
    for path in paths:
        for file in (path, path.parent / "run.json"):
            stamp = file.stat() if file.exists() else None
            files.append([str(file.resolve()), [stamp.st_size, stamp.st_mtime_ns] if stamp else None])
    return {
        "version": ANALYSIS_VERSION,
        "files": files,
        "selections": {cat: list(terms) for cat, terms in selections.items()},
        "examples": examples,
        "keep_pairs": keep_pairs,
        "heed_root": str(heed_root.resolve()),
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
            saved.labels["category"].update(dict(current["labels"]))
            saved.added_labels.update(dict(current.get("added_labels", [])))
            saved.deleted_labels.update(dict(current.get("deleted_labels", [])))
            saved.examples.update(current["examples"])
            groups[source][term] = saved
    extras.load_cache(data.get("extras", {}))
    times.cluster_summary = data.get("patient_clusters", {})
    times.coverage.update({source: Counter(values) for source, values in data["coverage"].items()})
    for source, term, quarter, values in data["times"]:
        times.counts[source, term][datetime.fromisoformat(quarter)].update(values)
    snapshots = [(Path(root), snapshot) for root, snapshot in data["snapshots"]]
    tqdm.write(f"Using analysis cache: {path}")
    return counts, groups, snapshots


def _save_cache(path, key, counts, groups, times, extras, snapshots):
    data = {
        "key": key,
        "counts": {source: {name: list(counter.items()) for name, counter in current.items()}
                   for source, current in counts.items()},
        "groups": {source: {term: {
            "labels": list(current.labels["category"].items()),
            "added_labels": list(current.added_labels.items()),
            "deleted_labels": list(current.deleted_labels.items()),
            "examples": dict(current.examples),
        } for term, current in terms.items()} for source, terms in groups.items()},
        "extras": extras.to_cache(),
        "coverage": dict(times.coverage),
        "patient_clusters": times.cluster_summary,
        "times": [[source, term, quarter.isoformat(), dict(values)]
                  for (source, term), quarters in times.counts.items() for quarter, values in quarters.items()],
        "snapshots": [[str(root), snapshot] for root, snapshot in snapshots],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False))
    temporary.replace(path)


def _time_rates(bins, *, rate_key="rate"):
    rates = pd.Series({
        pd.Timestamp(row["quarter"]): (100.0 * row[rate_key]
                                       if row["used"] and row.get(rate_key) is not None else float("nan"))
        for row in bins
    })
    return rates.reindex(pd.date_range(rates.index.min(), rates.index.max(), freq="QS"))


def plot_time_trends(results, term, output, *, also_pdf=True):
    """Individual overall or statement edit rate with WLS-HAC primary and OLS sensitivity fits."""
    sources = _ordered_sources(results)
    fig, ax = plt.subplots(figsize=(8.4, 5.2), layout="constrained")
    for source in sources:
        series = results[source]
        bins, fit = series["bins"], series["fit"]
        eligible = [row for row in bins if row["used"]]
        if not eligible:
            continue
        color = SOURCE_COLORS[source]
        n = sum(row["n"] for row in eligible)
        wls = fit.get("wls_hac") if fit else None
        primary = f"WLS-HAC {_slope_summary(wls)}" if wls else f"OLS {_slope_summary(fit)}"
        sens_note = f"\nOLS sensitivity: {_slope_summary(fit)}" if wls else ""
        label = f"{SOURCE_NAMES[source]} (n={n:,}; {len(eligible)} qtrs) — {primary}{sens_note}"
        _plot_trend_series(ax, bins, "rate", fit, color=color, label=label)

    title = "Overall edit rate over time" if term is None else f"{format_statement_label(term)} — statement edit rate over time"
    ax.set_title(fill(title, 65), loc="left", fontweight="bold", pad=10)
    ax.set(ylim=(0, 100), ylabel="Edit rate (%)", xlabel="Calendar quarter")
    ax.yaxis.set_major_formatter(PercentFormatter())
    clean_ax(ax)
    if ax.lines:
        locator = AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=False, fontsize=9.5)
    else:
        ax.text(0.5, 0.5, f"No quarters with n ≥ {MIN_N}", transform=ax.transAxes, ha="center", color=MUTED)
        ax.set_xticks([])
    save_figure(fig, output, also_pdf=also_pdf)


def plot_time_category(terms, category, output, *, also_pdf=True):
    """Small-multiples grid by statement to avoid unreadable multi-line spaghetti plots."""
    term_list = list(terms)
    sources = _ordered_sources(next(iter(terms.values())))
    n_terms = len(term_list)
    ncols = min(3, n_terms)
    nrows = math.ceil(n_terms / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.4 * nrows + 1.1),
                             sharey=True, squeeze=False)
    for idx, term in enumerate(term_list):
        ax = axes[idx // ncols, idx % ncols]
        for source in sources:
            series = terms[term][source]
            bins = series["bins"]
            if not any(row["used"] for row in bins):
                continue
            rates = _time_rates(bins)
            ax.plot(rates.index, rates.values, marker="o", markersize=2.5, linewidth=1.4,
                    color=SOURCE_COLORS[source], label=SOURCE_NAMES[source])
        ax.set_title(fill(term, 30), loc="left", fontsize=10.5, fontweight="bold", pad=6)
        ax.set(ylim=(0, 100))
        ax.set_yticks((0, 50, 100))
        ax.yaxis.set_major_formatter(PercentFormatter())
        clean_ax(ax)
        if ax.lines:
            locator = AutoDateLocator(minticks=3, maxticks=5)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        else:
            ax.text(0.5, 0.5, f"No quarters\nwith n ≥ {MIN_N}", transform=ax.transAxes,
                    ha="center", va="center", fontsize=9.5, color=MUTED)
            ax.set_xticks([])
        if idx % ncols == 0:
            ax.set_ylabel("Edit rate (%)")
    for idx in range(n_terms, nrows * ncols):
        axes[idx // ncols, idx % ncols].axis("off")

    title = f"{category or 'Selected statements'} — quarterly statement edit rates"
    fig.suptitle(title, x=0.05, ha="left", fontweight="bold", fontsize=15, y=0.99)
    handles = [Line2D([0], [0], color=SOURCE_COLORS[s], linewidth=2, marker="o",
                      markersize=4, label=SOURCE_NAMES[s]) for s in sources]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.99),
               ncol=len(sources), frameon=False, fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    save_figure(fig, output, also_pdf=also_pdf)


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


def time_plots(counts, sources, selections, output, *, also_pdf=True, tables_only=False):
    trends_payload = quarterly_statistics(counts, sources, selections)
    overall, terms = trends_payload["overall"], trends_payload["terms"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "trends.json").write_text(json.dumps(trends_payload, indent=2, allow_nan=False))
    if tables_only:
        return [], trends_payload
    jobs = [partial(plot_figure_2_temporal, overall, output / "overall.png")]
    for category, statements in selections.items():
        jobs.append(partial(plot_time_category, {term: terms[term] for term in statements}, category,
                            output / category_slug(category) / "combined.png", also_pdf=also_pdf))
        for index, term in enumerate(statements, 1):
            name = re.sub(r"[^a-z0-9]+", "_", term).strip("_")
            jobs.append(partial(plot_time_trends, terms[term], term,
                                output / category_slug(category) / f"{index:02d}_{name}.png",
                                also_pdf=also_pdf))
    return jobs, trends_payload


# ---------------------------------------------------------------------------
# Statistical Summary & CSV Table Exports
# ---------------------------------------------------------------------------


def build_statistics(results, groups, extras, trends_payload, selections):
    """Assemble cohort, edit-type, clinical-category and statement summaries."""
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

    # Between-dataset comparisons (AGH vs. HEEDB).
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

    # Literal edit type x LLM category cross-tabulation.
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

    # 9 clinical categories + Other statements only.
    clinical_categories = {}
    cat_list = [cat for cat in selections if cat] + [OTHER_CATEGORY]
    for source in sources:
        clinical_categories[source] = {}
        total_edited = results[source]["edited_reports"]
        for cat in cat_list:
            b = extras.clinical[source][cat]
            classified = b["classified"]
            entry = {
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
            clinical_categories[source][cat] = entry

    # 69 predefined terms: literal edit rate, FN/FP, PPV (+ sensitivity/specificity/NPV), and LLM split.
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
                llm_c = stmt_counts.labels["category"]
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


def _fmt_ci(ci):
    if not ci or ci.get("rate") is None:
        return "", "", ""
    return f"{100.0 * ci['rate']:.2f}", f"{100.0 * ci['ci_low']:.2f}", f"{100.0 * ci['ci_high']:.2f}"


def export_tables(stats_payload, output):
    """Write flat CSV tables ready for LaTeX table population."""
    tables_dir = output / "tables"
    sources = list(stats_payload["overall"])

    # 1. Overall cohort & classification summary.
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
            rate, lo, hi = _fmt_ci(ci)
            rows.append({
                "dataset": ds, "metric": metric, "k": ci["k"], "n": ci["n"],
                "pct": rate, "ci_low_pct": lo, "ci_high_pct": hi,
                "ehj_pct": format_pct(ci["k"], ci["n"]),
            })
    _write_csv(tables_dir / "table_overall.csv",
               ["dataset", "metric", "k", "n", "pct", "ci_low_pct", "ci_high_pct", "ehj_pct"], rows)

    # 2. Literal edit type x LLM category.
    rows = []
    for source in sources:
        ds = SOURCE_NAMES[source]
        block = stats_payload["edit_type_by_category"][source]
        hom = block["homogeneity_test"]
        for ch in EDIT_CHANGES:
            entry = block["by_change_type"][ch]
            for cat in CATEGORIES:
                ci = entry[cat]
                rate, lo, hi = _fmt_ci(ci)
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

    # 3. 9 clinical categories + Other statements only.
    rows = []
    for source in sources:
        ds = SOURCE_NAMES[source]
        for cat, entry in stats_payload["clinical_categories"][source].items():
            er, er_lo, er_hi = _fmt_ci(entry["edit_rate"])
            sh, sh_lo, sh_hi = _fmt_ci(entry["share_of_all_edits"])
            fa, fa_lo, fa_hi = _fmt_ci(entry["llm_categories"]["factual"])
            pr, pr_lo, pr_hi = _fmt_ci(entry["llm_categories"]["preferential"])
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

    # 4. 69 individual terms.
    rows = []
    for source in sources:
        ds = SOURCE_NAMES[source]
        for term, entry in stats_payload["terms"][source].items():
            er, er_lo, er_hi = _fmt_ci(entry["edit_rate"])
            ppv, ppv_lo, ppv_hi = _fmt_ci(entry["ppv"])
            fa, fa_lo, fa_hi = _fmt_ci(entry["llm_factual_of_decisive"])
            add_fa, _, _ = _fmt_ci(entry["added_factual_of_decisive"])
            del_fa, _, _ = _fmt_ci(entry["deleted_factual_of_decisive"])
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

    # 5. Overall quarterly time-trend summary (OLS + WLS-HAC sensitivity).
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


def dataset_plots(results, selections, times, output, *, also_pdf=True):
    time_jobs, trends_payload = time_plots(times, results, selections, output / "time_trends", also_pdf=also_pdf)
    jobs = (
        main_plots(results, output, also_pdf=also_pdf)
        + term_plots(results, selections, output / "term_metrics", also_pdf=also_pdf)
        + time_jobs
    )
    return jobs, trends_payload


def print_examples(groups):
    for source, statements in groups.items():
        for statement, current in statements.items():
            for category, records in current.examples.items():
                for record in records:
                    print(f"\n{SOURCE_NAMES[source]} | {statement} | {category} | {record['file']} | pair {record['pair_index']}")
                    for name, key in (("Software", "software_report"), ("Physician", "physician_report"),
                                      ("Deleted", "deleted"), ("Added", "added")):
                        print(f"{name}: " + "; ".join(record.get(key) or []))
                    print(f"Explanation: {record.get('explanation') or '(unavailable)'}")


def _write_page(snapshot, page, annotation_script=""):
    template = Path(__file__).with_name("llm_edits.html").read_text()
    payload = json.dumps(snapshot, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page.write_text(template.replace("/* ANNOTATION SCRIPT */", annotation_script)
                    .replace("<!-- SNAPSHOT -->", payload))
    tqdm.write(f"Saved {len(snapshot['pairs']):,} pairs to {page}")
    return page


def _write_run(snapshot, root, output):
    snapshot["figures"] = {
        source: [relpath(path, root) for path in sorted((output / source).rglob("*.png"))]
        for source in snapshot["summary"]
    }
    return _write_page(snapshot, root / "index.html")


def export_run(root):
    """Export the HTML browser and figures from saved pairs."""
    root = Path(root)
    groups = {}
    labels = {"LLM": "category"}
    statements = {statement for terms in TERMS.values() for statement in terms}
    times = TimeCounts(statements)
    extras = ExtraCounts(TERMS)

    def consume(record):
        count_statements(record, groups, labels, statements)
        extras.count(record)
        times.count(record)

    snapshot = _snapshot(root, consume=consume)
    times.finish()
    jobs = []
    for source, metrics in snapshot["summary"].items():
        output = root / "figures" / source
        sub_jobs, _ = dataset_plots({source: metrics}, TERMS, times, output)
        jobs.extend(sub_jobs)
        jobs.extend(statement_plots({source: groups[source]}, labels, TERMS, output / "statements"))
    plot_jobs(jobs)
    return _write_run(snapshot, root, root / "figures")


def classification_path(config):
    cfg = load_config(config)
    if cfg["experiment"] != "llm_edits":
        raise ValueError("These plots require experiment: llm_edits.")
    return Path(cfg["save_path"]) / "llm_edits" / cfg["data_name"] / cfg["plots"]["run_id"] / "pairs.jsonl"


@dataclass
class CohortResults:
    results: dict
    groups: dict
    times: TimeCounts
    extras: ExtraCounts
    snapshots: list
    run_ids: dict
    methods: dict

    def statistics(self, trends, selections):
        stats = build_statistics(self.results, self.groups, self.extras, trends, selections)
        if self.run_ids:
            stats["metadata"].update(run_ids=self.run_ids, methods=self.methods)
            stats["patient_clusters"] = self.times.cluster_summary
        return stats


def collect_results(paths, selections, *, cache, heed_root, workers, agh_patient_field,
                    refresh_cache, tables_only, keep_pairs=False, examples=0):
    """Stream saved classifications and reuse the private counts cache when inputs match."""
    statements = {statement for terms in selections.values() for statement in terms}

    counts, groups, snapshots = {}, {}, []
    labels = {"LLM": "category"}
    times = TimeCounts(statements, heed_root, workers,
                       patient_field=agh_patient_field if tables_only else None)
    extras = ExtraCounts(selections)
    keep_pairs = keep_pairs and not tables_only
    study_runs = {}
    methods = {}
    study_sources = {}
    if tables_only:
        for path in paths:
            run = json.loads((path.parent / "run.json").read_text())
            if not run.get("completed"):
                raise ValueError(f"Run is incomplete: {path.parent}")
            source, = SOURCES[run["data_name"]]
            if source in study_runs:
                raise ValueError(f"More than one run for {source}.")
            study_runs[source] = run["run_id"]
            study_sources[path] = source
            # Retain the actual study settings, excluding paths, endpoints and credentials.
            methods[source] = {key: run[key] for key in (
                "normalization", "llm_input_normalization", "empty_reports",
                "truncate", "remove", "skip", "prompt",
            ) if key in run}
            llm = run.get("llm", {})
            methods[source]["llm"] = {key: llm[key] for key in (
                "backend", "model", "temperature", "max_tokens", "max_attempts",
            ) if key in llm}
    key = _cache_key(paths, selections, examples, keep_pairs, heed_root)
    if tables_only:
        key["agh_patient_field"] = agh_patient_field
    cached = _load_cache(cache, key, times, extras) if not refresh_cache else None

    def consume(record):
        count_statements(record, groups, labels, statements, examples=examples)
        extras.count(record)
        times.count(record)
        if tables_only:
            # Keep only the study vocabulary in the aggregate cache.
            if record["change"] is not None:
                selected = {k: [t for t in record[k] if t in statements] for k in ("added", "deleted", "retained")}
                record = {**record, **selected}
            _count(counts, record)

    if cached is not None:
        counts, groups, snapshots = cached
    else:
        for path in paths:
            if tables_only:
                if read_pairs(path, consume, sources=(study_sources[path],)):
                    raise ValueError(f"Unfinished last record in {path}")
                continue
            snapshot = _snapshot(path.parent, path=path, consume=consume, keep_pairs=keep_pairs, totals=counts)
            if keep_pairs:
                snapshots.append((path.parent, snapshot))
        times.finish()
        _save_cache(cache, key, counts, groups, times, extras, snapshots)

    if not counts:
        raise ValueError("No AGH or HEEDB pairs found.")
    results = summarize(counts, empty_reports="saved pairs", undefined_ratio=None)
    if tables_only:
        for path, source in study_sources.items():
            saved_summary = path.parent / "summary.json"
            if saved_summary.is_file():
                with saved_summary.open() as handle:
                    original = json.load(handle)[source]
                for field in ("input_reports", "included_reports", "edited_reports", "category_counts"):
                    if original[field] != results[source][field]:
                        raise ValueError(f"{source}: {field} differs from {saved_summary}")
                del original
    return CohortResults(results, groups, times, extras, snapshots, study_runs, methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--config", type=Path, nargs="+", help="LLM-edit YAMLs; use each plots.run_id.")
    inputs.add_argument("--runs", type=Path, nargs="+", help="Saved run directories.")
    inputs.add_argument("--pairs", type=Path, nargs="+", help="Saved pairs.jsonl files; read each once.")
    parser.add_argument("--annotations", type=Path, nargs="+", help="Analysis JSONs in annotator order.")
    parser.add_argument("--statements", nargs="+", help="Exact statements, ignoring case; otherwise use terms.py categories.")
    parser.add_argument("--output", type=Path, help="Figure directory; defaults to figures beside the first input; combined plots go in combined/.")
    parser.add_argument("--examples", type=int, default=0, help="Printed examples per statement/category (default: 0).")
    parser.add_argument("--heed-root", type=Path, default=HEED_ROOT,
                        help="Legacy HEEDB metadata root; used when NPY files lack ECGAcquisitionTime.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent HEEDB date reads (default: 8).")
    parser.add_argument("--refresh-cache", action="store_true",
                        help="Rebuild cached analysis, including ECG dates; otherwise reuse unchanged inputs.")
    parser.add_argument("--agh-patient-field", default="PatientID",
                        help="Patient identifier in AGH source metadata for the manuscript sensitivity analysis.")
    parser.add_argument("--tables-only", action="store_true",
                        help="Stream completed runs and save aggregate statistics, tables and quarterly rates.")
    args = parser.parse_args()
    if not (args.config or args.runs or args.pairs or args.annotations):
        parser.error("Provide --config, --runs, --pairs, or --annotations.")
    if args.examples < 0:
        parser.error("--examples must be nonnegative.")
    if args.workers < 1:
        parser.error("--workers must be positive.")

    selections = TERMS
    if args.statements:
        statements = list(dict.fromkeys(statement.lower() for statement in args.statements))
        if any(not statement.strip() for statement in statements):
            parser.error("--statements cannot contain blank statements.")
        selections = {"": statements}
    paths = args.pairs or [root / "pairs.jsonl" for root in args.runs or []]
    paths.extend(classification_path(config) for config in args.config or [])
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("Input paths must be distinct.")

    output = args.output or (paths or args.annotations)[0].parent / "figures"
    if args.tables_only and (not paths or args.annotations):
        parser.error("--tables-only requires saved cohort pairs; analyse reviewers separately.")
    jobs, snapshots, results, groups = [], [], {}, {}
    statements = {statement for terms in selections.values() for statement in terms}
    if paths:
        cohort = collect_results(
            paths, selections, cache=output / ".cache" / "analysis.json", heed_root=args.heed_root,
            workers=args.workers, agh_patient_field=args.agh_patient_field, refresh_cache=args.refresh_cache,
            tables_only=args.tables_only, keep_pairs=bool(args.config or args.runs), examples=args.examples,
        )
        results, groups, times, snapshots = cohort.results, cohort.groups, cohort.times, cohort.snapshots
        labels = {"LLM": "category"}
        if args.tables_only:
            _, combined_trends = time_plots(times, results, selections, output / "time_trends",
                                            tables_only=True)
        else:
            supp_dir = output / "supplementary_figures"
            main_dir = output / "main_figures"

            # Per-dataset browsing figures (PNG only) and combined publication figures (PNG + vector PDF).
            combined_trends = None
            for source, metrics in results.items():
                sub_jobs, sub_trends = dataset_plots(
                    {source: metrics}, selections, times, output / source, also_pdf=(len(results) == 1)
                )
                jobs.extend(sub_jobs)
                if len(results) == 1:
                    combined_trends = sub_trends
            if len(results) > 1:
                comb_jobs, combined_trends = dataset_plots(
                    results, selections, times, output / "combined", also_pdf=True
                )
                jobs.extend(comb_jobs)

            # Supplementary 69-term statement plots and QC summaries.
            jobs.extend(statement_plots(groups, labels, selections, supp_dir / "statements"))
            jobs.extend(qc_plots(results, supp_dir / "qc"))

        # Export full statistics JSON and flat CSV tables.
        stats_payload = cohort.statistics(combined_trends, selections)
        if not args.tables_only:
            jobs.append(partial(plot_figure_1_overall, stats_payload,
                                main_dir / "Figure_1_overall_and_edit_types.png"))
            if any(selections):
                jobs.append(partial(plot_figure_3_categories, stats_payload["clinical_categories"],
                                    main_dir / "Figure_2_clinical_categories.png"))
                jobs.append(partial(plot_figure_statements, stats_payload["terms"],
                                    main_dir / "Figure_3_statement_highlights.png"))
            if combined_trends is not None:
                jobs.append(partial(plot_figure_2_temporal, combined_trends["overall"],
                                    main_dir / "Figure_4_temporal_trends.png"))
        output.mkdir(parents=True, exist_ok=True)
        (output / "statistics.json").write_text(json.dumps(stats_payload, indent=2, allow_nan=False) + "\n")
        export_tables(stats_payload, output)
        if args.tables_only:
            print(f"Saved aggregate results to {output}")
            return

    if args.annotations:
        from ecg_data.analysis.software_v_human.analyze_annotations import (
            analyze_results,
            load_extracted_json,
            plot_figure_4_agreement,
        )

        records, annotation_labels = load_annotations(args.annotations)
        annotation_groups = {}
        for record in tqdm(records, desc="Grouping annotations", unit="pair"):
            count_statements(record, annotation_groups, annotation_labels, statements)
        jobs.extend(statement_plots(annotation_groups, annotation_labels, selections,
                                    output / "supplementary_figures" / "annotations"))

        pop_weights = {
            source: {
                "preferential": int(metrics["category_counts"]["preferential"]),
                "factual": int(metrics["category_counts"]["factual"]),
            }
            for source, metrics in results.items()
        } if results else None
        ann_stats, _, _ = analyze_results(
            load_extracted_json(args.annotations), population_weights=pop_weights
        )
        output.mkdir(parents=True, exist_ok=True)
        (output / "annotation_statistics.json").write_text(
            json.dumps(ann_stats, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        jobs.append(partial(
            plot_figure_4_agreement, ann_stats,
            output / "supplementary_figures" / "Figure_S1_physician_llm_agreement.png",
        ))

    if not jobs:
        parser.error("No AGH or HEEDB pairs found.")
    plot_jobs(jobs)
    for root, snapshot in snapshots:
        _write_run(snapshot, root, output)
    if args.examples:
        print_examples(groups)
    print(f"Saved figures and statistics to {output}")


if __name__ == "__main__":
    main()
