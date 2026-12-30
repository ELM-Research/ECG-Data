"""Unified publication figures for the EHJ-DH ECG edit-rate manuscript and supplement."""

import math
import re
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import offset_copy

from ecg_data.analysis.software_v_human.edits import (
    CHANGE_NAMES,
    EDIT_CHANGES,
    OTHER_CATEGORY,
    SOURCE_NAMES,
)
from ecg_data.analysis.software_v_human.statistics import format_pct

# Colorblind-safe, high-contrast EHJ-DH palette.
CRIMSON = "#B12929"
SLATE = "#4B5563"
INK = "#111827"
MUTED = "#6B7280"
GRID = "#E5E7EB"
BLUE_PREF = "#1F5A8A"
RED_FACT = "#C0392B"
GRAY_UNC = "#616870"

CATEGORY_COLORS = {
    "preferential": BLUE_PREF,
    "factual": RED_FACT,
    "uncertain": GRAY_UNC,
}
SOURCE_COLORS = {"agh": CRIMSON, "heedb_old": SLATE}
SOURCE_MARKERS = {"agh": "o", "heedb_old": "s"}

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

_ACRONYM_PATTERN = re.compile(r"\b(stemi|wpw|qrs|ecg|st|qt|av|mi)\b", re.IGNORECASE)


def format_statement_label(statement):
    """Capitalize clinical acronyms for figure labels without changing exact lookup keys."""
    return _ACRONYM_PATTERN.sub(lambda match: match.group(0).upper(), statement)


def _ordered_sources(mapping):
    return [source for source in SOURCE_NAMES if source in mapping]


def _clean_ax(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9CA3AF")
    ax.grid(axis=axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, color="#9CA3AF", pad=5)


def _save_figure(fig, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor="white", bbox_inches="tight", dpi=300)
    plt.close(fig)


def _format_rate_with_ci(ci):
    if not ci or not ci.get("n"):
        return "–"
    digits = 0 if ci["n"] < 200 else 1
    lo = f"{100.0 * ci['ci_low']:.{digits}f}"
    hi = f"{100.0 * ci['ci_high']:.{digits}f}"
    return f"{format_pct(ci['k'], ci['n'])} ({lo}–{hi})"


def _time_rates(bins, *, rate_key="rate"):
    rates = pd.Series({
        pd.Timestamp(row["quarter"]): (
            100.0 * row[rate_key]
            if row["used"] and row.get(rate_key) is not None else float("nan")
        )
        for row in bins
    })
    return rates.reindex(pd.date_range(rates.index.min(), rates.index.max(), freq="QS"))


def top_edited_terms(terms_stats, sources, *, top_n=15):
    """Return top_n statements by combined edited pairs, ordered by mean edit rate."""
    all_terms = list(terms_stats[sources[0]])
    ranked = sorted(
        (t for t in all_terms if sum(terms_stats[s][t]["edited"] for s in sources) > 0),
        key=lambda t: (-sum(terms_stats[s][t]["edited"] for s in sources), t),
    )[:top_n]

    def _mean_edit_rate(term):
        rates = [
            terms_stats[s][term]["edit_rate"]["rate"]
            for s in sources
            if terms_stats[s][term]["edit_rate"]["rate"] is not None
        ]
        return sum(rates) / len(rates) if rates else -1.0

    return sorted(ranked, key=lambda t: (-_mean_edit_rate(t), t))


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
        _clean_ax(ax, axis="x")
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
                    ax.plot(100.0 * ci["rate"], y, SOURCE_MARKERS.get(source, "o"),
                            color=color, ms=6.5, clip_on=False)
                count_str = count_format.format(**ci) if (ci and ci.get("n")) else "–"
                rate_str = _format_rate_with_ci(ci) if show_ci_text else (
                    format_pct(ci["k"], ci["n"]) if (ci and ci.get("n")) else "–"
                )
                ax.text(x_count, y, count_str, color=INK, **right_text)
                ax.text(x_rate, y, rate_str, weight="bold", color=INK, **right_text)
                y += 1
        ax.set_ylim(y - 0.5, -0.5)
    _save_figure(fig, output)


def plot_quarterly_edits(overall_trends, output):
    """Main Figure 1: quarterly observed edit rates by dataset."""
    sources = _ordered_sources(overall_trends)
    fig, axes = plt.subplots(
        len(sources), 1,
        figsize=(7.4, 2.55 * len(sources) + 0.65),
        sharex=False, sharey=True, squeeze=False, layout="constrained",
    )
    specs = (
        ("rate", INK, "All edits", "o"),
        ("factual_rate", RED_FACT, "Factual edits", "s"),
        ("preferential_rate", BLUE_PREF, "Preferential edits", "^"),
    )
    for idx, (ax, source) in enumerate(zip(axes[:, 0], sources)):
        bins = overall_trends[source]["bins"]
        for key, color, label, marker in specs:
            if any(row["used"] and row.get(key) is not None for row in bins):
                rates = _time_rates(bins, rate_key=key)
                ax.plot(rates.index, rates.values, marker=marker, markersize=2.0,
                        linewidth=1.3, color=color, alpha=0.90, label=label)
        timestamp = "report edit date" if source == "agh" else "privacy-shifted acquisition date"
        ax.set_title(f"{chr(65 + idx)}   {SOURCE_NAMES[source]} ({timestamp})",
                     loc="left", fontsize=11.5, fontweight="bold", pad=8)
        ax.set(ylim=(0, 100), yticks=(0, 25, 50, 75, 100), ylabel="Edited (% of retained pairs)")
        ax.yaxis.set_major_formatter(PercentFormatter())
        _clean_ax(ax)
        if any(row["used"] for row in bins):
            locator = AutoDateLocator(minticks=5, maxticks=9)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        else:
            ax.text(0.5, 0.5, "No eligible quarters", transform=ax.transAxes, ha="center", color=MUTED)
    axes[-1, 0].set_xlabel("Calendar year")
    handles = [
        Line2D([], [], color=c, marker=m, markersize=5, linewidth=1.6, label=label)
        for _, c, label, m in specs
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False,
               fontsize=10, columnspacing=1.4)
    _save_figure(fig, output)


def plot_statement_highlights(terms_stats, output, *, top_n=15):
    """Main Figure 2: top edited predefined statements (edit rate and retention rate)."""
    sources = _ordered_sources(terms_stats)
    ranked = top_edited_terms(terms_stats, sources, top_n=top_n)
    if not ranked:
        return False

    fig, axes = plt.subplots(
        1, 2, figsize=(7.8, max(4.6, 0.36 * len(ranked) + 1.1)),
        sharey=True, layout="constrained",
    )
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
                ax.plot(100 * ci["rate"], y, SOURCE_MARKERS[source], ms=5.8,
                        color=SOURCE_COLORS[source], zorder=4)
        ax.set(xlim=(-3, 103), xticks=(0, 25, 50, 75, 100))
        ax.set_xlabel(xlabel, fontsize=9.8)
        ax.xaxis.set_major_formatter(PercentFormatter())
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=8)
        _clean_ax(ax, axis="x")

    axes[0].set(yticks=range(len(ranked)), ylim=(len(ranked) - 0.5, -0.5))
    axes[0].set_yticklabels([fill(format_statement_label(t), 28) for t in ranked], fontsize=9.8)
    handles = [
        Line2D([], [], color=SOURCE_COLORS[s], marker=SOURCE_MARKERS[s], markersize=6.5,
               linestyle="none", label=SOURCE_NAMES[s])
        for s in sources
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(sources),
               frameon=False, fontsize=10.5, handletextpad=0.35, columnspacing=1.5)
    _save_figure(fig, output)
    return True


def plot_factual_edits(stats, output):
    """Main Figure 3: percentage of edited pairs classified as factual by edit type and statement group."""
    edit_type_groups = [
        (CHANGE_NAMES[change], {
            s: stats["edit_type_by_category"][s]["by_change_type"][change]["factual"]
            for s in SOURCE_NAMES
        })
        for change in EDIT_CHANGES
    ]
    statement_groups = [
        (label, {
            s: stats["statement_coverage"][s][group]["llm_categories"]["factual"]
            for s in SOURCE_NAMES
        })
        for group, label in (
            ("predefined", "Predefined\nstatement edited"),
            ("other_only", "Other statements\nonly"),
        )
    ]
    sections = [
        ("A   By edit type", "Edit type", edit_type_groups),
        ("B   By statement group", "Statement group", statement_groups),
    ]
    plot_grouped_proportions(
        sections, output,
        outcome="Classified as factual",
        counts="Edited pairs",
        count_format="{n:,}",
        rate_heading="Factual (%)",
        show_ci_text=False,
    )


def plot_physician_agreement(reviews, output):
    """Main Figure 4: exact matches with physician majority by model label and preferential edit type."""
    overall_groups = [
        (label.title(), {
            source: block["llm_vs_consensus"]["by_llm_stratum"][label][label]
            for source, block in reviews["by_source"].items()
        })
        for label in ("factual", "preferential")
    ]
    sections = [("A   Model agreement with physician majority", "Model label", overall_groups)]

    has_edit_types = all(
        "by_llm_stratum_and_edit_type" in block["llm_vs_consensus"]
        for block in reviews["by_source"].values()
    )
    if has_edit_types:
        pref_edit_groups = [
            (label, {
                source: block["llm_vs_consensus"]["by_llm_stratum_and_edit_type"]["preferential"][edit_key]["preferential"]
                for source, block in reviews["by_source"].items()
            })
            for edit_key, label in (
                ("both", "Added and deleted"),
                ("one_sided", "Added only or\ndeleted only"),
            )
        ]
        sections.append((
            "B   Preferential model labels by edit type (exploratory)",
            "Edit type",
            pref_edit_groups,
        ))

    plot_grouped_proportions(
        sections, output,
        outcome="Exact agreement",
        counts="Matches",
        count_format="{k}/{n}",
        rate_heading="% (95% CI)",
        show_ci_text=True,
    )


def plot_clinical_categories(clinical, output):
    """Supplementary Figure S1: clinical-category edit rates and factual percentages."""
    sources = _ordered_sources(clinical)
    named = [c for c in clinical[sources[0]] if c != OTHER_CATEGORY]

    def _mean_edit_rate(cat):
        rates = [
            clinical[s][cat]["edit_rate"]["rate"]
            for s in sources
            if clinical[s][cat]["edit_rate"] and clinical[s][cat]["edit_rate"]["rate"] is not None
        ]
        return sum(rates) / len(rates) if rates else -1.0

    named.sort(key=lambda c: (-_mean_edit_rate(c), c))
    has_other = any(OTHER_CATEGORY in clinical[s] and clinical[s][OTHER_CATEGORY]["classified"] for s in sources)
    categories = named + ([OTHER_CATEGORY] if has_other else [])

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 5.4), sharey=True, layout="constrained")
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
                ax.plot(100 * ci["rate"], y, SOURCE_MARKERS[source], ms=6.2,
                        color=SOURCE_COLORS[source], zorder=4)
        ax.set(xlim=(-3, 103), xticks=(0, 25, 50, 75, 100))
        ax.set_xlabel(xlabel, fontsize=9.8)
        ax.xaxis.set_major_formatter(PercentFormatter())
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=8)
        _clean_ax(ax, axis="x")

    axes[0].set(yticks=range(len(categories)), ylim=(len(categories) - 0.5, -0.5))
    axes[0].set_yticklabels([fill(c, 26) for c in categories], fontsize=10)
    handles = [
        Line2D([], [], color=SOURCE_COLORS[s], marker=SOURCE_MARKERS[s], markersize=6.5,
               linestyle="none", label=SOURCE_NAMES[s])
        for s in sources
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(sources),
               frameon=False, fontsize=10.5, handletextpad=0.35, columnspacing=1.5)
    _save_figure(fig, output)


def _truncate_label(text, max_chars=48):
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def plot_other_statements(rows, output, *, top_k=20):
    """Supplementary Figure S2: top edited statements outside the 69 predefined terms."""
    datasets = [name for name in SOURCE_NAMES.values() if any(r["dataset"] == name for r in rows)]
    if not datasets:
        return False

    panel_rows = {}
    for name in datasets:
        subset = [r for r in rows if r["dataset"] == name]
        subset.sort(key=lambda r: (-r["pairs_changed"], r["statement"]))
        panel_rows[name] = subset[:top_k]

    max_rows = max(len(items) for items in panel_rows.values())
    panel_h = max(2.2, 0.27 * max_rows)
    top_pad = 1.25
    mid_gap = 1.05
    bottom_pad = 0.65
    fig_height = top_pad + panel_h * len(datasets) + mid_gap * (len(datasets) - 1) + bottom_pad
    hspace = mid_gap / panel_h

    fig, axes = plt.subplots(
        len(datasets), 1,
        figsize=(9.2, fig_height),
        gridspec_kw={"hspace": hspace},
    )
    if len(datasets) == 1:
        axes = [axes]

    for idx, (ax, name) in enumerate(zip(axes, datasets)):
        items = panel_rows[name]
        total_other = items[0]["other_only_total"]
        total_pref = items[0]["other_only_preferential_total"]
        total_fact = items[0]["other_only_factual_total"]
        fact_overall = format_pct(total_fact, total_other)
        pref_overall = format_pct(total_pref, total_other)

        y_positions = list(range(len(items)))
        fact_pcts = [100.0 * r["factual"] / total_other for r in items]
        pref_pcts = [100.0 * r["preferential"] / total_other for r in items]
        unc_pcts = [100.0 * r["uncertain"] / total_other for r in items]
        totals_pct = [f + p + u for f, p, u in zip(fact_pcts, pref_pcts, unc_pcts)]

        x_max = max(totals_pct) if totals_pct else 5.0
        axis_max = max(5.0, math.ceil((x_max * 1.05) / 5.0) * 5.0)
        bar_h = 0.68

        ax.barh(y_positions, fact_pcts, height=bar_h, color=CATEGORY_COLORS["factual"],
                edgecolor="white", linewidth=0.5)
        ax.barh(y_positions, pref_pcts, left=fact_pcts, height=bar_h,
                color=CATEGORY_COLORS["preferential"], edgecolor="white", linewidth=0.5)
        if any(unc_pcts):
            left_unc = [f + p for f, p in zip(fact_pcts, pref_pcts)]
            ax.barh(y_positions, unc_pcts, left=left_unc, height=bar_h,
                    color=CATEGORY_COLORS["uncertain"], edgecolor="white", linewidth=0.5)

        for y in y_positions:
            if y % 2 == 1:
                ax.axhspan(y - 0.5, y + 0.5, color="#F9FAFB", zorder=0)

        ax.set_yticks(y_positions)
        ax.set_yticklabels([_truncate_label(r["statement"]) for r in items], fontsize=9.2)
        ax.invert_yaxis()
        ax.set_ylim(len(items) - 0.45, -0.55)
        ax.set_xlim(0, axis_max)
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
        _clean_ax(ax, axis="x")
        ax.spines["left"].set_color(GRID)

        col_x = (1.30, 1.62)
        for x_pos, heading in zip(col_x, ("Edited pairs", "Factual (%)")):
            ax.annotate(heading, (x_pos, 1.0), xycoords="axes fraction",
                        xytext=(0, 6), textcoords="offset points",
                        ha="right", va="bottom", fontsize=9.5, fontweight="bold", color=INK)

        for y, r in zip(y_positions, items):
            fact_str = format_pct(r["factual"], r["pairs_changed"])
            ax.text(col_x[0], y, f"{r['pairs_changed']:,}", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=9.0, color=INK)
            ax.text(col_x[1], y, fact_str, transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=9.0, fontweight="bold", color=INK)

        panel_letter = chr(ord("A") + idx)
        ax.set_title(
            f"{panel_letter}   {name} (n = {total_other:,}; "
            f"{fact_overall} factual, {pref_overall} preferential)",
            loc="left", fontsize=11.0, fontweight="bold", pad=24,
        )
        if idx == len(datasets) - 1:
            ax.set_xlabel("Edited (% of other-statement-only pairs)")

    handles = [
        Patch(facecolor=CATEGORY_COLORS["factual"], label="Factual"),
        Patch(facecolor=CATEGORY_COLORS["preferential"], label="Preferential"),
    ]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.55, 1 - 0.18 / fig_height),
               ncol=2, frameon=False, fontsize=10.0)
    fig.subplots_adjust(
        left=0.38, right=0.72,
        top=1 - top_pad / fig_height,
        bottom=bottom_pad / fig_height,
    )
    _save_figure(fig, output)
    return True


def _quarter_span(first_q, last_q):
    if not first_q or not last_q:
        return ""
    y1, y2 = first_q[:4], last_q[:4]
    return y1 if y1 == y2 else f"{y1}–{y2}"


def plot_agh_software_and_overreaders(agh_metadata, output, *, min_version_n=1000, min_physician_n=100):
    """Supplementary figure: AGH edit rates by software version and physician-level variation."""
    if not agh_metadata:
        return False

    sw = (agh_metadata.get("software_versions") or {}).get("versions") or []
    ov = agh_metadata.get("overreaders") or {}
    physicians = ov.get("physicians") or []
    if not sw and not physicians:
        return False

    versions = [v for v in sw if v["n"] >= min_version_n]
    if not versions:
        versions = list(sw)
    if len(versions) > 15:
        versions = sorted(versions, key=lambda v: (-v["n"], v["version"]))[:15]
        versions.sort(key=lambda v: (v["first_quarter"] or "9999", -v["n"], v["version"]))

    phys_key = f"min_{min_physician_n}"
    phys_block = (ov.get("by_min_volume") or {}).get(phys_key) or (ov.get("by_min_volume") or {}).get("min_1")
    active_min_n = phys_block["min_ecgs"] if phys_block else 1
    eligible_phys = [p for p in physicians if p["retained"] >= active_min_n]

    has_sw = bool(versions)
    has_ov = bool(eligible_phys and phys_block)
    if not (has_sw or has_ov):
        return False

    panels = int(has_sw) + int(has_ov)
    h_sw = max(2.6, 0.42 * len(versions) + 1.0) if has_sw else 0.0
    h_ov = 2.9 if has_ov else 0.0
    heights = [h for h in (h_sw, h_ov) if h > 0]
    fig, axes = plt.subplots(
        panels, 1,
        figsize=(8.2, sum(heights) + 0.5),
        gridspec_kw={"height_ratios": heights} if panels > 1 else None,
        squeeze=False,
        layout="constrained",
    )
    ax_iter = iter(axes[:, 0])
    panel_idx = 0

    if has_sw:
        ax = next(ax_iter)
        specs = (
            ("edit_rate", INK, "All edits", "o", -0.18),
            ("factual_rate_of_retained", RED_FACT, "Factual edits", "s", 0.0),
            ("preferential_rate_of_retained", BLUE_PREF, "Preferential edits", "^", 0.18),
        )
        for row in range(len(versions)):
            if row % 2 == 1:
                ax.axhspan(row - 0.5, row + 0.5, color="#F9FAFB", zorder=0)
        for key, color, label, marker, dy in specs:
            for row, item in enumerate(versions):
                ci = item[key]
                if not ci or ci["rate"] is None:
                    continue
                y = row + dy
                ax.hlines(y, 100 * ci["ci_low"], 100 * ci["ci_high"], color=color, linewidth=1.6, zorder=3)
                ax.plot(100 * ci["rate"], y, marker, ms=5.5, color=color, zorder=4)
        labels = []
        for item in versions:
            span = _quarter_span(item["first_quarter"], item["last_quarter"])
            meta = f"{span}, n={item['n']:,}" if span else f"n={item['n']:,}"
            labels.append(f"{item['version']}\n({meta})")
        ax.set(xlim=(-2, 102), xticks=(0, 25, 50, 75, 100),
               yticks=range(len(versions)), ylim=(len(versions) - 0.5, -0.5))
        ax.set_yticklabels(labels, fontsize=9.0)
        ax.xaxis.set_major_formatter(PercentFormatter())
        ax.set_xlabel("Edited (% of retained AGH pairs)")
        ax.set_title(
            f"{chr(65 + panel_idx)}   AGH edit rates by analysis software version",
            loc="left", fontsize=11.2, fontweight="bold", pad=24,
        )
        _clean_ax(ax, axis="x")
        handles = [
            Line2D([], [], color=c, marker=m, markersize=5.5, linestyle="none", label=lbl)
            for _, c, lbl, m, _ in specs
        ]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01),
                  ncol=3, frameon=False, fontsize=9.2, columnspacing=1.2, handletextpad=0.3)
        panel_idx += 1

    if has_ov:
        ax = next(ax_iter)
        metric_specs = [
            ("edit_rate", "any_edit", "All edits\n(% of ECGs)", INK),
            ("factual_rate", "factual_of_retained", "Factual edits\n(% of ECGs)", RED_FACT),
            ("preferential_rate", "preferential_of_retained", "Preferential edits\n(% of ECGs)", BLUE_PREF),
            ("preferential_share", "preferential_of_edited", "Preferential share\n(% of edits)", SLATE),
        ]
        distributions = []
        y_labels = []
        colors = []
        annotations = []
        icc_map = phys_block.get("icc") or {}
        for m_key, icc_key, label, color in metric_specs:
            if m_key == "preferential_share":
                vals = [
                    100.0 * p[m_key]["rate"]
                    for p in eligible_phys
                    if p["classified"] >= active_min_n and p[m_key]["rate"] is not None
                ]
            else:
                vals = [
                    100.0 * p[m_key]["rate"]
                    for p in eligible_phys
                    if p[m_key]["rate"] is not None
                ]
            if not vals:
                continue
            distributions.append(vals)
            y_labels.append(label)
            colors.append(color)
            s_key = "preferential_share_of_edited" if m_key == "preferential_share" else m_key
            dist_sum = phys_block.get(s_key)
            icc_val = icc_map.get(icc_key)
            med_txt = (
                f"{dist_sum['median']:.1f}% ({dist_sum['q1']:.1f}–{dist_sum['q3']:.1f}%)"
                if dist_sum else ""
            )
            icc_txt = f"ICC {icc_val:.2f}" if icc_val is not None else ""
            annotations.append(f"{med_txt}  |  {icc_txt}" if med_txt and icc_txt else med_txt or icc_txt)

        y_pos = list(range(len(distributions)))
        for row in y_pos:
            if row % 2 == 1:
                ax.axhspan(row - 0.5, row + 0.5, color="#F9FAFB", zorder=0)
        bp = ax.boxplot(
            distributions, positions=y_pos, vert=False, widths=0.45,
            patch_artist=True, showfliers=False,
            medianprops={"color": "white", "linewidth": 2.0},
            whiskerprops={"color": MUTED, "linewidth": 1.2},
            capprops={"color": MUTED, "linewidth": 1.2},
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_edgecolor(color)
            patch.set_alpha(0.75)

        rng_offsets = [((i % 7) - 3) * 0.04 for i in range(len(eligible_phys))]
        for row, (vals, color) in enumerate(zip(distributions, colors)):
            ys = [row + rng_offsets[i % len(rng_offsets)] for i in range(len(vals))]
            ax.scatter(vals, ys, s=12, color=color, alpha=0.35, edgecolors="none", zorder=3)
            if annotations[row]:
                ax.text(103.5, row, annotations[row], va="center", ha="left",
                        fontsize=8.8, color=INK, clip_on=False)

        ax.set(xlim=(-2, 102), xticks=(0, 25, 50, 75, 100),
               yticks=y_pos, ylim=(len(y_pos) - 0.5, -0.5))
        ax.set_yticklabels(y_labels, fontsize=9.5)
        ax.xaxis.set_major_formatter(PercentFormatter())
        ax.set_xlabel("Per-physician rate (%)")
        ax.set_title(
            f"{chr(65 + panel_idx)}   Variation across AGH overreading physicians "
            f"(n = {len(eligible_phys):,} with ≥{active_min_n:,} ECGs)",
            loc="left", fontsize=11.2, fontweight="bold", pad=20,
        )
        ax.annotate(
            "Median (IQR)  |  ICC", (1.015, 1.0), xycoords="axes fraction",
            xytext=(0, 4), textcoords="offset points",
            va="bottom", ha="left", fontsize=8.8, fontweight="bold", color=SLATE,
        )
        _clean_ax(ax, axis="x")

    _save_figure(fig, output)
    return True


def generate_paper_figures(output, stats, trends, reviews):
    """Render all main and supplementary figures directly into output."""
    output = Path(output)
    with plt.rc_context(STYLE):
        plot_factual_edits(stats, output / "overall_edits.pdf")
        plot_clinical_categories(stats["clinical_categories"], output / "clinical_categories.pdf")
        plot_statement_highlights(stats["terms"], output / "statement_highlights.pdf")
        if stats.get("other_statements"):
            plot_other_statements(stats["other_statements"], output / "other_statements.pdf", top_k=20)
        if stats.get("agh_metadata"):
            plot_agh_software_and_overreaders(
                stats["agh_metadata"], output / "software_and_overreaders.pdf",
            )
        if any(b["used"] for series in trends["overall"].values() for b in series["bins"]):
            plot_quarterly_edits(trends["overall"], output / "quarterly_edits.pdf")
        if reviews and reviews["overall"]["n_consensus"]:
            plot_physician_agreement(reviews, output / "physician_agreement_by_edit.pdf")
