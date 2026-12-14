"""Aggregate and plot top changed statements outside the 69 predefined ECG terms."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ecg_data.analysis.software_v_human.terms import TERMS

PREDEFINED_TERMS = frozenset(term.lower() for terms in TERMS.values() for term in terms)
SOURCE_NAMES = {"agh": "AGH", "heedb_old": "HEEDB"}
EDIT_CHANGES = ("added_only", "deleted_only", "both")
CATEGORIES = ("preferential", "factual", "uncertain")
EXPORT_LIMIT = 50
RANK_COLUMNS = {
    "total": "pairs_changed",
    "preferential": "preferential",
    "factual": "factual",
}


@dataclass
class PhraseCounts:
    """Pair-level counts for one non-predefined changed statement."""

    pairs: int = 0
    added: int = 0
    deleted: int = 0
    sole_pairs: int = 0
    sole_preferential: int = 0
    sole_factual: int = 0
    categories: Counter = field(default_factory=Counter)
    change_types: Counter = field(default_factory=Counter)
    added_categories: Counter = field(default_factory=Counter)
    deleted_categories: Counter = field(default_factory=Counter)

    def to_cache(self):
        return {
            "pairs": self.pairs,
            "added": self.added,
            "deleted": self.deleted,
            "sole_pairs": self.sole_pairs,
            "sole_preferential": self.sole_preferential,
            "sole_factual": self.sole_factual,
            "categories": dict(self.categories),
            "change_types": dict(self.change_types),
            "added_categories": dict(self.added_categories),
            "deleted_categories": dict(self.deleted_categories),
        }

    @classmethod
    def from_cache(cls, data):
        return cls(
            pairs=data["pairs"],
            added=data["added"],
            deleted=data["deleted"],
            sole_pairs=data["sole_pairs"],
            sole_preferential=data["sole_preferential"],
            sole_factual=data["sole_factual"],
            categories=Counter(data.get("categories", {})),
            change_types=Counter(data.get("change_types", {})),
            added_categories=Counter(data.get("added_categories", {})),
            deleted_categories=Counter(data.get("deleted_categories", {})),
        )


class OtherStatementCounts:
    """Stream-aggregate classified edits confined to statements outside the 69 predefined terms."""

    def __init__(self, predefined=PREDEFINED_TERMS):
        self.predefined = frozenset(term.lower() for term in predefined)
        self.totals = defaultdict(Counter)
        self.phrases = defaultdict(lambda: defaultdict(PhraseCounts))

    def count_other_only(self, source, change, category, added, deleted):
        """Record one classified pair already confirmed to exclude predefined terms."""
        if source not in SOURCE_NAMES or change not in EDIT_CHANGES or category not in CATEGORIES:
            return
        changed = added | deleted
        if not changed:
            return

        total = self.totals[source]
        total["classified"] += 1
        total[category] += 1
        total[change] += 1

        sole = len(changed) == 1
        if sole:
            total["sole_pairs"] += 1

        by_phrase = self.phrases[source]
        for phrase in changed:
            entry = by_phrase[phrase]
            entry.pairs += 1
            entry.categories[category] += 1
            entry.change_types[change] += 1
            if phrase in added:
                entry.added += 1
                entry.added_categories[category] += 1
            if phrase in deleted:
                entry.deleted += 1
                entry.deleted_categories[category] += 1
            if sole:
                entry.sole_pairs += 1
                if category == "preferential":
                    entry.sole_preferential += 1
                elif category == "factual":
                    entry.sole_factual += 1

    def count(self, record):
        added = {s.lower() for s in record.get("added") or []}
        deleted = {s.lower() for s in record.get("deleted") or []}
        if not (added | deleted).isdisjoint(self.predefined):
            return
        self.count_other_only(
            record.get("source"),
            record.get("change"),
            record.get("category"),
            added,
            deleted,
        )

    def to_cache(self, *, limit=EXPORT_LIMIT):
        return {
            "totals": {source: dict(cnt) for source, cnt in self.totals.items()},
            "phrases": {
                source: {
                    phrase: by_phrase[phrase].to_cache()
                    for phrase in _selected_phrases(by_phrase, limit)
                }
                for source, by_phrase in self.phrases.items()
            },
        }

    def load_cache(self, payload):
        for source, cnt in payload.get("totals", {}).items():
            self.totals[source].update(cnt)
        for source, items in payload.get("phrases", {}).items():
            for phrase, data in items.items():
                self.phrases[source][phrase] = PhraseCounts.from_cache(data)


def _selected_phrases(by_phrase, limit):
    """Retain the union of top phrases by total, preferential, and factual counts."""
    if limit is None:
        return sorted(by_phrase, key=lambda p: (-by_phrase[p].pairs, p))

    keep = set()
    for key_fn in (
        lambda p: (-by_phrase[p].pairs, p),
        lambda p: (-by_phrase[p].categories["preferential"], -by_phrase[p].pairs, p),
        lambda p: (-by_phrase[p].categories["factual"], -by_phrase[p].pairs, p),
    ):
        keep.update(sorted(by_phrase, key=key_fn)[:limit])
    return sorted(keep, key=lambda p: (-by_phrase[p].pairs, p))


def build_other_statement_rows(aggregator, *, export_limit=EXPORT_LIMIT):
    """Convert aggregated counts into flat CSV/JSON rows with Wilson confidence intervals."""
    from ecg_data.analysis.software_v_human.statistics import wilson_ci

    rows = []
    for source, name in SOURCE_NAMES.items():
        total = aggregator.totals.get(source)
        if not total or not total["classified"]:
            continue

        total_classified = total["classified"]
        total_pref = total["preferential"]
        total_fact = total["factual"]
        by_phrase = aggregator.phrases[source]

        for rank, phrase in enumerate(_selected_phrases(by_phrase, export_limit), 1):
            entry = by_phrase[phrase]
            pref_k = entry.categories["preferential"]
            fact_k = entry.categories["factual"]
            unc_k = entry.categories["uncertain"]
            pref_ci = wilson_ci(pref_k, entry.pairs)
            fact_ci = wilson_ci(fact_k, entry.pairs)

            rows.append({
                "dataset": name,
                "rank_overall": rank,
                "statement": phrase,
                "other_only_total": total_classified,
                "other_only_preferential_total": total_pref,
                "other_only_factual_total": total_fact,
                "pairs_changed": entry.pairs,
                "share_of_other_only_pct": round(100.0 * entry.pairs / total_classified, 4),
                "added": entry.added,
                "deleted": entry.deleted,
                "deleted_share_pct": round(100.0 * entry.deleted / entry.pairs, 2),
                "added_only_pairs": entry.change_types["added_only"],
                "deleted_only_pairs": entry.change_types["deleted_only"],
                "both_pairs": entry.change_types["both"],
                "sole_change_pairs": entry.sole_pairs,
                "sole_change_preferential": entry.sole_preferential,
                "sole_change_factual": entry.sole_factual,
                "preferential": pref_k,
                "factual": fact_k,
                "uncertain": unc_k,
                "preferential_pct": round(100.0 * pref_ci["rate"], 2),
                "preferential_ci_low": round(100.0 * pref_ci["ci_low"], 2),
                "preferential_ci_high": round(100.0 * pref_ci["ci_high"], 2),
                "factual_pct": round(100.0 * fact_ci["rate"], 2),
                "factual_ci_low": round(100.0 * fact_ci["ci_low"], 2),
                "factual_ci_high": round(100.0 * fact_ci["ci_high"], 2),
                "share_of_other_only_pref_pct": round(100.0 * pref_k / total_pref, 4) if total_pref else 0.0,
                "share_of_other_only_fact_pct": round(100.0 * fact_k / total_fact, 4) if total_fact else 0.0,
                "added_preferential": entry.added_categories["preferential"],
                "added_factual": entry.added_categories["factual"],
                "deleted_preferential": entry.deleted_categories["preferential"],
                "deleted_factual": entry.deleted_categories["factual"],
            })
    return rows


def write_other_statements_csv(rows, path):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_other_statements_csv(path):
    int_fields = {
        "rank_overall", "other_only_total", "other_only_preferential_total",
        "other_only_factual_total", "pairs_changed", "added", "deleted",
        "added_only_pairs", "deleted_only_pairs", "both_pairs",
        "sole_change_pairs", "sole_change_preferential", "sole_change_factual",
        "preferential", "factual", "uncertain",
        "added_preferential", "added_factual", "deleted_preferential", "deleted_factual",
    }
    float_fields = {
        "share_of_other_only_pct", "deleted_share_pct",
        "preferential_pct", "preferential_ci_low", "preferential_ci_high",
        "factual_pct", "factual_ci_low", "factual_ci_high",
        "share_of_other_only_pref_pct", "share_of_other_only_fact_pct",
    }
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            parsed = dict(row)
            for key in int_fields:
                if key in parsed and parsed[key] != "":
                    parsed[key] = int(parsed[key])
            for key in float_fields:
                if key in parsed and parsed[key] != "":
                    parsed[key] = float(parsed[key])
            rows.append(parsed)
    return rows


def _truncate_label(text, max_chars=48):
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def _direction_tag(added, deleted):
    total = added + deleted
    if not total:
        return "—"
    del_pct = 100.0 * deleted / total
    if del_pct >= 80.0:
        return f"− ({del_pct:.0f}%)"
    if del_pct <= 20.0:
        return f"+ ({100.0 - del_pct:.0f}%)"
    return f"± ({del_pct:.0f}%−)"


def plot_other_statements(rows, output, *, top_k=20, rank_by="total"):
    """Plot top-K non-predefined changed statements per cohort, split by LLM label."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    from ecg_data.analysis.software_v_human.plot_llm_edits import (
        CATEGORY_COLORS,
        GRID,
        INK,
        MUTED,
        STYLE,
        clean_ax,
        save_figure,
    )

    rank_col = RANK_COLUMNS[rank_by]
    datasets = [name for name in SOURCE_NAMES.values() if any(r["dataset"] == name for r in rows)]
    if not datasets:
        raise ValueError("No AGH or HEEDB rows found in other-statements data.")

    panel_rows = {}
    for name in datasets:
        subset = [r for r in rows if r["dataset"] == name]
        subset.sort(key=lambda r: (-r[rank_col], -r["pairs_changed"], r["statement"]))
        panel_rows[name] = subset[:top_k]

    max_rows = max(len(items) for items in panel_rows.values())
    panel_h = max(2.0, 0.26 * max_rows)
    fig_height = panel_h * len(datasets) + 1.9
    hspace = 0.85 / panel_h

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            len(datasets), 1,
            figsize=(9.6, fig_height),
            gridspec_kw={"hspace": hspace},
        )
        if len(datasets) == 1:
            axes = [axes]

        for idx, (ax, name) in enumerate(zip(axes, datasets)):
            items = panel_rows[name]
            total_other = items[0]["other_only_total"]
            total_pref = items[0]["other_only_preferential_total"]
            total_fact = items[0]["other_only_factual_total"]
            pref_overall_pct = 100.0 * total_pref / total_other if total_other else 0.0
            fact_overall_pct = 100.0 * total_fact / total_other if total_other else 0.0

            y_positions = list(range(len(items)))
            pref_pcts = [100.0 * r["preferential"] / total_other for r in items]
            fact_pcts = [100.0 * r["factual"] / total_other for r in items]
            unc_pcts = [100.0 * r["uncertain"] / total_other for r in items]
            totals_pct = [p + f + u for p, f, u in zip(pref_pcts, fact_pcts, unc_pcts)]

            x_max = max(totals_pct) if totals_pct else 5.0
            axis_max = max(5.0, math.ceil((x_max * 1.05) / 5.0) * 5.0)
            bar_h = 0.68

            ax.barh(y_positions, pref_pcts, height=bar_h, color=CATEGORY_COLORS["preferential"],
                    edgecolor="white", linewidth=0.5, label="Preferential")
            ax.barh(y_positions, fact_pcts, left=pref_pcts, height=bar_h, color=CATEGORY_COLORS["factual"],
                    edgecolor="white", linewidth=0.5, label="Factual")
            if any(unc_pcts):
                left_unc = [p + f for p, f in zip(pref_pcts, fact_pcts)]
                ax.barh(y_positions, unc_pcts, left=left_unc, height=bar_h,
                        color=CATEGORY_COLORS["uncertain"], edgecolor="white", linewidth=0.5,
                        label="Uncertain")

            for y in y_positions:
                if y % 2 == 1:
                    ax.axhspan(y - 0.5, y + 0.5, color="#F9FAFB", zorder=0)

            ax.set_yticks(y_positions)
            ax.set_yticklabels([_truncate_label(r["statement"]) for r in items], fontsize=9.2)
            ax.invert_yaxis()
            ax.set_ylim(len(items) - 0.45, -0.55)
            ax.set_xlim(0, axis_max)
            ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
            clean_ax(ax, axis="x")
            ax.spines["left"].set_color(GRID)

            col_x = (1.21, 1.38, 1.62)
            for x_pos, heading in zip(col_x, ("Pairs", "Pref %", "Direction")):
                ax.annotate(heading, (x_pos, 1.0), xycoords="axes fraction",
                            xytext=(0, 6), textcoords="offset points",
                            ha="right", va="bottom", fontsize=9.2, fontweight="bold", color=INK)

            for y, r in zip(y_positions, items):
                pref_str = f"{r['preferential_pct']:.1f}%"
                dir_str = _direction_tag(r["added"], r["deleted"])
                for x_pos, text, color in (
                    (col_x[0], f"{r['pairs_changed']:,}", INK),
                    (col_x[1], pref_str, CATEGORY_COLORS["preferential"] if r["preferential_pct"] >= 50 else MUTED),
                    (col_x[2], dir_str, MUTED),
                ):
                    ax.text(x_pos, y, text, transform=ax.get_yaxis_transform(),
                            ha="right", va="center", fontsize=8.8, color=color)

            panel_letter = chr(ord("A") + idx)
            ax.set_title(
                f"{panel_letter}   {name} (n = {total_other:,} other-only edits; "
                f"{fact_overall_pct:.1f}% factual, {pref_overall_pct:.1f}% preferential)",
                loc="left", fontsize=11.0, fontweight="bold", pad=22,
            )
            if idx == len(datasets) - 1:
                ax.set_xlabel("Share of other-statements-only edited pairs (%)")

        handles = [
            Patch(facecolor=CATEGORY_COLORS["preferential"], label="Preferential"),
            Patch(facecolor=CATEGORY_COLORS["factual"], label="Factual"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1 - 0.12 / fig_height),
                   ncol=2, frameon=False, fontsize=10.0)
        fig.subplots_adjust(
            left=0.35, right=0.71,
            top=1 - 0.72 / fig_height,
            bottom=0.55 / fig_height,
        )
        save_figure(fig, output, also_pdf=True)


def main():
    import matplotlib

    matplotlib.use("Agg")

    parser = argparse.ArgumentParser(description="Re-plot other_statements.pdf from an exported CSV.")
    parser.add_argument("--from-csv", type=Path, required=True,
                        help="Path to edit_rate_results/tables/table_other_statements.csv.")
    parser.add_argument("--output", type=Path, default=Path("edit_rate_results/generated/other_statements.pdf"),
                        help="Output figure path.")
    parser.add_argument("--top", type=int, default=20, help="Statements per dataset (default: 20).")
    parser.add_argument("--rank-by", choices=tuple(RANK_COLUMNS), default="total",
                        help="Ranking criterion (default: total).")
    args = parser.parse_args()
    rows = read_other_statements_csv(args.from_csv)
    plot_other_statements(rows, args.output, top_k=args.top, rank_by=args.rank_by)
    print(f"Saved figure: {args.output}")


if __name__ == "__main__":
    main()
