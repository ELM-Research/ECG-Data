"""Extract annotated HTML, compute EHJ-DH reliability/bias statistics, and plot Figure 4."""

import argparse
import json
from collections import Counter
from html.parser import HTMLParser
from itertools import combinations
from pathlib import Path

import numpy as np

from ecg_data.analysis.software_v_human.statistics import (
    ALPHA,
    CATEGORIES,
    DEFAULT_BOOTSTRAP,
    DEFAULT_SEED,
    binary_classification_metrics,
    format_p,
    format_pct,
    majority_consensus,
    multi_rater_agreement,
    pairwise_agreement,
    post_stratified_validation,
    software_versions,
    stuart_maxwell_test,
    wilson_ci,
)

SOURCE_LABELS = {"agh": "AGH", "heedb_old": "HEEDB", "heedb_new": "HEEDB (new)"}
LLM_STRATA = ("preferential", "factual")


class Snapshot(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "script" and dict(attrs).get("id") == "data":
            self.active = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.active = False

    def handle_data(self, text):
        if self.active:
            self.parts.append(text)


def extract(path):
    page = Snapshot()
    page.feed(path.read_text(encoding="utf-8"))
    if not page.parts:
        raise ValueError("No embedded JSON found in the HTML.")
    data = json.loads("".join(page.parts))
    pairs = data["pairs"]
    order = data["annotation"].get("display_order", list(range(len(pairs))))
    if sorted(order) != list(range(len(pairs))):
        raise ValueError("Invalid annotation display order.")

    records = []
    for number, index in enumerate(order, 1):
        pair = pairs[index]
        annotation = pair.get("annotation", {})
        records.append({
            "display_number": number,
            "snapshot_index": index,
            "dataset": pair["source"].split("_", 1)[0],
            **{key: pair[key] for key in (
                "source", "file", "pair_index", "status", "input_status", "change",
                "software_report", "physician_report", "added", "deleted", "retained",
            )},
            "model_category": pair["category"],
            "model_explanation": pair["explanation"],
            "human_category": annotation.get("category"),
            "human_explanation": annotation.get("explanation"),
            "human_updated_at": annotation.get("updated_at"),
            "human_annotation_source": "embedded_annotation" if annotation else None,
        })
    return {
        "metadata": {
            "source_html": str(path.resolve()),
            "sample": data["annotation"],
            "run": data["run"],
            "snapshot_exported_at": data["exported_at"],
            "snapshot_annotation_saved_at": data.get("annotation_saved_at"),
            "missing_annotations": "null means unavailable; an empty explanation was saved blank.",
        },
        "records": records,
    }


def load_extracted_json(paths):
    results = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        results.extend(data["annotators"] if "annotators" in data else [data])
    return results


def load_population_weights(paths):
    """Read full-dataset LLM preferential/factual counts from statistics.json or summary.json."""
    weights = {}
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        # statistics.json layout from plot_llm_edits.py
        if "overall" in data and isinstance(data["overall"], dict):
            for source, entry in data["overall"].items():
                cats = entry.get("llm_categories", {})
                if "preferential" in cats and "factual" in cats:
                    weights[source] = {
                        "preferential": int(cats["preferential"]["k"]),
                        "factual": int(cats["factual"]["k"]),
                    }
            continue
        # summary.json layout from llm_edits.py
        for source, entry in data.items():
            if isinstance(entry, dict) and "category_counts" in entry:
                cats = entry["category_counts"]
                weights[source] = {
                    "preferential": int(cats.get("preferential", 0)),
                    "factual": int(cats.get("factual", 0)),
                }
    return weights


def _merge_annotators(results):
    names = [f"Annotator {i}" for i in range(1, len(results) + 1)]
    merged = {}
    indexes = []
    for name, result in zip(names, results):
        index = {}
        for record in result["records"]:
            key = (record["source"], record["file"], record["pair_index"])
            if key in index:
                raise ValueError(f"Duplicate pair in {name}: {key}")
            if key in merged and any(record.get(field) != merged[key].get(field) for field in (
                "model_category", "model_explanation", "software_report", "physician_report",
            )):
                raise ValueError(f"Reports or LLM output differ for {key} in {name}.")
            index[key] = record
            merged.setdefault(key, dict(record))
        indexes.append(index)

    rows = []
    for key, base in merged.items():
        human_labels = [idx.get(key, {}).get("human_category") for idx in indexes]
        human_explanations = [idx.get(key, {}).get("human_explanation") for idx in indexes]
        complete_humans = all(label is not None for label in human_labels)
        consensus = majority_consensus(human_labels) if complete_humans else None
        rows.append({
            **base,
            "human_labels": human_labels,
            "human_explanations": human_explanations,
            "complete_humans": complete_humans,
            "consensus": consensus,
        })
    return names, rows


def _confusion_dict(y_llm, y_human):
    matrix = np.zeros((len(CATEGORIES), len(CATEGORIES)), dtype=int)
    idx = {cat: i for i, cat in enumerate(CATEGORIES)}
    for pred, true in zip(y_llm, y_human):
        if pred in idx and true in idx:
            matrix[idx[pred], idx[true]] += 1
    return {
        "labels": list(CATEGORIES),
        "matrix": matrix.tolist(),
        "counts": {
            f"{pred} -> {true}": int(matrix[i, j])
            for i, pred in enumerate(CATEGORIES)
            for j, true in enumerate(CATEGORIES)
            if matrix[i, j] > 0
        },
    }


def _analyze_subset(rows, names, *, n_boot=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED,
                    population_weights=None):
    n_total = len(rows)
    n_annotators = len(names)
    complete_rows = [r for r in rows if r["complete_humans"]]
    consensus_rows = [r for r in complete_rows if r["consensus"] is not None]
    no_consensus = len(complete_rows) - len(consensus_rows)

    def _strata(items):
        return [(r["source"], r["model_category"]) for r in items]

    # 1. Inter-physician reliability (only when >= 2 physicians).
    inter_physician = None
    if n_annotators >= 2:
        human_matrix = [r["human_labels"] for r in complete_rows]
        binary_matrix = [
            ["factual" if lbl == "factual" else "non_factual" for lbl in row]
            for row in human_matrix
        ]
        pairwise = {}
        row_strata = _strata(rows)
        complete_strata = _strata(complete_rows)
        for i, j in combinations(range(n_annotators), 2):
            pair_name = f"{names[i]} vs {names[j]}"
            pairwise[pair_name] = pairwise_agreement(
                [r["human_labels"][i] for r in rows],
                [r["human_labels"][j] for r in rows],
                labels=CATEGORIES, strata=row_strata, n_boot=n_boot, seed=seed,
            )
        inter_physician = {
            "three_category": multi_rater_agreement(
                human_matrix, labels=CATEGORIES, strata=complete_strata, n_boot=n_boot, seed=seed
            ),
            "binary_factual": multi_rater_agreement(
                binary_matrix, labels=("non_factual", "factual"), strata=complete_strata,
                n_boot=n_boot, seed=seed + 10,
            ),
            "pairwise": pairwise,
        }

    # 2. LLM vs. each individual physician.
    llm_vs_individual = {}
    row_strata = _strata(rows)
    for idx, name in enumerate(names):
        y_human = [r["human_labels"][idx] for r in rows]
        y_llm = [r["model_category"] for r in rows]
        llm_vs_individual[name] = {
            **pairwise_agreement(
                y_human, y_llm, labels=CATEGORIES, strata=row_strata, n_boot=n_boot, seed=seed + 20 + idx
            ),
            "binary_factual": binary_classification_metrics(
                y_human, y_llm, positive="factual", strata=row_strata, n_boot=n_boot, seed=seed + 40 + idx
            ),
        }

    # 3. LLM vs. Physician consensus (or single physician when n_annotators == 1).
    paired = [r for r in consensus_rows if r["model_category"] is not None]
    y_true = [r["consensus"] for r in paired]
    y_pred = [r["model_category"] for r in paired]
    paired_strata = _strata(paired)
    confusion = _confusion_dict(y_pred, y_true)

    decisive = [r for r in paired if r["consensus"] in LLM_STRATA and r["model_category"] in LLM_STRATA]
    y_true_dec = [r["consensus"] for r in decisive]
    y_pred_dec = [r["model_category"] for r in decisive]
    decisive_strata = _strata(decisive)

    # Physician majority labels within each sampled model stratum.
    by_llm_stratum = {}
    for stratum in LLM_STRATA:
        sub = [r["consensus"] for r in paired if r["model_category"] == stratum]
        n_s = len(sub)
        by_llm_stratum[stratum] = {
            "n": n_s,
            **{cat: wilson_ci(sum(v == cat for v in sub), n_s) for cat in CATEGORIES},
        }

    llm_vs_consensus = {
        "n_compared": len(paired),
        "n_decisive": len(decisive),
        "confusion": confusion,
        "by_llm_stratum": by_llm_stratum,
        "three_category_agreement": pairwise_agreement(
            y_true, y_pred, labels=CATEGORIES, strata=paired_strata, n_boot=n_boot, seed=seed + 100
        ),
        "decisive_two_category_agreement": pairwise_agreement(
            y_true_dec, y_pred_dec, labels=LLM_STRATA, strata=decisive_strata, n_boot=n_boot, seed=seed + 110
        ),
        "binary_factual_all": binary_classification_metrics(
            y_true, y_pred, positive="factual", strata=paired_strata, n_boot=n_boot, seed=seed + 120
        ),
        "binary_factual_decisive": binary_classification_metrics(
            y_true_dec, y_pred_dec, positive="factual", strata=decisive_strata, n_boot=n_boot, seed=seed + 130
        ),
        "stuart_maxwell": stuart_maxwell_test(confusion["matrix"]),
    }

    # 4. Post-stratified (population-weighted) validation when full-dataset LLM counts are supplied.
    post_stratified = None
    if population_weights:
        post_stratified = post_stratified_validation(
            paired, population_weights, llm_key="model_category", human_key="consensus",
            strata=LLM_STRATA, labels=CATEGORIES, n_boot=n_boot, seed=seed + 200,
        )

    return {
        "n_pairs": n_total,
        "n_complete_physicians": len(complete_rows),
        "n_consensus": len(consensus_rows),
        "n_no_consensus": no_consensus,
        "no_consensus_rate": wilson_ci(no_consensus, len(complete_rows)),
        "inter_physician": inter_physician,
        "llm_vs_individual": llm_vs_individual,
        "llm_vs_consensus": llm_vs_consensus,
        "post_stratified": post_stratified,
    }


def analyze_results(results, *, n_boot=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED, population_weights=None):
    """Run full EHJ-DH statistical analysis overall and stratified by dataset."""
    names, rows = _merge_annotators(results)
    sources = sorted({r["source"] for r in rows}, key=lambda s: (s not in SOURCE_LABELS, s))

    # Equal allocation by model label cannot undo deliberate sampling by changed term.
    if any("round-robin" in r.get("metadata", {}).get("sample", {}).get("method", "")
           for r in results):
        population_weights = None

    by_source = {}
    for source in sources:
        sub_rows = [r for r in rows if r["source"] == source]
        w = population_weights.get(source) if population_weights else None
        by_source[source] = _analyze_subset(
            sub_rows, names, n_boot=n_boot, seed=seed, population_weights=w
        )

    # Dataset-specific estimates use the sampling strata for that dataset.
    # Pooling only the two LLM labels would discard the dataset sampling weights.
    overall_weights = population_weights.get(sources[0]) if population_weights and len(sources) == 1 else None
    overall = _analyze_subset(
        rows, names, n_boot=n_boot, seed=seed, population_weights=overall_weights
    )
    return {
        "metadata": {
            "n_annotators": len(names),
            "annotators": names,
            "sources": sources,
            "two_sided_alpha": ALPHA,
            "confidence_level": 1.0 - ALPHA,
            "bootstrap_resamples": n_boot,
            "bootstrap_seed": seed,
            "software": software_versions(),
        },
        "overall": overall,
        "by_source": by_source,
    }, names, rows


def _fmt_est(item):
    if not item or item.get("estimate") is None:
        return "N/A"
    est = item["estimate"]
    if item.get("ci_low") is None:
        return f"{est:.2f}"
    return f"{est:.2f} (95% CI {item['ci_low']:.2f}–{item['ci_high']:.2f})"


def _fmt_ci_pct(ci):
    if not ci or ci.get("rate") is None:
        return "N/A"
    n = ci["n"]
    fmt = "{:.0f}" if n < 200 else "{:.1f}"
    lo = fmt.format(100.0 * ci["ci_low"])
    hi = fmt.format(100.0 * ci["ci_high"])
    return f"{ci['k']}/{n} ({format_pct(ci['k'], n)}; 95% CI {lo}–{hi}%)"


def format_report_text(stats_data):
    """Format a concise, EHJ-ready statistical summary."""
    meta = stats_data["metadata"]
    lines = [
        f"Annotators: {meta['n_annotators']} ({', '.join(meta['annotators'])})",
        f"Bootstrap resamples: {meta['bootstrap_resamples']} (seed={meta['bootstrap_seed']}; two-sided alpha={meta['two_sided_alpha']})",
    ]
    sections = [("Overall", stats_data["overall"])] + [
        (SOURCE_LABELS.get(src, src), block) for src, block in stats_data["by_source"].items()
    ]
    for title, block in sections:
        lines.append(f"\n=== {title} (N={block['n_pairs']}, complete={block['n_complete_physicians']}, "
                     f"consensus={block['n_consensus']}, no-consensus={block['n_no_consensus']}) ===")
        if block["inter_physician"] is not None:
            ip = block["inter_physician"]
            t3 = ip["three_category"]
            b2 = ip["binary_factual"]
            lines.append(f"Inter-physician unanimous agreement: {_fmt_ci_pct(t3['unanimous_agreement'])}")
            lines.append(f"Inter-physician Fleiss' kappa (3-cat): {_fmt_est(t3['fleiss_kappa'])} | "
                         f"Gwet's AC1: {_fmt_est(t3['gwet_ac1'])}")
            lines.append(f"Inter-physician Fleiss' kappa (factual vs other): {_fmt_est(b2['fleiss_kappa'])} | "
                         f"Gwet's AC1: {_fmt_est(b2['gwet_ac1'])}")
            for pair_name, pstat in ip["pairwise"].items():
                lines.append(f"  {pair_name}: exact {_fmt_ci_pct(pstat['exact_agreement'])}; "
                             f"Cohen's kappa {_fmt_est(pstat['cohen_kappa'])}; AC1 {_fmt_est(pstat['gwet_ac1'])}")

        cons = block["llm_vs_consensus"]
        a3 = cons["three_category_agreement"]
        a2 = cons["decisive_two_category_agreement"]
        bf = cons["binary_factual_all"]
        mc = bf["mcnemar"]
        sm = cons["stuart_maxwell"]
        lines.append(f"LLM vs physician consensus (n={cons['n_compared']}):")
        lines.append(f"  Exact agreement (unweighted): {_fmt_ci_pct(a3['exact_agreement'])}")
        lines.append(f"  Cohen's kappa (3-cat): {_fmt_est(a3['cohen_kappa'])} | Gwet's AC1: {_fmt_est(a3['gwet_ac1'])}")
        lines.append(f"  Cohen's kappa (decisive 2-cat, n={cons['n_decisive']}): {_fmt_est(a2['cohen_kappa'])} | "
                     f"Gwet's AC1: {_fmt_est(a2['gwet_ac1'])}")
        lines.append(f"  Within-sample factual metrics (stratified sample only) — Sens: {_fmt_ci_pct(bf['sensitivity'])}; "
                     f"Spec: {_fmt_ci_pct(bf['specificity'])}; PPV: {_fmt_ci_pct(bf['ppv'])}; "
                     f"NPV: {_fmt_ci_pct(bf['npv'])}; F1: {_fmt_est(bf['f1'])}")
        if mc["n"]:
            lines.append(f"  McNemar test in reviewed pairs: LLM-only={mc['fp']}, physician-only={mc['fn']}, "
                         f"difference={mc['diff_pp']:+.1f} pp, {format_p(mc['p_value'])}")
        if sm.get("p_value") is not None:
            lines.append(f"  Marginal homogeneity (Stuart-Maxwell, 3-cat): chi2={sm['statistic']:.2f} "
                         f"(df={sm['dof']}), {format_p(sm['p_value'])}")
        lines.append("  Physician labels within each sampled LLM stratum:")
        for stratum in LLM_STRATA:
            st = cons["by_llm_stratum"][stratum]
            parts = [f"{cat}: {_fmt_ci_pct(st[cat])}" for cat in CATEGORIES]
            lines.append(f"    LLM={stratum} (n={st['n']}): " + " | ".join(parts))

        if block["post_stratified"]:
            ps = block["post_stratified"]
            w_str = ", ".join(f"{s}={100 * w:.1f}%" for s, w in ps["stratum_weights"].items())
            lines.append(f"  Post-stratified population-weighted estimates (weights: {w_str}):")
            lines.append(f"    Weighted agreement: {_fmt_est(ps['exact_agreement'])} | "
                         f"Weighted kappa: {_fmt_est(ps['cohen_kappa'])}")
            lines.append(f"    Estimated consensus label proportions — Preferential: {_fmt_est(ps['adjusted_prevalence']['preferential'])}; "
                         f"Factual: {_fmt_est(ps['adjusted_prevalence']['factual'])}; "
                         f"Uncertain: {_fmt_est(ps['adjusted_prevalence']['uncertain'])}")
            lines.append(f"    Weighted factual Sens: {_fmt_est(ps['factual_sensitivity'])}; "
                         f"Spec: {_fmt_est(ps['factual_specificity'])}")
    return "\n".join(lines)


def plot_figure_4_agreement(stats_data, output):
    """Print-scaled agreement figure: physician label by LLM stratum (A) and reliability forest plot (B)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    from ecg_data.analysis.software_v_human.plot_llm_edits import (
        CATEGORY_COLORS,
        INK,
        MUTED,
        SOURCE_COLORS,
        STYLE,
        clean_ax,
        save_figure,
    )

    with plt.rc_context(STYLE):
        sources = [s for s in ("agh", "heedb_old") if s in stats_data["by_source"]]
        if not sources:
            sources = list(stats_data["by_source"])
        n_annotators = stats_data["metadata"]["n_annotators"]
        ref_label = "Physician consensus" if n_annotators > 1 else "Physician"

        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(7.6, 5.2),
            gridspec_kw={"width_ratios": [1.15, 1.45]},
            layout="constrained",
        )

        # Panel A: 100% stacked vertical bars of physician labels within each LLM stratum & dataset.
        bar_labels, bar_positions = [], []
        pos = 0.0
        for s_idx, stratum in enumerate(LLM_STRATA):
            if s_idx > 0:
                pos += 0.60
            group_start = pos
            for src in sources:
                bar_positions.append(pos)
                bar_labels.append(SOURCE_LABELS.get(src, src))
                st = stats_data["by_source"][src]["llm_vs_consensus"]["by_llm_stratum"][stratum]
                total = st["n"]
                bottom = 0.0
                for cat in CATEGORIES:
                    cnt = st[cat]["k"]
                    height = 100.0 * cnt / total if total else 0.0
                    ax_a.bar(pos, height, 0.56, bottom=bottom, color=CATEGORY_COLORS[cat],
                             edgecolor="white", linewidth=0.9)
                    if height >= 10.0:
                        ax_a.text(pos, bottom + height / 2.0, format_pct(cnt, total),
                                  ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
                    bottom += height
                ax_a.text(pos, 102.5, f"n={total}", ha="center", va="bottom", fontsize=8.5, color=MUTED)
                pos += 0.90
            group_center = (group_start + (pos - 0.90)) / 2.0
            ax_a.text(group_center, -0.14, f"LLM: {stratum.title()}",
                      transform=ax_a.get_xaxis_transform(),
                      ha="center", va="top", fontsize=9, fontweight="bold", color=INK)

        ax_a.set(ylim=(0, 114), ylabel=f"{ref_label} label (%)",
                 xticks=bar_positions, xticklabels=bar_labels,
                 xlim=(-0.55, pos - 0.35))
        ax_a.set_yticks(range(0, 101, 20))
        ax_a.yaxis.set_major_formatter(PercentFormatter())
        ax_a.tick_params(axis="x", labelsize=8.5)
        ax_a.tick_params(axis="y", labelsize=10)
        ax_a.set_title(f"A   {ref_label}", loc="left", fontsize=11.5, fontweight="bold", pad=10)
        ax_a.legend(
            handles=[Patch(facecolor=CATEGORY_COLORS[c], label=c.title()) for c in CATEGORIES],
            loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False,
            fontsize=9, columnspacing=0.6, handlelength=0.9, handletextpad=0.3,
        )
        clean_ax(ax_a)

        # Panel B: Reliability forest plot (95% stratified bootstrap CIs).
        forest_rows = []
        dividers = []
        subsets = [("Overall", INK, stats_data["overall"])] + [
            (SOURCE_LABELS.get(s, s), SOURCE_COLORS.get(s, MUTED), stats_data["by_source"][s])
            for s in sources
        ]
        if n_annotators >= 2:
            for name, color, blk in subsets:
                forest_rows.append((rf"Fleiss' $\kappa$ ({name})", color,
                                    blk["inter_physician"]["three_category"]["fleiss_kappa"]))
            dividers.append(len(forest_rows) - 0.5)
            for name, color, blk in subsets:
                forest_rows.append((f"Physician AC1 ({name})", color,
                                    blk["inter_physician"]["three_category"]["gwet_ac1"]))
            dividers.append(len(forest_rows) - 0.5)
        for name, color, blk in subsets:
            forest_rows.append((rf"LLM $\kappa$ ({name})", color,
                                blk["llm_vs_consensus"]["three_category_agreement"]["cohen_kappa"]))
        dividers.append(len(forest_rows) - 0.5)
        for name, color, blk in subsets:
            forest_rows.append((f"LLM AC1 ({name})", color,
                                blk["llm_vs_consensus"]["three_category_agreement"]["gwet_ac1"]))
        if stats_data["overall"].get("post_stratified"):
            dividers.append(len(forest_rows) - 0.5)
            for name, color, blk in subsets:
                if blk.get("post_stratified"):
                    forest_rows.append((rf"Weighted LLM $\kappa$ ({name})", color,
                                        blk["post_stratified"]["cohen_kappa"]))

        y_pos = np.arange(len(forest_rows))
        for div in dividers:
            ax_b.axhline(div, color="#E5E7EB", linestyle="--", linewidth=0.9)
        for y, (_, color, item) in enumerate(forest_rows):
            est = item.get("estimate")
            if est is None:
                continue
            lo, hi = item.get("ci_low"), item.get("ci_high")
            if lo is not None and hi is not None:
                ax_b.errorbar(est, y, xerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
                              fmt="o", color=color, markersize=5.5, linewidth=1.6, capsize=2.8)
                txt = f"{est:.2f} ({lo:.2f}–{hi:.2f})"
            else:
                ax_b.plot(est, y, "o", color=color, markersize=5.5)
                txt = f"{est:.2f}"
            ax_b.text(1.06, y, txt, va="center", ha="left", fontsize=10, color=color)

        low_bounds = [row[2]["ci_low"] for row in forest_rows if row[2].get("ci_low") is not None]
        x_min = min(0.0, min(low_bounds) - 0.05) if low_bounds else 0.0
        ax_b.axvline(0.0, color="#9CA3AF", linestyle=":", linewidth=1.0)
        ax_b.set(xlim=(x_min - 0.04, 1.68), ylim=(len(forest_rows) - 0.4, -0.6),
                 xticks=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                 xlabel="Coefficient (95% CI)")
        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels([row[0] for row in forest_rows], fontsize=10)
        ax_b.tick_params(axis="x", labelsize=10)
        ax_b.set_title("B   Agreement coefficients", loc="left", fontsize=11.5, fontweight="bold", pad=10)
        clean_ax(ax_b, axis="x")
        ax_b.spines["bottom"].set_bounds(x_min, 1.0)

        save_figure(fig, output)


def print_reports(record):
    for label, key in (("Software", "software_report"), ("Physician", "physician_report")):
        items = record[key]
        text = "Report not saved." if items is None else "\n".join(items) or "Empty report."
        print(f"{label} report:\n{text}\n")


def print_explanations(names, rows):
    explained = [
        r for r in rows if any((text or "").strip() for text in r["human_explanations"])
    ]
    print(f"\nPairs with annotator explanations: {len(explained)}")
    for r in explained:
        print(f"\nPair: source={r['source']}, file={r['file']}, pair_index={r['pair_index']}")
        print_reports(r)
        for name, label, explanation in zip(names, r["human_labels"], r["human_explanations"]):
            print(f"{name} [{label or 'missing'}]:\n{explanation or '(no explanation)'}\n")
        print(f"LLM [{r['model_category']}]:\n{r['model_explanation']}")
        print("=" * 50)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--html", type=Path, nargs="+",
                           help="One annotated HTML per annotator, in annotator order.")
    src_group.add_argument("--json", type=Path, nargs="+",
                           help="Previously extracted annotation JSON file(s).")
    parser.add_argument("--output", type=Path,
                        help="Extracted JSON path; defaults to first input with .json or .comparison.json.")
    parser.add_argument("--population-summary", type=Path, nargs="+",
                        help="Optional statistics.json or summary.json file(s) for post-stratified weighting.")
    parser.add_argument("--figures-dir", type=Path,
                        help="Output directory for Figure 4 (defaults to <output_dir>/figures).")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating Figure 4.")
    parser.add_argument("--no-explanations", action="store_true",
                        help="Do not print full per-pair annotator explanations to stdout.")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP,
                        help=f"Bootstrap resamples for 95%% CIs (default: {DEFAULT_BOOTSTRAP}).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Random seed for bootstrap CIs (default: {DEFAULT_SEED}).")
    args = parser.parse_args()

    if args.html:
        results = [extract(path) for path in args.html]
        multiple = len(results) > 1
        extracted = {"annotators": results} if multiple else results[0]
        output = args.output or args.html[0].with_suffix(".comparison.json" if multiple else ".json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(extracted, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                          encoding="utf-8")
        print(f"Saved extracted annotations: {output}")
    else:
        results = load_extracted_json(args.json)
        output = args.output or args.json[0]

    pop_weights = load_population_weights(args.population_summary) if args.population_summary else None
    stats_data, names, rows = analyze_results(
        results, n_boot=args.bootstrap, seed=args.seed, population_weights=pop_weights
    )
    stats_path = output.with_suffix(".stats.json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats_data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                          encoding="utf-8")
    print(f"Saved statistical summary: {stats_path}\n")
    print(format_report_text(stats_data))

    if not args.no_plots:
        fig_dir = args.figures_dir or (output.parent / "figures")
        fig_path = fig_dir / "Figure_4_physician_llm_agreement.png"
        plot_figure_4_agreement(stats_data, fig_path)
        print(f"\nSaved Figure 4: {fig_path} (and .pdf)")

    if not args.no_explanations:
        print_explanations(names, rows)


if __name__ == "__main__":
    main()
