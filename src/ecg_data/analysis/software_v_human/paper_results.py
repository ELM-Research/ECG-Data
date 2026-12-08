"""Populate the EHJ-DH manuscript from aggregate results and optional physician reviews."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ecg_data.analysis.software_v_human.analyze_annotations import (
    analyze_results,
    extract,
    load_extracted_json,
    plot_figure_4_agreement,
)
from ecg_data.analysis.software_v_human.plot_llm_edits import (
    CHANGE_NAMES,
    CHANGES,
    INPUT_NAMES,
    OTHER_CATEGORY,
    SOURCE_NAMES,
    STYLE,
    plot_figure_1_overall,
    plot_figure_2_temporal,
    plot_figure_3_categories,
    plot_figure_statements,
    top_edited_terms,
)
from ecg_data.analysis.software_v_human.statistics import (
    CATEGORIES,
    fit_quarterly_trend,
    format_p,
    format_pct,
)
from ecg_data.analysis.software_v_human.terms import TERMS

TREND_SERIES = (
    ("fit", "rate", "n", "Any edit"),
    ("fit_factual_rate", "factual_rate", "outcome_n", "Factual rate"),
    ("fit_preferential_rate", "preferential_rate", "outcome_n", "Preferential rate"),
    ("fit_factual_share", "factual_share", "classified", "Factual share"),
    ("fit_preferential_share", "preferential_share", "classified", "Preferential share"),
)


def _percent_limits(ci, dash="--"):
    digits = 0 if ci["n"] < 200 else 1
    lo, hi = (100 * ci[key] for key in ("ci_low", "ci_high"))
    unit = 10 ** -digits
    zero = f"{0:.{digits}f}"
    hundred = f"{100:.{digits}f}"
    if hi < unit:
        return f"{zero}{dash}<{unit:g}"
    if lo > 100 - unit:
        return f">{100 - unit:g}{dash}{hundred}"
    return f"{lo:.{digits}f}{dash}{hi:.{digits}f}"


def _interval(ci):
    pct = format_pct(ci["k"], ci["n"]).removesuffix("%")
    return rf"{pct}\%, {_percent_limits(ci)}"


def _cell(ci):
    return f"{ci['k']:,} ({_interval(ci)})" if ci["n"] else "0 (undefined)"


def _prose_ci(ci):
    if not ci["n"]:
        return "0/0 (undefined)"
    pct, limits = _interval(ci).split(", ")
    return rf"{ci['k']:,}/{ci['n']:,} ({pct}, 95\% CI {limits}\%)"


def _coeff(item):
    if not item or item.get("estimate") is None:
        return None
    text = f"{item['estimate']:.2f}"
    if item.get("ci_low") is not None and item.get("ci_high") is not None:
        text += rf" (95\% CI {item['ci_low']:.2f} to {item['ci_high']:.2f})"
    return text


def _fmt_count_quantile(value):
    return f"{int(value):,}" if float(value).is_integer() else f"{value:,.1f}"


def _signed(value, digits=2, *, always_sign=False):
    spec = f"+.{digits}f" if always_sign else f".{digits}f"
    text = f"{value:{spec}}"
    return rf"\({text}\)" if text.startswith(("-", "+")) else text


def _fmt_slope_cell(model):
    if not model or model.get("slope_pp_per_year") is None:
        return "---"
    slope = _signed(model["slope_pp_per_year"], 2, always_sign=True)
    if model.get("ci_low") is None:
        return slope
    lo = _signed(model["ci_low"], 2, always_sign=True)
    hi = _signed(model["ci_high"], 2, always_sign=True)
    p = format_p(model["p_value"]).replace("P", r"\mathit{P}")
    return rf"\shortstack{{{slope} ({lo} to {hi}) \\ \({p}\)}}"


def _row(*cells):
    ending = r" \\[4pt]" if any(r"\shortstack" in str(c) for c in cells) else r" \\"
    return " & ".join(map(str, cells)) + ending


def _table(caption, label, headings, rows, note, *, size=r"\small"):
    columns = "l" + "c" * (len(headings) - 1)
    return "\n".join([
        rf"\begin{{table}}[htbp]\centering{size}",
        rf"\caption{{{caption}}}\label{{{label}}}",
        rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}\toprule",
        _row(*headings),
        r"\midrule",
        *rows,
        r"\bottomrule\end{tabular}",
        r"\par\smallskip",
        rf"\begin{{minipage}}{{\linewidth}}\footnotesize {note}\end{{minipage}}",
        r"\end{table}",
    ])


def _figure(name, caption, alt, *, label_prefix="fig:"):
    return "\n".join([
        r"\begin{figure}[htbp]\centering",
        rf"\includegraphics[width=\linewidth]{{generated/{name}.pdf}}",
        rf"\caption{{{caption}}}\label{{{label_prefix}{name}}}",
        rf"\par\smallskip\begin{{minipage}}{{\linewidth}}\small Alt text: {alt}\end{{minipage}}",
        r"\end{figure}",
    ])


def cohort_text(stats, trends, *, has_statements):
    overall = stats["overall"]
    clusters = stats.get("patient_clusters") or {}
    rows = []
    for key, label in (("input_reports", "Pairs assessed"), ("excluded_reports", "Excluded"),
                       ("included_reports", "Retained")):
        rows.append(_row(label, *(f"{overall[s][key]:,}" for s in SOURCE_NAMES)))

    if any((clusters.get(s) or {}).get("edit_rate", {}).get("patients") for s in SOURCE_NAMES):
        patient_cells, iqrs = [], []
        for s in SOURCE_NAMES:
            linked = clusters.get(s) or {}
            n_pat = linked.get("edit_rate", {}).get("patients", 0)
            dist = linked.get("ecgs_per_patient") or {}
            patient_cells.append(f"{n_pat:,}" if n_pat else "---")
            if dist.get("median") is not None:
                iqrs.append(
                    f"{_fmt_count_quantile(dist['median'])} "
                    f"({_fmt_count_quantile(dist['q1'])}--{_fmt_count_quantile(dist['q3'])})"
                )
            else:
                iqrs.append("---")
        rows.append(_row("Linked patients", *patient_cells))
        rows.append(_row("ECGs per patient, median (IQR)", *iqrs))

    for key, label in (("edit_rate", "Edited"), ("skip_rate", "Without a valid label"),
                       ("classification_coverage", "Classified")):
        rows.append(_row(label, *(_cell(overall[s][key]) for s in SOURCE_NAMES)))
    for cat in CATEGORIES:
        rows.append(_row(cat.title(), *(_cell(overall[s]["llm_categories"][cat]) for s in SOURCE_NAMES)))

    text = []
    figures = []
    sources = list(SOURCE_NAMES)
    edit_cis = [overall[s]["edit_rate"] for s in sources]
    opening = (
        rf"After preprocessing, {overall[sources[0]]['included_reports']:,} report pairs remained in "
        rf"{SOURCE_NAMES[sources[0]]} and {overall[sources[1]]['included_reports']:,} in {SOURCE_NAMES[sources[1]]} "
        rf"(Table~\ref{{tab:cohort}}). Physicians modified {_prose_ci(edit_cis[0])} of retained pairs in "
        rf"{SOURCE_NAMES[sources[0]]} and {_prose_ci(edit_cis[1])} in {SOURCE_NAMES[sources[1]]}."
    )
    diff = stats["dataset_comparisons"]["edit_rate"]
    if diff["diff_pp"] is not None:
        opening += (
            f" The unadjusted difference in edit rate (AGH minus HEEDB) was {_signed(diff['diff_pp'], 1)} "
            rf"percentage points (95\% CI {_signed(diff['diff_pp_ci_low'], 1)} to {_signed(diff['diff_pp_ci_high'], 1)})"
        )
        if diff["risk_ratio"] is not None:
            opening += (
                f", corresponding to a rate ratio of {diff['risk_ratio']:.2f} "
                rf"(95\% CI {diff['rr_ci_low']:.2f} to {diff['rr_ci_high']:.2f})"
            )
        opening += "."
    text.append(opening)

    factual = [overall[s]["llm_categories"]["factual"] for s in sources]
    preferential = [overall[s]["llm_categories"]["preferential"] for s in sources]
    if all(ci["n"] for ci in factual):
        text.append(
            rf"Among classified edits, the model labelled {_prose_ci(factual[0])} in {SOURCE_NAMES[sources[0]]} "
            rf"and {_prose_ci(factual[1])} in {SOURCE_NAMES[sources[1]]} as factual, and "
            rf"{_prose_ci(preferential[0])} and {_prose_ci(preferential[1])}, respectively, as preferential "
            r"(Table~\ref{tab:cohort}, Figure~\ref{fig:overall_edits}, Supplementary Table~S2)."
        )
    else:
        text.append(
            r"Table~\ref{tab:cohort}, Figure~\ref{fig:overall_edits}, and Supplementary Table~S2 "
            "summarize edit types and valid model labels."
        )

    has_clusters = any((clusters.get(s) or {}).get("edit_rate", {}).get("n") for s in SOURCE_NAMES)
    if has_clusters:
        parts = []
        for s, name in SOURCE_NAMES.items():
            linked = clusters.get(s) or {}
            er = linked.get("edit_rate") or {}
            if er.get("n"):
                parts.append(
                    f"{er['n']:,}/{overall[s]['included_reports']:,} retained pairs across {er['patients']:,} patients in {name}"
                )
        text.append(
            "Patient-clustered sensitivity analyses linked " + " and ".join(parts)
            + "; point estimates and 95\\% intervals accounting for repeated ECGs within patients were nearly identical "
              "(Supplementary Table~S3)."
        )

    figures.append(_figure(
        "overall_edits",
        "Report edit types and LLM classifications across AGH and HEEDB. A shows literal edit types among all "
        "retained report pairs. B shows LLM edit categories among classified edited pairs. C shows LLM categories "
        "stratified by literal edit type (Supplementary Table~S2).",
        "Three-panel stacked bar chart comparing AGH and HEEDB across literal edit types, overall LLM categories, "
        "and LLM categories within added-only, deleted-only, and combined edits.",
    ))

    table = _table(
        "Report edits and model classifications by dataset.",
        "tab:cohort",
        ["Report pairs", *SOURCE_NAMES.values()],
        rows,
        r"Cells give counts; parentheses give percentages and 95\% Wilson confidence intervals in percent. "
        "Linked patients and ECGs per patient summarize retained pairs linked to a patient identifier in source metadata. "
        "The denominator is all retained pairs for edited, all edited pairs for classification coverage and missing labels, "
        "and all classified pairs for the three model categories.",
    )

    cat_sentence = r"Figure~\ref{fig:clinical_categories} compares literal edit rates and factual shares across the nine clinical categories."
    if has_statements:
        top_terms = top_edited_terms(stats["terms"], sources)
        cat_sentence += (
            r" Figure~\ref{fig:statement_highlights} highlights literal edit rates and automated-report PPV "
            f"for the {len(top_terms)} most frequently edited statements."
        )
        decisive_rates = {
            t: {s: stats["terms"][s][t]["llm_factual_of_decisive"] for s in sources}
            for t in top_terms
        }
        eligible_terms = [
            t for t, by_s in decisive_rates.items()
            if any(ci["rate"] is not None for ci in by_s.values())
        ]
        above_99 = [
            t for t in eligible_terms
            if all(ci["rate"] >= 0.99 for ci in decisive_rates[t].values() if ci["rate"] is not None)
        ]
        lowest_term = min(
            eligible_terms,
            key=lambda t: min(ci["rate"] for ci in decisive_rates[t].values() if ci["rate"] is not None),
            default=None,
        )
        if lowest_term is not None:
            if len(above_99) == len(eligible_terms):
                cat_sentence += (
                    f" Across all {len(eligible_terms)} statements, report-level factual shares among decisive "
                    r"changed pairs exceeded 99\% in both datasets."
                )
            elif above_99:
                low_parts = [
                    rf"{format_pct(ci['k'], ci['n']).removesuffix('%')}\% in {SOURCE_NAMES[s]}"
                    for s, ci in decisive_rates[lowest_term].items()
                    if ci["n"]
                ]
                noun = "statement" if len(above_99) == 1 else "statements"
                cat_sentence += (
                    f" Across these {len(eligible_terms)} statements, report-level factual shares among decisive "
                    rf"changed pairs exceeded 99\% in both datasets for {len(above_99)} {noun} "
                    f"(lowest: {lowest_term}, {' and '.join(low_parts)})."
                )
    cat_sentence += " Supplementary Data~S1 gives metrics for all 69 predefined statements."
    text.append(cat_sentence)

    for source, name in SOURCE_NAMES.items():
        other = stats["clinical_categories"][source][OTHER_CATEGORY]
        share = other["share_of_all_edits"]
        other_fact = other["llm_categories"]["factual"]
        sentence = f"In {name}, {_prose_ci(share)} of edited pairs involved only statements outside the predefined list"
        if other_fact["n"]:
            sentence += f", of which {_prose_ci(other_fact)} of classified pairs were labelled factual"
        text.append(sentence + ".")

    figures.append(_figure(
        "clinical_categories",
        "Clinical categories of report edits, ordered by mean literal edit rate. A shows the percentage of pairs "
        "mentioning a category with a change in that category (N/A* denotes edited pairs outside the 69 predefined "
        "statements, which have no mention denominator). B shows the percentage of classified edits in each category "
        r"labelled factual at the report level. A pair can contribute to several categories. Horizontal bars show 95\% "
        "Wilson intervals; where not visible, intervals fall within the symbol width.",
        "Two-panel dot plot of nine clinical categories plus other statements only. Crimson circles show AGH and "
        "slate squares show HEEDB on a 0 to 100 percent scale.",
    ))

    if has_statements:
        figures.append(_figure(
            "statement_highlights",
            "Top 15 predefined diagnostic statements by combined edited report pairs across AGH and HEEDB, ordered by "
            "mean literal edit rate. A shows the literal edit rate among pairs mentioning each statement. B shows "
            "positive predictive value (PPV) of the automated statement against the physician-reviewed report. "
            r"Horizontal bars show 95\% Wilson intervals; where not visible, intervals fall within the symbol width.",
            "Two-panel dot plot of the 15 most edited ECG statements comparing AGH circles and HEEDB squares on "
            "edit rate and automated PPV from 0 to 100 percent.",
        ))

    trend_sentences = []
    dw_parts = []
    for source, name in SOURCE_NAMES.items():
        series = trends["overall"][source]
        coverage = trends["coverage"][source]
        used = sorted((b for b in series["bins"] if b["used"]), key=lambda b: b["quarter"])
        dated = coverage.get("dated", 0)
        if not used:
            trend_sentences.append(
                f"In {name}, {dated:,}/{overall[source]['included_reports']:,} retained pairs had a usable date, "
                "with 0 eligible quarters."
            )
            continue
        start_yr, end_yr = used[0]["quarter"][:4], used[-1]["quarter"][:4]
        min_rate = min(b["rate"] for b in used)
        max_rate = max(b["rate"] for b in used)
        sentence = (
            f"In {name}, {dated:,}/{overall[source]['included_reports']:,} retained pairs had a usable date "
            f"({sum(b['n'] for b in used):,} pairs across {len(used)} eligible quarters, {start_yr}--{end_yr}); "
            rf"quarterly edit rates ranged from {100 * min_rate:.1f}\% to {100 * max_rate:.1f}\%"
        )
        wls = (series.get("fit") or {}).get("wls_hac")
        if wls and wls.get("ci_low") is not None:
            p = format_p(wls["p_value"]).replace("P", r"\mathit{P}")
            sentence += (
                f" (exploratory WLS-HAC linear slope {_signed(wls['slope_pp_per_year'], 2, always_sign=True)} "
                rf"percentage points per year, 95\% CI {_signed(wls['ci_low'], 2, always_sign=True)} to "
                rf"{_signed(wls['ci_high'], 2, always_sign=True)}, \({p}\))"
            )
            if wls.get("durbin_watson") is not None:
                dw_parts.append(f"{wls['durbin_watson']:.2f} in {name}")
        trend_sentences.append(sentence + ".")
    if any(b["used"] for series in trends["overall"].values() for b in series["bins"]):
        closing = r"Figure~\ref{fig:quarterly_edits} shows the observed quarterly trajectories"
        if dw_parts:
            closing += (
                ", which were non-linear with strong serial autocorrelation "
                f"(Durbin--Watson {' and '.join(dw_parts)})"
            )
        closing += "."
        if any(series["fit"] for series in trends["overall"].values()):
            closing += (
                f" Supplementary Table~S{4 if has_clusters else 3} gives the exploratory WLS-HAC and "
                "equal-weight OLS trend estimates."
            )
        trend_sentences.append(closing)
        figures.append(_figure(
            "quarterly_edits",
            "Quarterly report edit rates by dataset. Any edit includes all retained, dated pairs in eligible quarters "
            r"(\(n \ge 5\)). Factual and preferential rates exclude edited pairs without a valid model response.",
            "Two-panel time-series chart showing AGH edit dates and HEEDB shifted acquisition dates, each plotting "
            "quarterly percentages for any edit, factual edits, and preferential edits.",
        ))
    text.append(" ".join(trend_sentences))
    return "\n\n".join(text), table, figures


def supplement_text(stats, trends, *, has_agreement_fig=False):
    rows = []
    exclusions = []
    for source, name in SOURCE_NAMES.items():
        overall = stats["overall"][source]
        reasons = [
            f"{label if label.startswith('ED') else label[0].lower() + label[1:]} "
            f"({overall['input_status_counts'][key]:,})"
            for key, label in INPUT_NAMES.items()
            if overall["input_status_counts"][key]
        ]
        if reasons:
            exclusions.append(f"In {name}, pairs were excluded for " + ", ".join(reasons) + ".")
        rows.append(rf"\multicolumn{{5}}{{l}}{{\textbf{{{name}}}}} \\")
        for change in CHANGES:
            share = overall["change_types"][change]
            total = f"{share['k']:,} ({format_pct(share['k'], share['n'])})".replace("%", r"\%")
            cells = ["---"] * len(CATEGORIES)
            if change != "unchanged":
                entry = stats["edit_type_by_category"][source]["by_change_type"][change]
                cells = []
                for cat in CATEGORIES:
                    ci = entry[cat]
                    if ci["n"]:
                        pct = format_pct(ci["k"], ci["n"]).replace("%", r"\%")
                        cells.append(rf"\shortstack{{{ci['k']:,} ({pct}) \\ {_percent_limits(ci)}}}")
                    else:
                        cells.append("0 (undefined)")
            rows.append(_row(CHANGE_NAMES[change], total, *cells))

    table = _table(
        "Literal edit types and model classifications.",
        "tab:s-edit-type",
        ["Edit type", "Report pairs", "Preferential", "Factual", "Uncertain"],
        rows,
        "Report-pair percentages use all retained pairs in each dataset. Category percentages use classified edited "
        r"pairs within each edit type. The second line gives the 95\% Wilson interval in percent.",
    )
    if exclusions:
        table += "\n\n" + " ".join(exclusions)

    cluster_rows = []
    for source, name in SOURCE_NAMES.items():
        linked = stats.get("patient_clusters", {}).get(source)
        coverage = linked["edit_rate"]["n"] if linked else 0
        if linked is None:
            table += f"\n\nPatient linkage for {name} was unavailable in the saved summary."
            continue
        table += (
            f"\n\n{name} had patient identifiers for {coverage:,} of "
            f"{stats['overall'][source]['included_reports']:,} retained pairs."
        )
        if not coverage:
            continue
        for label, ci in [("Any edit", linked["edit_rate"]),
                          *((c.title(), linked["llm_categories"][c]) for c in CATEGORIES)]:
            if ci["ci_low"] is not None:
                value = _cell(ci)
            else:
                value = f"{ci['k']:,} ({format_pct(ci['k'], ci['n'])})".replace("%", r"\%")
            cluster_rows.append(_row(name, label, f"{ci['patients']:,}", f"{ci['n']:,}", value))
    if cluster_rows:
        table += r" Supplementary Table~\ref{tab:s-clusters} gives the estimates for linked report pairs."
        table += "\n\n" + _table(
            "Sensitivity analysis allowing for repeated ECGs within patients.",
            "tab:s-clusters",
            ["Dataset", "Outcome", "Patients", "Report pairs", "Events"],
            cluster_rows,
            r"Events are counts with percentages and, where estimable, 95\% patient-clustered intervals. "
            "Any edit uses linked retained pairs. Model categories use linked classified pairs.",
        )

    trend_rows = []
    for source, name in SOURCE_NAMES.items():
        series = trends["overall"][source]
        for fit_key, _, _, label in TREND_SERIES[:4]:
            fit = series.get(fit_key)
            if not fit:
                continue
            wls = fit.get("wls_hac") or {}
            dw = f"{wls['durbin_watson']:.2f}" if wls.get("durbin_watson") is not None else "---"
            trend_rows.append(_row(
                name,
                label,
                f"{fit['bins']:,}",
                f"{fit['total_n']:,}",
                _fmt_slope_cell(wls),
                _fmt_slope_cell(fit),
                dw,
            ))
    if trend_rows:
        table += "\n\n" + _table(
            "Quarterly temporal trend estimates (percentage points per year).",
            "tab:s-trends",
            ["Dataset", "Series", "Quarters", "Pairs", "WLS-HAC (primary)", "OLS (sensitivity)", "DW"],
            trend_rows,
            r"Slopes are exploratory average rates of change in percentage points per year with 95\% confidence intervals "
            r"and two-sided \(P\)-values. WLS weights by the quarterly denominator and uses Newey--West HAC standard errors. "
            "OLS gives each quarter equal weight. DW denotes the Durbin--Watson statistic of WLS residuals; low values "
            "indicate non-linearity and residual serial autocorrelation.",
            size=r"\footnotesize\setlength{\tabcolsep}{4pt}",
        )

    if has_agreement_fig:
        table += "\n\n" + _figure(
            "agreement",
            "Physician--LLM agreement in the blinded 300-pair validation sample. A shows physician consensus label "
            "distributions within each dataset and LLM stratum. B shows inter-physician and LLM--consensus reliability "
            r"coefficients (Fleiss' \(\kappa\), Cohen's \(\kappa\), and Gwet's AC1) with 95\% stratified bootstrap "
            "confidence intervals.",
            "Two-panel figure with stacked bars of physician consensus labels by LLM stratum on the left and a forest "
            "plot of kappa and AC1 reliability estimates with 95 percent intervals on the right.",
            label_prefix="fig:s-",
        )

    versions = stats["metadata"]["software"]
    return (
        table + "\n\n" + r"Supplementary Data S1 (\texttt{statement\_results.csv}) gives counts and "
        r"percentages for all 69 statements. Edit rates use pairs mentioning the statement in either report. "
        "Positive predictive value uses pairs mentioning the statement in the automated report. "
        "Factual shares use changed pairs classified as factual or preferential. Empty cells indicate an "
        r"undefined estimate. CI denotes a 95\% confidence interval. "
        f"Cohort analyses used Python {versions['python']}, NumPy {versions['numpy']}, and SciPy {versions['scipy']}."
    )


def write_statement_data(path, stats):
    def estimate(ci):
        k, n = ci["k"], ci["n"]
        if not n:
            return ""
        return f"{k:,}/{n:,} ({format_pct(k, n)}, {_percent_limits(ci, '–')})"

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Dataset", "Clinical category", "Statement", "Pairs mentioning statement",
            "Added", "Deleted", "Edit rate, n/N (%, 95% CI)", "PPV, n/N (%, 95% CI)",
            "Factual among factual or preferential edits, n/N (%, 95% CI)",
        ])
        for category, terms in TERMS.items():
            for term in terms:
                for source, name in SOURCE_NAMES.items():
                    entry = stats["terms"][source][term]
                    writer.writerow([
                        name, category, term, entry["mentioned"], entry["added"], entry["deleted"],
                        estimate(entry["edit_rate"]), estimate(entry["ppv"]),
                        estimate(entry["llm_factual_of_decisive"]),
                    ])


def validation_text(paths, run_ids):
    if len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("Supply a distinct review from each physician.")
    reviews = []
    for path in paths:
        reviews.extend([extract(path)] if path.suffix.lower() == ".html" else load_extracted_json([path]))
    if len(reviews) != 3:
        raise ValueError("The manuscript consensus requires the three physicians' reviews.")
    sample_ids = {r["metadata"]["sample"]["sample_id"] for r in reviews}
    if len(sample_ids) != 1:
        raise ValueError("The three reviews must come from the same annotation sample.")
    methods = {review["metadata"]["sample"].get("method", "").lower() for review in reviews}
    if len(methods) != 1:
        raise ValueError("Sampling descriptions differ across the reviews.")
    method = methods.pop()
    term_balanced = "round-robin" in method
    if not term_balanced and "random sample without replacement, balanced by dataset" not in method:
        raise ValueError("The saved annotation sampling procedure is unrecognized.")
    for review in reviews:
        meta = review["metadata"]
        reviewer_runs = {r["data_name"]: r["run_id"] for r in meta["run"].get("runs", [meta["run"]])}
        if {"agh": run_ids["agh"], "heedb": run_ids["heedb_old"]} != reviewer_runs:
            raise ValueError("The review sample and cohort analysis use different saved runs.")
        if len(review["records"]) != 300 or meta["sample"]["sample_size"] != 300 or meta["sample"]["requested_size"] != 300:
            raise ValueError("Supply the study's 300-pair sample, including unlabelled rows.")
        if any(r["source"] not in SOURCE_NAMES or r["model_category"] not in CATEGORIES[:2] or
               r["human_category"] not in (*CATEGORIES, None) for r in review["records"]):
            raise ValueError("Unexpected dataset or label in the study reviews.")

    ann_stats, _, rows = analyze_results(reviews)
    if len(rows) != len(reviews[0]["records"]):
        raise ValueError("The reviews contain different report pairs.")
    if set(ann_stats["by_source"]) != set(SOURCE_NAMES):
        raise ValueError("The review sample must include both AGH and HEEDB report pairs.")

    ov = ann_stats["overall"]
    phys = ov["inter_physician"]["three_category"]
    cons = ov["llm_vs_consensus"]
    agree = cons["three_category_agreement"]
    mc = cons["binary_factual_all"]["mcnemar"]

    text = [
        r"\subsection*{Physician agreement}",
        f"Of {ov['n_pairs']} sampled pairs, {ov['n_complete_physicians']} had all three physician ratings. "
        f"Of these, {ov['n_no_consensus']} had three different labels and {ov['n_consensus']} had a majority label.",
    ]
    for label, rate, k_name, k_item, ac1_item in (
        ("All three physicians agreed", phys["unanimous_agreement"], "Fleiss'", phys["fleiss_kappa"], phys["gwet_ac1"]),
        ("The model agreed with the majority", agree["exact_agreement"], "Cohen's", agree["cohen_kappa"], agree["gwet_ac1"]),
    ):
        if rate["n"]:
            sentence = f"{label} in {_prose_ci(rate)} pairs."
            k_str = _coeff(k_item)
            ac1_str = _coeff(ac1_item)
            if k_str:
                sentence += rf" {k_name} \(\kappa\) was {k_str}"
                if ac1_str:
                    sentence += f" and Gwet's AC1 was {ac1_str}"
                sentence += "."
            elif ac1_str:
                sentence += f" Gwet's AC1 was {ac1_str}."
            text.append(sentence)

    if mc["n"]:
        text.append(
            f"In the review sample, discordant factual classifications comprised {mc['fp']} pairs labelled factual "
            f"by the model only and {mc['fn']} pairs labelled factual by the physician majority only."
        )

    table_rows = []
    for source, name in SOURCE_NAMES.items():
        by_stratum = ann_stats["by_source"][source]["llm_vs_consensus"]["by_llm_stratum"]
        for category in CATEGORIES[:2]:
            sampled = sum(1 for r in rows if r["source"] == source and r["model_category"] == category)
            st = by_stratum[category]
            cells = [_cell(st[c]) if st["n"] else "0" for c in CATEGORIES]
            table_rows.append(_row(name, category.title(), sampled, st["n"], *cells))

    text.append(
        r"Table~\ref{tab:reviews} gives physician consensus labels with 95\% Wilson intervals within each dataset "
        r"and model stratum (Supplementary Figure~S1)."
    )
    table = _table(
        "Physician majority labels in the review sample.",
        "tab:reviews",
        ["Dataset", "Model label", "Sampled", "Majority", "Preferential", "Factual", "Uncertain"],
        table_rows,
        r"Cells give counts with row percentages and 95\% Wilson confidence intervals among pairs with a physician "
        "majority label in that stratum. Matching labels indicate exact agreement in this review sample.",
        size=r"\footnotesize\setlength{\tabcolsep}{4pt}",
    )
    return "\n\n".join(text), table, term_balanced, ann_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="The manuscript's generated/ directory.")
    parser.add_argument("--reviewers", type=Path, nargs="+", help="Three matching annotated HTMLs or extracted JSON.")
    args = parser.parse_args()
    stats = json.loads((args.analysis / "statistics.json").read_text())
    trends_path = args.analysis / "time_trends/trends.json"
    if not trends_path.exists():
        trends_path = args.analysis / "combined/time_trends/trends.json"
    trends = json.loads(trends_path.read_text())
    if set(stats["overall"]) != set(SOURCE_NAMES):
        parser.error("The paper requires both AGH and HEEDB acquisition-time software reports.")
    for s in SOURCE_NAMES:
        if set(stats["terms"][s]) != {t for terms in TERMS.values() for t in terms}:
            parser.error("The paper requires all 69 predefined statements.")
        if trends["coverage"][s].get("included", 0) != stats["overall"][s]["included_reports"]:
            parser.error(f"Quarterly and cohort denominators differ for {s}.")
        series = trends["overall"][s]
        required_fields = {key for _, rate, denominator, _ in TREND_SERIES for key in (rate, denominator)}
        if any(not required_fields.issubset(row) for row in series["bins"]):
            parser.error(f"The {s} quarterly export lacks the LLM outcome series. Rebuild the cohort analysis from the saved classifications.")
        for fit_key, rate_key, n_key, _ in TREND_SERIES:
            series[fit_key] = fit_quarterly_trend(series["bins"], rate_key=rate_key, n_key=n_key)

    has_quarters = any(b["used"] for series in trends["overall"].values() for b in series["bins"])
    has_statements = any(
        stats["terms"][s][t]["edited"] > 0 for s in SOURCE_NAMES for t in stats["terms"][s]
    )
    result, cohort_table, figures = cohort_text(stats, trends, has_statements=has_statements)
    tables = [cohort_table]
    term_balanced = True
    ann_stats = None
    if args.reviewers:
        if "run_ids" not in stats["metadata"]:
            parser.error("Rebuild the cohort analysis once to match reviewer files to saved run IDs.")
        review_text, review_table, term_balanced, ann_stats = validation_text(
            args.reviewers, stats["metadata"]["run_ids"]
        )
        result += "\n\n" + review_text
        tables.append(review_table)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        with plt.rc_context(STYLE):
            plot_figure_1_overall(stats, staging / "overall_edits.pdf")
            plot_figure_3_categories(stats["clinical_categories"], staging / "clinical_categories.pdf")
            if has_statements:
                plot_figure_statements(stats["terms"], staging / "statement_highlights.pdf")
            if has_quarters:
                plot_figure_2_temporal(trends["overall"], staging / "quarterly_edits.pdf")
            if ann_stats is not None:
                plot_figure_4_agreement(ann_stats, staging / "agreement.pdf")
        write_statement_data(staging / "statement_results.csv", stats)
        (staging / "supplement.tex").write_text(
            supplement_text(stats, trends, has_agreement_fig=ann_stats is not None) + "\n"
        )
        counts = [
            rf"\renewcommand{{\{name}Retained}}{{{stats['overall'][s]['included_reports']:,}}}"
            for s, name in SOURCE_NAMES.items()
        ]
        if not term_balanced:
            counts.append(r"\renewcommand{\ReviewSelection}{Pairs are drawn at random within each stratum.}")
        (staging / "counts.tex").write_text("\n".join(counts) + "\n")
        displays = [r"\clearpage", *tables, r"\clearpage", r"\section*{Legends}", *figures]
        (staging / "displays.tex").write_text("\n\n".join(displays) + "\n")
        (staging / "results.tex").write_text(result + "\n")
        for file in staging.iterdir():
            file.replace(output / file.name)

    if not has_quarters:
        (output / "quarterly_edits.pdf").unlink(missing_ok=True)
        print("No eligible quarters. Check source metadata access before using the temporal results.")
    if not has_statements:
        (output / "statement_highlights.pdf").unlink(missing_ok=True)
    if ann_stats is None:
        (output / "agreement.pdf").unlink(missing_ok=True)
    print(f"Manuscript results: {output}")


if __name__ == "__main__":
    main()
