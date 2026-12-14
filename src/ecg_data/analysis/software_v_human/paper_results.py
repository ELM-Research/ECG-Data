"""Build a portable ECG edit-rate analysis from saved classifications or aggregates."""

import argparse
import csv
import json
import os
from collections import Counter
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
from ecg_data.analysis.software_v_human.other_statements import (
    plot_other_statements,
    write_other_statements_csv,
)
from ecg_data.analysis.software_v_human.plot_llm_edits import (
    CHANGE_NAMES,
    CHANGES,
    EDIT_CHANGES,
    HEED_ROOT,
    INPUT_NAMES,
    OTHER_CATEGORY,
    SOURCE_NAMES,
    STYLE,
    classification_path,
    collect_results,
    export_tables,
    plot_figure_2_temporal,
    plot_figure_3_categories,
    plot_figure_statements,
    plot_proportions,
    quarterly_statistics,
    top_edited_terms,
)
from ecg_data.analysis.software_v_human.statistics import (
    CATEGORIES,
    compare_distributions,
    fit_quarterly_trend,
    format_p,
    format_pct,
    wilson_ci,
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


def _count_pct(k, n):
    pct = format_pct(k, n).replace("%", r"\%")
    return f"{k:,}/{n:,} ({pct})"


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


def statement_coverage(stats):
    """Partition edits once per report pair, even if multiple categories changed."""
    def group(n, total, labels):
        classified = sum(labels.values())
        return {
            "share_of_edits": wilson_ci(n, total),
            "classification_coverage": wilson_ci(classified, n),
            "llm_categories": {label: wilson_ci(k, classified) for label, k in labels.items()},
        }

    coverage = {}
    for source, overall in stats["overall"].items():
        other = stats["clinical_categories"][source][OTHER_CATEGORY]
        edited = overall["edit_rate"]["k"]
        labels = {label: overall["llm_categories"][label]["k"] for label in CATEGORIES}
        outside = {label: other["llm_categories"][label]["k"] for label in CATEGORIES}
        listed = {label: labels[label] - outside[label] for label in CATEGORIES}
        if (sum(labels.values()) != overall["classification_coverage"]["k"]
                or sum(labels.values()) + overall["skip_rate"]["k"] != edited
                or sum(outside.values()) != other["classified"]
                or other["classified"] + other["skipped"] != other["edited"]):
            raise ValueError(f"{source}: edited, classified and skipped counts do not reconcile.")
        coverage[source] = {
            "predefined": group(edited - other["edited"], edited, listed),
            "other_only": group(other["edited"], edited, outside),
        }
    return coverage


def plot_factual_edits(stats, output):
    groups = []
    for change in EDIT_CHANGES:
        groups.append((CHANGE_NAMES[change], {
            s: stats["edit_type_by_category"][s]["by_change_type"][change]["factual"]
            for s in SOURCE_NAMES
        }))
    for group, label in (("predefined", "Predefined\nstatement changed"),
                         ("other_only", "Other statements\nonly")):
        groups.append((label, {
            s: stats["statement_coverage"][s][group]["llm_categories"]["factual"]
            for s in SOURCE_NAMES
        }))
    plot_proportions(groups, output, heading="Edit type", outcome="Labelled factual (95% CI)",
                     counts="Classified", count_format="{n:,}")


def cohort_text(stats):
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

    table = _table(
        "Report edits and model classifications by dataset.",
        "tab:cohort",
        ["Report pairs", *SOURCE_NAMES.values()],
        rows,
        r"Percentages include 95\% Wilson confidence intervals. The denominator is all retained pairs for "
        "edits, all edits for classification coverage and missing labels, and all classified edits for "
        "the three model labels. Patient counts and the median and interquartile range (IQR) of ECGs per "
        "patient include only retained pairs with a patient identifier.",
    )
    edit, factual, outside = [], [], []
    for source, name in SOURCE_NAMES.items():
        item = overall[source]
        edit.append(f"{_prose_ci(item['edit_rate'])} in {name}")
        factual.append(f"{_prose_ci(item['llm_categories']['factual'])} in {name}")
        share = stats["statement_coverage"][source]["other_only"]["share_of_edits"]
        outside.append(f"{_count_pct(share['k'], share['n'])} in {name}")

    text = [
        "Physicians edited " + " and ".join(edit) + r" (Table~\ref{tab:cohort}).",
        "Among classified edits, the model labelled " + " and ".join(factual) + " as factual.",
        "Changes involved only statements outside the predefined list in " + " and ".join(outside)
        + r". Figure~\ref{fig:overall_edits} shows how often the model assigned a factual label by edit type "
        "and by whether a predefined statement changed.",
    ]
    diff = stats["dataset_comparisons"]["edit_rate"]
    if diff["diff_pp"] is not None:
        text[0] += (
            f" The unadjusted difference (AGH minus HEEDB) was {_signed(diff['diff_pp'], 1)} "
            rf"percentage points (95\% CI {_signed(diff['diff_pp_ci_low'], 1)} to {_signed(diff['diff_pp_ci_high'], 1)})."
        )
        if diff["risk_ratio"] is not None:
            text[0] += (
                f" The rate ratio was {diff['risk_ratio']:.3f} "
                rf"(95\% CI {diff['rr_ci_low']:.3f} to {diff['rr_ci_high']:.3f})."
            )

    figures = [_figure(
        "overall_edits",
        "Proportion of classified edits labelled factual by the model. The first three groups describe "
        "literal changes. The last two groups divide the same pairs by whether any of the 69 predefined "
        r"statements changed. Horizontal lines show 95\% Wilson confidence intervals (CI). Narrow intervals "
        "may fall within the markers.",
        "Circles show AGH and squares show HEEDB. Each row gives the number of classified edits and the "
        "percentage labelled factual for that group.",
    )]
    return "\n\n".join(text), table, figures


def supplementary_figures(stats, trends):
    references = [r"clinical category (Figure~\ref{fig:s-clinical_categories})"]
    figures = [_figure(
        "clinical_categories",
        "Changes by clinical category. A shows the percentage of pairs mentioning a category with a change "
        "in that category. Other statements have no predefined mention denominator (N/A*). B shows the "
        "percentage of classified edits in each category labelled factual at the report level. A pair may "
        r"contribute to several categories. Horizontal lines show 95\% Wilson intervals.",
        "Circles show AGH and squares show HEEDB for nine categories and changes confined to other statements.",
        label_prefix="fig:s-",
    )]
    top_terms = top_edited_terms(stats["terms"], list(SOURCE_NAMES))
    if top_terms:
        references.append(r"statement (Figure~\ref{fig:s-statement_highlights})")
        figures.append(_figure(
            "statement_highlights",
            f"The {len(top_terms)} most frequently edited predefined statements across both datasets. "
            "A shows the edit rate among pairs mentioning the statement. B shows positive predictive value "
            "(PPV) among automated reports mentioning the statement, using the reviewed report as reference. "
            r"Horizontal lines show 95\% Wilson intervals.",
            "Circles show AGH and squares show HEEDB. Statements are ordered by mean edit rate.",
            label_prefix="fig:s-",
        ))
    if stats.get("other_statements"):
        references.append(r"non-predefined statement (Figure~\ref{fig:s-other_statements})")
        figures.append(_figure(
            "other_statements",
            "The 20 most frequently changed statements among edits confined to statements outside the "
            "69 predefined terms. Bars show the percentage of other-statements-only edited pairs "
            "changing each statement, split by model label (preferential or factual). A pair may "
            "change more than one statement. Direction gives the dominant change type "
            r"(\(-\) deleted, \(+\) added, \(\pm\) mixed) with the percentage deleted.",
            "Two stacked bar panels show AGH (A) and HEEDB (B) with pair counts, preferential "
            "percentages and edit directions.",
            label_prefix="fig:s-",
        ))
    if any(b["used"] for series in trends["overall"].values() for b in series["bins"]):
        references.append(r"calendar quarter (Figure~\ref{fig:s-quarterly_edits})")
        figures.append(_figure(
            "quarterly_edits",
            r"Quarterly edit rates among retained pairs with a usable date (at least five per quarter). "
            "Factual and preferential rates exclude edits without a valid model label.",
            "Lines show any edit, factual edits and preferential edits by edit date in AGH and shifted "
            "acquisition date in HEEDB.",
            label_prefix="fig:s-",
        ))
    if len(references) > 1:
        references[-2:] = [" and ".join(references[-2:])]
    summary = "We report edits by " + ", ".join(references) + "."
    return "\n\n".join([summary, *figures])


def supplement_text(stats, trends, reviews):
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
                _signed(fit["slope_pp_per_year"], always_sign=True),
                dw,
            ))
    if trend_rows:
        table += "\n\n" + _table(
            "Quarterly temporal trend estimates (percentage points per year).",
            "tab:s-trends",
            ["Dataset", "Series", "Quarters", "Pairs", "WLS-HAC (primary)", "OLS (sensitivity)", "DW"],
            trend_rows,
            r"Slopes give the average change in percentage points per year. WLS weights by quarterly denominator. "
            r"Its 95\% confidence intervals and two-sided \(P\)-values use Newey--West HAC standard errors. "
            "The OLS slope gives each quarter equal weight. DW is the Durbin--Watson statistic of WLS residuals. "
            "Values near zero indicate positive serial autocorrelation.",
            size=r"\footnotesize\setlength{\tabcolsep}{4pt}",
        )

    if reviews:
        table += "\n\n" + review_tables(reviews)

    table += "\n\n" + supplementary_figures(stats, trends)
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


def review_statistics(paths, run_ids):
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
    saved_ratings = set()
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

        # A later export of the same HTML retains the original per-pair save times.
        ratings = {
            (r["source"], r["file"], r["pair_index"], r["human_updated_at"])
            for r in review["records"] if r.get("human_updated_at") and r["human_category"]
        }
        if saved_ratings.intersection(ratings):
            raise ValueError("Two reviews share saved ratings. Check for copies of one physician's review.")
        saved_ratings.update(ratings)

    ann_stats, _, rows = analyze_results(reviews)
    if len(rows) != len(reviews[0]["records"]):
        raise ValueError("The reviews contain different report pairs.")
    if set(ann_stats["by_source"]) != set(SOURCE_NAMES):
        raise ValueError("The review sample must include both AGH and HEEDB report pairs.")

    sample = reviews[0]["metadata"]["sample"]
    ann_stats["metadata"].update(
        run_ids=run_ids, term_balanced=term_balanced,
        sample={k: sample[k] for k in ("sample_id", "method", "seed", "eligible_pairs", "sample_size") if k in sample},
    )
    terms = {term for group in TERMS.values() for term in group}
    # Keep joint votes for reanalysis without retaining report text or individual pair IDs.
    patterns = Counter()
    for row in rows:
        listed = not terms.isdisjoint((*row["added"], *row["deleted"]))
        patterns[row["source"], row["model_category"], listed, tuple(row["human_labels"])] += 1
    ann_stats["vote_patterns"] = [
        dict(source=source, model_category=label, predefined_changed=listed, ratings=votes, count=count)
        for (source, label, listed, votes), count in patterns.items()
    ]
    for source, block in ann_stats["by_source"].items():
        for label, entry in block["llm_vs_consensus"]["by_llm_stratum"].items():
            entry["predefined_changed"] = sum(
                count for (s, model, listed, _), count in patterns.items()
                if s == source and model == label and listed
            )
    return ann_stats


def review_rows(reviews):
    for source, name in SOURCE_NAMES.items():
        by_label = reviews["by_source"][source]["llm_vs_consensus"]["by_llm_stratum"]
        for label in ("factual", "preferential"):
            yield name, label, by_label[label]


def review_text(reviews):
    overall = reviews["overall"]
    complete = overall["n_complete_physicians"]
    missing = overall["n_pairs"] - complete
    listed = sum(entry["predefined_changed"] for _, _, entry in review_rows(reviews))
    unanimous = overall["inter_physician"]["three_category"]["unanimous_agreement"]
    agreement = overall["llm_vs_consensus"]["three_category_agreement"]["exact_agreement"]
    n = overall["n_pairs"]
    sample = f"All {n} sampled pairs" if listed == n else f"{listed} of {n} sampled pairs"
    text = [f"{sample} included a change to a predefined statement."]
    if missing:
        text.append(f"At least one physician rating was missing for {missing} of {n} pairs.")
    if complete:
        text.append(f"The three physicians agreed on {_prose_ci(unanimous)} fully rated pairs.")
        split = overall["n_no_consensus"]
        if split:
            text.append(f"Each physician chose a different label for {split} of {complete} pairs.")
    if agreement["n"]:
        text.append(rf"The model matched the physician majority for {_prose_ci(agreement)} pairs "
                    r"(Figure~\ref{fig:agreement}).")
    return " ".join(text)


def review_tables(reviews):
    rows = []
    for name, label, entry in review_rows(reviews):
        rows.append(_row(name, label.title(), entry["sampled"], entry["incomplete"],
                         entry["no_majority"], *(entry[c]["k"] for c in ("factual", "preferential", "uncertain"))))
    flow = _table(
        "Physician ratings by dataset and model label.",
        "tab:s-reviews",
        ["Dataset", "Model label", "Sampled", "Incomplete", "Split", "Factual", "Preferential", "Uncertain"],
        rows,
        "Incomplete pairs lack at least one rating. Split pairs received three different labels. "
        "The last three columns count pairs with a physician majority for each label.",
        size=r"\footnotesize\setlength{\tabcolsep}{4pt}",
    )
    rows = []
    groups = [(SOURCE_NAMES[s], block) for s, block in reviews["by_source"].items()]
    for name, block in [("Overall", reviews["overall"]), *groups]:
        physicians = block["inter_physician"]["three_category"]
        model = block["llm_vs_consensus"]["three_category_agreement"]
        for label, entry, kappa in (("Physicians", physicians, "fleiss_kappa"),
                                    ("Model vs majority", model, "cohen_kappa")):
            rows.append(_row(name, label, entry["n"], _coeff(entry[kappa]) or "---", _coeff(entry["gwet_ac1"]) or "---"))
    coefficients = _table(
        "Agreement in the review sample.",
        "tab:s-agreement",
        ["Dataset", "Comparison", "Pairs", r"\(\kappa\)", "Gwet's AC1"],
        rows,
        r"Fleiss' \(\kappa\) uses all fully rated pairs. Cohen's \(\kappa\) compares the model with the "
        r"physician majority when one exists. Intervals are 95\% bootstrap intervals stratified by dataset and "
        "model label.",
        size=r"\footnotesize\setlength{\tabcolsep}{4pt}",
    )
    discordant = reviews["overall"]["llm_vs_consensus"]["binary_factual_all"]["mcnemar"]
    if discordant["n"]:
        flow += (f"\n\nOnly the model labelled the edit factual in {discordant['fp']} pairs. "
                 f"Only the physician majority did so in {discordant['fn']} pairs.")
    return flow + "\n\n" + coefficients


def write_coverage_data(path, stats):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "statements_changed", "edited", "all_edits", "classified", *CATEGORIES,
                         "factual_share", "ci_low", "ci_high"])
        for source, groups in stats["statement_coverage"].items():
            for group, entry in groups.items():
                share = entry["share_of_edits"]
                labels = entry["llm_categories"]
                factual = labels["factual"]
                writer.writerow([SOURCE_NAMES[source], group, share["k"], share["n"], factual["n"],
                                 *(labels[c]["k"] for c in CATEGORIES), factual["rate"],
                                 factual["ci_low"], factual["ci_high"]])


def write_review_data(path, reviews):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "model_label", "sampled", "predefined_changed", "incomplete",
                         "no_majority", "majority_n", *CATEGORIES, "matches", "agreement", "ci_low", "ci_high"])
        for name, label, entry in review_rows(reviews):
            match = entry[label]
            writer.writerow([name, label, entry["sampled"], entry["predefined_changed"], entry["incomplete"],
                             entry["no_majority"], entry["n"], *(entry[c]["k"] for c in CATEGORIES),
                             match["k"], match["rate"], match["ci_low"], match["ci_high"]])


def cohort_statistics(refresh_cache):
    module = Path(__file__).resolve().parent
    configs = ("llm_edits_sglang.yaml", "llm_edits_sglang2.yaml")
    paths = [classification_path(module.parent / "config" / name) for name in configs]
    cache = module / "results/llm_edits/paper_analysis/.cache/analysis.json"
    cohort = collect_results(
        paths, TERMS, cache=cache, tables_only=True, refresh_cache=refresh_cache,
        heed_root=Path(os.environ.get("HEED_ROOT", HEED_ROOT)),
        agh_patient_field=os.environ.get("AGH_PATIENT_FIELD", "PatientID"), workers=8,
    )
    trends = quarterly_statistics(cohort.times, cohort.results, TERMS)
    return cohort.statistics(trends, TERMS), trends


def load_cohort(analysis):
    stats = json.loads((analysis / "statistics.json").read_text())
    trends_path = analysis / "time_trends/trends.json"
    if not trends_path.exists():
        trends_path = analysis / "combined/time_trends/trends.json"
    trends = json.loads(trends_path.read_text())
    if set(stats["overall"]) != set(SOURCE_NAMES):
        raise ValueError("The paper requires both AGH and HEEDB acquisition-time software reports.")
    for source in SOURCE_NAMES:
        if set(stats["terms"][source]) != {t for terms in TERMS.values() for t in terms}:
            raise ValueError("The paper requires all 69 predefined statements.")
        coverage = trends["coverage"][source]
        overall = stats["overall"][source]
        series = trends["overall"][source]
        bins = series["bins"]
        fields = {key for _, rate, denominator, _ in TREND_SERIES for key in (rate, denominator)}
        if any(not fields.issubset(row) for row in bins):
            raise ValueError(f"{source} lacks the quarterly model outcomes. Rebuild from saved classifications.")
        if (coverage.get("included", 0) != overall["included_reports"]
                or sum(row["n"] for row in bins) != coverage.get("dated", 0)):
            raise ValueError(f"Quarterly and cohort denominators differ for {source}.")
        for fit_key, rate_key, n_key, _ in TREND_SERIES:
            series[fit_key] = fit_quarterly_trend(bins, rate_key=rate_key, n_key=n_key)
        stats.setdefault("time_trends_summary", {})[source] = {key: series[key] for key, *_ in TREND_SERIES}

        # Recheck sparse category counts in exports made before the expected-count check.
        by_type = stats["edit_type_by_category"][source]
        by_type["homogeneity_test"] = compare_distributions([
            [entry[label]["k"] for label in CATEGORIES] for entry in by_type["by_change_type"].values()
        ])
    stats["dataset_comparisons"]["llm_categories_homogeneity"] = compare_distributions([
        [entry["llm_categories"][label]["k"] for label in CATEGORIES] for entry in stats["overall"].values()
    ])
    return stats, trends


def load_reviews(paths, analysis, stats):
    run_ids = stats["metadata"].get("run_ids")
    if paths:
        if not run_ids:
            raise ValueError("Rebuild from saved classifications to match the reviews to their run IDs.")
        reviews = review_statistics(paths, run_ids)
    elif analysis and (analysis / "annotation_statistics.json").is_file():
        reviews = json.loads((analysis / "annotation_statistics.json").read_text())
        if not run_ids or reviews["metadata"].get("run_ids") != run_ids:
            raise ValueError("Cannot match saved reviews to cohort runs. Supply the three reviews with --reviewers.")
    else:
        return None

    eligible = sum(item["llm_categories"][label]["k"]
                   for item in stats["overall"].values() for label in CATEGORIES[:2])
    if reviews["metadata"]["sample"].get("eligible_pairs", eligible) != eligible:
        raise ValueError("The number of eligible edits in the review sample differs from the cohort.")
    return reviews


def write_displays(output, stats, trends, reviews):
    output.mkdir()
    result, cohort_table, figures = cohort_text(stats)
    counts = [
        rf"\renewcommand{{\{name}Retained}}{{{stats['overall'][s]['included_reports']:,}}}"
        for s, name in SOURCE_NAMES.items()
    ]
    with plt.rc_context(STYLE):
        plot_factual_edits(stats, output / "overall_edits.pdf")
        plot_figure_3_categories(stats["clinical_categories"], output / "clinical_categories.pdf")
        plot_figure_statements(stats["terms"], output / "statement_highlights.pdf")
        if stats.get("other_statements"):
            plot_other_statements(stats["other_statements"], output / "other_statements.pdf", top_k=20)
        if any(b["used"] for series in trends["overall"].values() for b in series["bins"]):
            plot_figure_2_temporal(trends["overall"], output / "quarterly_edits.pdf")
        if reviews:
            result += "\n\n" + review_text(reviews)
            if not reviews["metadata"]["term_balanced"]:
                counts.append(r"\renewcommand{\ReviewSelection}{Pairs are drawn at random within each stratum.}")
            if reviews["overall"]["n_consensus"]:
                plot_figure_4_agreement(reviews, output / "agreement.pdf")
                figures.append(_figure(
                    "agreement",
                    "Agreement between the model and the physician majority in the review sample. "
                    "Matches count identical labels among fully rated pairs with a majority. "
                    r"Horizontal lines show 95\% Wilson confidence intervals.",
                    "Circles show AGH and squares show HEEDB. Rows compare exact agreement for edits "
                    "the model labelled factual or preferential.",
                ))
    write_statement_data(output / "statement_results.csv", stats)
    (output / "supplement.tex").write_text(supplement_text(stats, trends, reviews) + "\n")
    (output / "counts.tex").write_text("\n".join(counts) + "\n")
    displays = [r"\clearpage", cohort_table, r"\clearpage", r"\section*{Legends}", *figures]
    (output / "displays.tex").write_text("\n\n".join(displays) + "\n")
    (output / "results.tex").write_text(result + "\n")


def write_bundle(output, stats, trends, reviews):
    """Stage the complete export before replacing any previous results."""
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        (staging / "statistics.json").write_text(json.dumps(stats, allow_nan=False, indent=2) + "\n")
        (staging / "time_trends").mkdir()
        (staging / "time_trends/trends.json").write_text(json.dumps(trends, allow_nan=False) + "\n")
        export_tables(stats, staging)
        write_coverage_data(staging / "tables/table_statement_coverage.csv", stats)
        if stats.get("other_statements"):
            write_other_statements_csv(stats["other_statements"], staging / "tables/table_other_statements.csv")
        if reviews:
            (staging / "annotation_statistics.json").write_text(json.dumps(reviews, allow_nan=False, indent=2) + "\n")
            write_review_data(staging / "tables/table_reviews.csv", reviews)
        write_displays(staging / "generated", stats, trends, reviews)

        optional = ("generated/statement_highlights.pdf", "generated/other_statements.pdf",
                    "generated/quarterly_edits.pdf", "generated/agreement.pdf",
                    "annotation_statistics.json", "tables/table_reviews.csv",
                    "tables/table_other_statements.csv")
        for name in optional:
            if not (staging / name).exists():
                (output / name).unlink(missing_ok=True)
        for path in staging.rglob("*"):
            if path.is_file():
                target = output / path.relative_to(staging)
                target.parent.mkdir(exist_ok=True)
                path.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--from-analysis", "--analysis", dest="analysis", type=Path,
                        help="Rebuild from an aggregate results directory, without raw data.")
    inputs.add_argument("--refresh-cache", action="store_true", help="Reread classifications and source metadata.")
    parser.add_argument("--output", type=Path, default=Path("edit_rate_results"), help="Portable results directory.")
    parser.add_argument("--reviewers", type=Path, nargs="+", help="Three matching annotated HTMLs or extracted JSON.")
    args = parser.parse_args()
    try:
        stats, trends = load_cohort(args.analysis) if args.analysis else cohort_statistics(args.refresh_cache)
        stats["statement_coverage"] = statement_coverage(stats)
        reviews = load_reviews(args.reviewers, args.analysis, stats)
        write_bundle(args.output, stats, trends, reviews)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    if not reviews:
        print("Cohort only. Use --from-analysis with --reviewers to add physician agreement.")
    for source, name in SOURCE_NAMES.items():
        if not trends["coverage"][source].get("dated"):
            print(f"{name} has no usable dates. Check source metadata and rerun with --refresh-cache.")
        if not (stats.get("patient_clusters", {}).get(source) or {}).get("edit_rate", {}).get("patients"):
            print(f"{name} has no linked patients. Check source identifiers and rerun with --refresh-cache.")
    print(f"Edit-rate results: {args.output}")


if __name__ == "__main__":
    main()
