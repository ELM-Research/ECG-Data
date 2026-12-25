"""Extract physician annotations and compute inter-rater and model agreement statistics."""

import json
from html.parser import HTMLParser
from itertools import combinations

import numpy as np

from ecg_data.analysis.software_v_human.edits import SOURCE_NAMES
from ecg_data.analysis.software_v_human.statistics import (
    ALPHA,
    CATEGORIES,
    DEFAULT_BOOTSTRAP,
    DEFAULT_SEED,
    binary_classification_metrics,
    majority_consensus,
    multi_rater_agreement,
    pairwise_agreement,
    post_stratified_validation,
    software_versions,
    stuart_maxwell_test,
    wilson_ci,
)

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
                "model_category", "model_explanation", "software_report", "physician_report", "added", "deleted",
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

    paired = [r for r in consensus_rows if r["model_category"] is not None]
    y_true = [r["consensus"] for r in paired]
    y_pred = [r["model_category"] for r in paired]
    paired_strata = _strata(paired)
    confusion = _confusion_dict(y_pred, y_true)

    decisive = [r for r in paired if r["consensus"] in LLM_STRATA and r["model_category"] in LLM_STRATA]
    y_true_dec = [r["consensus"] for r in decisive]
    y_pred_dec = [r["model_category"] for r in decisive]
    decisive_strata = _strata(decisive)

    def _stratum_summary(subset):
        complete = [r for r in subset if r["complete_humans"]]
        sub = [r for r in complete if r["consensus"] is not None]
        n_s = len(sub)
        return {
            "sampled": len(subset),
            "incomplete": len(subset) - len(complete),
            "no_majority": len(complete) - n_s,
            "n": n_s,
            "unanimous": {
                cat: sum(r["consensus"] == cat and len(set(r["human_labels"])) == 1 for r in sub)
                for cat in CATEGORIES
            },
            **{cat: wilson_ci(sum(r["consensus"] == cat for r in sub), n_s) for cat in CATEGORIES},
        }

    edit_groups = (
        ("added_only", ("added_only",)),
        ("deleted_only", ("deleted_only",)),
        ("both", ("both",)),
        ("one_sided", ("added_only", "deleted_only")),
    )
    by_llm_stratum = {}
    by_llm_stratum_and_edit_type = {}
    for stratum in LLM_STRATA:
        sampled = [r for r in rows if r["model_category"] == stratum]
        by_llm_stratum[stratum] = _stratum_summary(sampled)
        by_llm_stratum_and_edit_type[stratum] = {
            group_key: _stratum_summary([r for r in sampled if r.get("change") in allowed])
            for group_key, allowed in edit_groups
        }

    llm_vs_consensus = {
        "n_compared": len(paired),
        "n_decisive": len(decisive),
        "confusion": confusion,
        "by_llm_stratum": by_llm_stratum,
        "by_llm_stratum_and_edit_type": by_llm_stratum_and_edit_type,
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
    sources = sorted({r["source"] for r in rows}, key=lambda s: (s not in SOURCE_NAMES, s))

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
