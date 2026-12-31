"""Export a sampled subset of saved LLM classifications for offline annotation."""

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from ecg_data.analysis.software_v_human.analyze_annotations import extract
from ecg_data.analysis.software_v_human.cohort import (
    POST_HOC_SKIP_PHRASES,
    _matches_skip_phrases,
    _normalize_skip_phrases,
    read_pairs,
)
from ecg_data.analysis.software_v_human.edits import CHANGE_NAMES, INPUT_NAMES, SOURCE_NAMES
from ecg_data.analysis.software_v_human.llm_edits import SOURCES, _count, _pair_id, summarize
from ecg_data.analysis.software_v_human.other_statements import PREDEFINED_TERMS
from ecg_data.analysis.software_v_human.terms import TERMS
from ecg_data.preprocess.config.load import get_config

SAMPLING_MODES = ("predefined_terms", "other_only")


def _snapshot(root):
    root = Path(root)
    metadata = root / "run.json"
    run = json.loads(metadata.read_text()) if metadata.exists() else {
        "empty_reports": "unspecified", "undefined_ratio": None,
    }
    pairs, counts = [], {}

    def collect(record):
        _count(counts, record)
        pairs.append(record)

    incomplete = read_pairs(root / "pairs.jsonl", collect, sources=SOURCES.get(run.get("data_name"), SOURCE_NAMES))
    return {
        "run": run,
        "pairs": pairs,
        "incomplete_tail": incomplete,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "summary": summarize(
            counts,
            empty_reports=run["empty_reports"],
            undefined_ratio=run["undefined_ratio"],
            **{key: run.get(key, ()) for key in ("truncate", "remove", "skip")},
        ),
        "names": {"source": SOURCE_NAMES, "change": CHANGE_NAMES, "input": INPUT_NAMES},
    }


def _write_page(snapshot, page, annotation_script=""):
    template = Path(__file__).with_name("llm_edits.html").read_text()
    payload = json.dumps(snapshot, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page.write_text(
        template.replace("/* ANNOTATION SCRIPT */", annotation_script)
        .replace("<!-- SNAPSHOT -->", payload)
    )
    print(f"Saved {len(snapshot['pairs']):,} pairs to {page}")
    return page


def _balanced_sizes(counts, sample_size, rng):
    size = min(sample_size // len(counts), *counts)
    sizes = [size] * len(counts)
    if sum(sizes) < min(sample_size, sum(counts)):
        remaining = [count - size for count in counts]
        index = rng.choices(range(len(counts)), weights=remaining)[0]
        sizes[index] += 1
    return sizes


def _changed_terms(record):
    return {term.lower() for key in ("added", "deleted") for term in record.get(key) or []}


def _is_other_only(record):
    changed = _changed_terms(record)
    return bool(changed) and changed.isdisjoint(PREDEFINED_TERMS)


def _resolve_skip_phrases(post_hoc_skip):
    if post_hoc_skip == "default":
        return _normalize_skip_phrases(POST_HOC_SKIP_PHRASES)
    if post_hoc_skip == "none":
        return ()
    if isinstance(post_hoc_skip, (list, tuple)) and all(
        isinstance(phrase, str) and phrase.strip() for phrase in post_hoc_skip
    ):
        return _normalize_skip_phrases(post_hoc_skip)
    raise ValueError(
        "annotations.post_hoc_skip must be 'default', 'none', or a list of nonblank phrases."
    )


def _load_excluded_pair_ids(exclude_htmls):
    if exclude_htmls is None:
        return set(), ()
    if isinstance(exclude_htmls, (str, Path)) or not isinstance(exclude_htmls, (list, tuple)):
        raise ValueError("annotations.exclude_htmls must be a list of annotation HTML paths.")
    if any(not isinstance(path, (str, Path)) or not str(path).strip() for path in exclude_htmls):
        raise ValueError("annotations.exclude_htmls entries must be nonblank paths.")

    paths = tuple(Path(path) for path in exclude_htmls)
    excluded = set()
    for path in paths:
        records = extract(path)["records"]
        if not records:
            raise ValueError(f"No pairs found in excluded annotation HTML: {path}")
        excluded.update(_pair_id(record) for record in records)
    return excluded, paths


def _sample_uniform(group, sizes, rng):
    selected = set()
    for category, count in zip(group, sizes):
        selected.update(rng.sample(category, count))
    return selected


def _sample_terms(records, group, sizes, rng):
    pools = {term: [[], []] for terms in TERMS.values() for term in terms}
    for category, indices in enumerate(group):
        for index in indices:
            for term in _changed_terms(records[index]) & pools.keys():
                pools[term][category].append(index)
    for buckets in pools.values():
        for bucket in buckets:
            rng.shuffle(bucket)

    # Exhaust terms with both labels before using terms with only one.
    tiers = ([buckets for buckets in pools.values() if all(buckets)],
             [buckets for buckets in pools.values() if not all(buckets)])
    selected = set()
    remaining = sizes.copy()
    for tier in tiers:
        while any(remaining):
            before = len(selected)
            rng.shuffle(tier)
            for buckets in tier:
                for category, bucket in enumerate(buckets):
                    while bucket and bucket[-1] in selected:
                        bucket.pop()
                    if remaining[category] and bucket:
                        selected.add(bucket.pop())
                        remaining[category] -= 1
            if len(selected) == before:
                break

    # Preserve the requested balance if the listed terms run out.
    for category, count in zip(group, remaining):
        selected.update(rng.sample([index for index in category if index not in selected], count))
    return selected


def export_annotations(
    root,
    *,
    sample_size=200,
    seed=0,
    extra_roots=(),
    output="annotations.html",
    sampling="predefined_terms",
    exclude_htmls=(),
    post_hoc_skip="default",
):
    if type(sample_size) is not int or sample_size < 1:
        raise ValueError("annotations.sample_size must be a positive integer.")
    if type(seed) is not int:
        raise ValueError("annotations.seed must be an integer.")
    if sampling not in SAMPLING_MODES:
        raise ValueError(f"annotations.sampling must be one of {SAMPLING_MODES}.")
    if not isinstance(output, (str, Path)) or not str(output).strip():
        raise ValueError("annotations.output must be a nonblank filename or path.")

    skip_phrases = _resolve_skip_phrases(post_hoc_skip)
    excluded_ids, excluded_paths = _load_excluded_pair_ids(exclude_htmls)

    root = Path(root)
    output_path = Path(output)
    if not output_path.is_absolute():
        output_path = root / output_path

    roots = [root, *(Path(path) for path in extra_roots)]
    snapshots = [_snapshot(path) for path in roots]
    snapshot = snapshots[0]
    if len(snapshots) > 1:
        runs = [item["run"] for item in snapshots]
        for key in ("empty_reports", "undefined_ratio"):
            if any(run[key] != runs[0][key] for run in runs[1:]):
                raise ValueError(f"Annotation runs must use the same {key}.")
        snapshot["pairs"] = [record for item in snapshots for record in item["pairs"]]
        snapshot["incomplete_tail"] = any(item["incomplete_tail"] for item in snapshots)
        snapshot["run"] = {**runs[0], "runs": runs,
                           "completed": all(run["completed"] for run in runs)}

    datasets = tuple(dict.fromkeys(item["run"]["data_name"] for item in snapshots))
    categories = ("preferential", "factual")
    classified = [
        record for record in snapshot["pairs"]
        if record["status"] == "classified" and record["category"] in categories
    ]
    if len({_pair_id(record) for record in classified}) != len(classified):
        raise ValueError("Duplicate classified pair identities in pairs.jsonl.")

    eligible = [
        record for record in classified
        if _pair_id(record) not in excluded_ids
        and not _matches_skip_phrases(record, skip_phrases)
        and (sampling != "other_only" or _is_other_only(record))
    ]
    if not eligible:
        raise ValueError("No eligible classified preferential or factual pairs to annotate.")

    # Balance datasets, then categories within each dataset.
    groups = [[[index for index, record in enumerate(eligible)
                if record["source"].split("_", 1)[0] == dataset and record["category"] == category]
               for category in categories] for dataset in datasets]
    # Keep the existing limit of one extra pair when a category runs short.
    capacities = [min(sum(map(len, group)), 2 * min(map(len, group)) + 1) for group in groups]
    rng = random.Random(seed)
    sizes = _balanced_sizes(capacities, sample_size, rng)
    indices = set()
    selected_sizes = []
    for group, size in zip(groups, sizes):
        category_sizes = _balanced_sizes([len(category) for category in group], size, rng)
        selected_sizes.append(category_sizes)
        if sampling == "predefined_terms":
            indices.update(_sample_terms(eligible, group, category_sizes, rng))
        else:
            indices.update(_sample_uniform(group, category_sizes, rng))

    sampled = [record for index, record in enumerate(eligible) if index in indices]
    if {_pair_id(record) for record in sampled} & excluded_ids:
        raise RuntimeError("Sampled pairs overlap with excluded annotation HTMLs.")
    if sampling == "other_only" and any(not _is_other_only(record) for record in sampled):
        raise RuntimeError("Sampled other_only pairs include a predefined term change.")
    if skip_phrases and any(_matches_skip_phrases(record, skip_phrases) for record in sampled):
        raise RuntimeError("Sampled pairs include a post-hoc skipped phrase.")

    snapshot["pairs"] = sampled
    identity = json.dumps({"run": snapshot["run"], "pairs": snapshot["pairs"]},
                          sort_keys=True, allow_nan=False).encode()
    display_order = list(range(len(snapshot["pairs"])))
    rng.shuffle(display_order)

    if sampling == "predefined_terms":
        cohort = "Successfully classified preferential or factual changed pairs"
        method = (
            "Random sample without replacement, balanced by dataset and by preferential/factual within each dataset; "
            "round-robin over changed terms, prioritizing terms with both categories"
        )
    else:
        cohort = "Successfully classified preferential or factual changed pairs outside predefined terms"
        method = (
            "Random sample without replacement, balanced by dataset and by preferential/factual within each dataset; "
            "restricted to edits outside predefined terms"
        )

    snapshot["annotation"] = {
        "sample_id": hashlib.sha256(identity).hexdigest(),
        "source_jsonl": str((root / "pairs.jsonl").resolve()),
        "source_jsonls": [str((path / "pairs.jsonl").resolve()) for path in roots],
        "cohort": cohort,
        "method": method,
        "sampling": sampling,
        "post_hoc_skip": list(skip_phrases),
        "excluded_htmls": [str(path.resolve()) for path in excluded_paths],
        "excluded_pairs": len(excluded_ids),
        "requested_size": sample_size,
        "sample_size": len(snapshot["pairs"]),
        "eligible_pairs": len(eligible),
        "seed": seed,
        "display_order": display_order,
    }
    counts = {}
    for record in snapshot["pairs"]:
        _count(counts, record)
    run = snapshot["run"]
    snapshot["summary"] = summarize(counts, empty_reports=run["empty_reports"],
                                    undefined_ratio=run["undefined_ratio"])
    snapshot["figures"] = {}

    script = Path(__file__).with_name("llm_edits_annotation.js").read_text()
    breakdown = ", ".join(
        f"{dataset}={sum(category_sizes)} ("
        f"{'/'.join(f'{count} {category}' for category, count in zip(categories, category_sizes))})"
        for dataset, category_sizes in zip(datasets, selected_sizes)
    )
    print(
        f"Sampled {len(snapshot['pairs']):,} / {len(eligible):,} eligible pairs "
        f"[{sampling}; {breakdown}; excluded {len(excluded_ids):,} prior pairs; seed {seed}]."
    )
    return _write_page(snapshot, output_path, script)


if __name__ == "__main__":
    cfg = get_config()
    if cfg["experiment"] != "llm_edits":
        raise ValueError("Annotation requires experiment: llm_edits.")
    options = cfg.get("annotations", {}).copy()
    runs = options.pop("runs", None)
    if runs is None:
        runs = {cfg["data_name"]: cfg["plots"]["run_id"]}
    roots = [Path(cfg["save_path"]) / "llm_edits" / dataset / run_id
             for dataset, run_id in runs.items()]
    export_annotations(roots[0], extra_roots=roots[1:], **options)
