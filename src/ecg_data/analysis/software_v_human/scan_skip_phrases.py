"""Scan saved pairs.jsonl for residual ED-note or non-interpretation referral statements."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from ecg_data.analysis.software_v_human.cohort import (
    POST_HOC_SKIP_PHRASES,
    classification_path,
    read_pairs,
)

DEFAULT_KEYWORDS = (
    "ed note",
    "emergency department",
    "machine read",
    "machine result",
    "t-system",
    "md interpretation",
    "ekg results",
    "ecg results",
    "dictat",
    "transcription",
)


def scan_pairs(path, *, keywords=DEFAULT_KEYWORDS, skip_phrases=POST_HOC_SKIP_PHRASES, min_count=1):
    """Stream pairs.jsonl and count retained statements matching candidate deferral keywords."""
    keywords = tuple(k.lower() for k in keywords)
    skip_phrases = tuple(p.lower() for p in skip_phrases)
    counts = defaultdict(Counter)
    matched_pairs = Counter()

    def consume(record):
        if record.get("change") is None:
            return
        statements = {
            s.lower()
            for key in ("software_report", "physician_report")
            for s in (record.get(key) or ())
        }
        hits = [s for s in statements if any(kw in s for kw in keywords)]
        if not hits:
            return
        status = "unchanged" if record["change"] == "unchanged" else (record.get("category") or "edited")
        matched_pairs[status] += 1
        for statement in hits:
            counts[statement]["pairs"] += 1
            counts[statement][status] += 1

    read_pairs(Path(path), consume)
    rows = []
    for statement, cnt in sorted(counts.items(), key=lambda item: (-item[1]["pairs"], item[0])):
        if cnt["pairs"] < min_count:
            continue
        covered = any(phrase in statement for phrase in skip_phrases)
        rows.append({
            "statement": statement,
            "pairs": cnt["pairs"],
            "unchanged": cnt["unchanged"],
            "factual": cnt["factual"],
            "preferential": cnt["preferential"],
            "uncertain": cnt["uncertain"],
            "covered_by_post_hoc_skip": covered,
        })
    return rows, dict(matched_pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs", type=Path, default=None,
        help="Path to pairs.jsonl (defaults to the AGH run configured in llm_edits_sglang.yaml).",
    )
    parser.add_argument("--keywords", nargs="+", default=list(DEFAULT_KEYWORDS))
    parser.add_argument("--min-count", type=int, default=5, help="Hide statements below this pair count.")
    args = parser.parse_args()

    path = args.pairs
    if path is None:
        config = Path(__file__).resolve().parents[1] / "config/llm_edits_sglang.yaml"
        path = classification_path(config)

    rows, totals = scan_pairs(path, keywords=args.keywords, min_count=args.min_count)
    print(f"Scanned: {path}")
    print(f"Active POST_HOC_SKIP_PHRASES: {list(POST_HOC_SKIP_PHRASES)}")
    print(f"Matched retained pairs by status: {totals}\n")
    print(f"{'Covered':<9} {'Pairs':>9} {'Unch':>8} {'Fact':>8} {'Pref':>8}  Statement")
    print("-" * 92)
    for row in rows:
        flag = "YES" if row["covered_by_post_hoc_skip"] else "NO"
        print(
            f"{flag:<9} {row['pairs']:>9,} {row['unchanged']:>8,} "
            f"{row['factual']:>8,} {row['preferential']:>8,}  {row['statement']}"
        )


if __name__ == "__main__":
    main()
