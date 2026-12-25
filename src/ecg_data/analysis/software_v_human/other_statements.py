"""Aggregate and export top changed statements outside the 69 predefined ECG terms."""

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ecg_data.analysis.software_v_human.edits import EDIT_CHANGES, SOURCE_NAMES
from ecg_data.analysis.software_v_human.statistics import CATEGORIES, wilson_ci
from ecg_data.analysis.software_v_human.terms import TERMS

PREDEFINED_TERMS = frozenset(term.lower() for terms in TERMS.values() for term in terms)
EXPORT_LIMIT = 50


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
