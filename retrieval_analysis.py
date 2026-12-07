"""Retrieval experiment: analyses beyond compare_runs.py and extra_analysis.py (no API calls).

Reads the original runs (M5 baseline, M6 treatment) and the retrieval runs of
both systems, and writes:

1. holm.csv: the paired McNemar tests reported in the paper (original
   comparison and the three retrieval comparisons) with Holm-adjusted p-values.
2. relevance_errors.csv: per system and condition, missed flood tweets and false
   flood alarms (case runs and distinct tweets), and for the multi-agent system
   how many original misses retrieval fixed and how many new ones it made.
3. seed_consistency.csv: tweets whose final pair changed across the seeds.
4. example_relevance.csv: for golden-set tweets that are Related or Not related,
   the share of their five retrieved examples that are Related.
5. near_copies.csv: joint exact match on the tweets whose closest retrieved
   example has similarity >= 0.8, and on the other tweets.

Example:
    python retrieval_analysis.py --out m7/results/retrieval/retrieval_analysis
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from score_runs import load_golden, load_run, valid_final

SEEDS = (42, 123, 2026)
RUNS = {
    ("baseline", "without retrieval"): "m5/runs/baseline/seed_{}.csv",
    ("treatment", "without retrieval"): "m6/runs/treatment/seed_{}.csv",
    ("baseline", "with retrieval"): "m7/runs/retrieval/baseline/seed_{}.csv",
    ("treatment", "with retrieval"): "m7/runs/retrieval/treatment/seed_{}.csv",
}
TESTS = {
    "Original: treatment vs baseline": "m6/results/feedback_item_1/paired_statistics.csv",
    "With retrieval: treatment vs baseline": "m7/results/retrieval/comparison/paired_statistics.csv",
    "Baseline: with vs without retrieval": "m7/results/retrieval/baseline_without_vs_with/paired_statistics.csv",
    "Treatment: with vs without retrieval": "m7/results/retrieval/treatment_without_vs_with/paired_statistics.csv",
}
NEAR_COPY = 0.8


def correct(run: pd.DataFrame) -> pd.Series:
    return valid_final(run) & (run["pred_relevance"] == run["gold_relevance"]) & (
        run["pred_information_type"] == run["gold_information_type"])


def missed(run: pd.DataFrame) -> pd.Series:
    return (run["gold_relevance"] == "Related") & (run["pred_relevance"] == "Not related")


def false_alarm(run: pd.DataFrame) -> pd.Series:
    return (run["gold_relevance"] == "Not related") & (run["pred_relevance"] == "Related")


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjustment, returned in the input order."""
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[idx]))
        adjusted[idx] = running
    return adjusted


def run_pairs(runs: dict[int, pd.DataFrame], flag) -> set[tuple[str, int]]:
    return {(case, seed) for seed, run in runs.items() for case in run.index[flag(run)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--golden", default="m5/golden_set_ids.csv")
    ap.add_argument("--examples", default="m7/retrieval/golden_set_examples.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    golden = load_golden(args.golden)
    runs = {key: {s: load_run(Path(path.format(s)), golden) for s in SEEDS} for key, path in RUNS.items()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Holm
    rows = []
    for name, path in TESTS.items():
        stats = pd.read_csv(path).iloc[0]
        rows.append({"comparison": name, "difference_pp": stats["difference_pp"],
                     "ci95_low_pp": stats["ci95_low_pp"], "ci95_high_pp": stats["ci95_high_pp"],
                     "first_only": int(stats["majority_baseline_only"]),
                     "second_only": int(stats["majority_treatment_only"]),
                     "mcnemar_p": stats["mcnemar_exact_two_sided_p"]})
    tests = pd.DataFrame(rows)
    tests["holm_adjusted_p"] = holm(tests["mcnemar_p"].tolist())
    tests.to_csv(out / "holm.csv", index=False, float_format="%.6f")

    # 2. Relevance errors
    rows = []
    for (system, condition), r in runs.items():
        miss, alarm = run_pairs(r, missed), run_pairs(r, false_alarm)
        rows.append({"system": system, "condition": condition,
                     "missed_flood_case_runs": len(miss), "missed_flood_tweets": len({c for c, _ in miss}),
                     "false_alarm_case_runs": len(alarm), "false_alarm_tweets": len({c for c, _ in alarm})})
    errors = pd.DataFrame(rows)
    for system in ("baseline", "treatment"):
        before = run_pairs(runs[(system, "without retrieval")], missed)
        after = run_pairs(runs[(system, "with retrieval")], missed)
        mask = (errors["system"] == system) & (errors["condition"] == "with retrieval")
        errors.loc[mask, "original_misses_fixed"] = len(before - after)
        errors.loc[mask, "new_misses"] = len(after - before)
    errors.to_csv(out / "relevance_errors.csv", index=False)

    # 3. Seed consistency
    rows = []
    for (system, condition), r in runs.items():
        pairs = pd.concat([r[s]["pred_relevance"] + "|" + r[s]["pred_information_type"] for s in SEEDS], axis=1)
        rows.append({"system": system, "condition": condition,
                     "tweets_changing_across_seeds": int((pairs.nunique(axis=1) > 1).sum())})
    pd.DataFrame(rows).to_csv(out / "seed_consistency.csv", index=False)

    # 4 and 5 use the retrieved examples
    ex = pd.read_csv(args.examples, dtype=str)
    ex["rank"] = ex["rank"].astype(int)
    ex["similarity"] = ex["similarity"].astype(float)
    gold = runs[("baseline", "without retrieval")][SEEDS[0]][["gold_relevance", "gold_information_type"]]
    ex = ex.join(gold, on="case_id")
    rows = []
    for relevance, group in ex.groupby("gold_relevance"):
        related = group.groupby("case_id")["example_relevance"].apply(lambda x: int((x == "Related").sum()))
        rows.append({"gold_relevance": relevance, "tweets": int(related.size),
                     "share_of_examples_related": float((group["example_relevance"] == "Related").mean()),
                     "tweets_with_3_or_more_related_examples": int((related >= 3).sum())})
    pd.DataFrame(rows).to_csv(out / "example_relevance.csv", index=False, float_format="%.6f")

    top = ex[ex["rank"] == 1].set_index("case_id")
    near = top.index[top["similarity"] >= NEAR_COPY]
    rows = []
    for (system, condition), r in runs.items():
        rows.append({"system": system, "condition": condition, "near_copy_tweets": len(near),
                     "joint_exact_match_near_copies": float(np.mean([correct(r[s]).loc[near].mean() for s in SEEDS])),
                     "joint_exact_match_other_tweets": float(np.mean([correct(r[s]).drop(near).mean() for s in SEEDS]))})
    pd.DataFrame(rows).to_csv(out / "near_copies.csv", index=False, float_format="%.6f")

    pd.set_option("display.width", 200)
    for name in ("holm", "relevance_errors", "seed_consistency", "example_relevance", "near_copies"):
        print(f"\n{name}:")
        print(pd.read_csv(out / f"{name}.csv").to_string(index=False))
    print(f"\nTables saved in {out}/")


if __name__ == "__main__":
    main()
