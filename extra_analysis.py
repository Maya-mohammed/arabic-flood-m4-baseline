"""Extra analyses of the saved baseline and treatment runs (no API calls).

Reads the same per-seed run files as compare_runs.py, checks them against the
frozen golden set with score_runs.load_run, and writes five tables:

1. final_stage_changes.csv: how often the last stage changed the first complete
   output, and whether the change fixed or broke the pair. Treatment: the Judge
   against the specialist pair. Baseline: the self-review and final calls
   against the initial call. Shares of all cases, per seed, mean and sample SD.
2. stage_ablation.csv: joint exact match of pairs that can be scored from the
   saved intermediate outputs: the baseline after its first call and after its
   self-review, the raw specialist pair, and the specialist pair merged by one
   of two fixed rules instead of the Judge. These are post-hoc variants scored
   from the same runs, not new runs.
3. pass_at_k.csv: pass@k and pass^k over the three seeds of each case.
4. error_categories.csv: every wrong final pair placed in one category of a
   fixed codebook, counted per system and seed. error_origin.csv says whether
   each error was already in the first complete output or was introduced by
   the last stage, and, for treatment relevance errors, what the Relevance
   Agent said. error_example_ids.csv lists case IDs per category (no text).
5. latency.csv: latency per seed with and without the cases in which the API
   was retried (retries include waits after rate-limit errors).

Example:
    python extra_analysis.py \
        --baseline m5/runs/baseline/seed_*.csv \
        --treatment m6/runs/treatment/seed_*.csv \
        --out m7/results/extra_analysis
"""
from __future__ import annotations

import argparse
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from labels import INFO_TYPE_LABELS, RELEVANCE_LABELS
from score_runs import load_golden, load_run, seed_from_path, valid_final

OTHER = "Other useful information"
NOT_APPLICABLE = "Not applicable"

CATEGORIES = {
    "E1_invalid_output": "No valid final pair (failed request, label outside the closed sets, or rule violation).",
    "E2_false_flood_alarm": "Gold Not related, predicted Related.",
    "E3_missed_flood_tweet": "Gold Related, predicted Not related.",
    "E4_other_useful_overuse": "Relevance correct; gold is one of the five specific types; predicted Other useful information.",
    "E5_type_to_not_applicable": "Relevance correct; gold is a specific type or Other useful information; predicted Not applicable.",
    "E6_not_applicable_to_type": "Gold Related with Not applicable; predicted Related with an information type.",
    "E7_wrong_specific_type": "Relevance correct; gold and prediction are two different types, prediction not Other useful information or Not applicable.",
}


# ---------- loading ----------

def load_runs(paths: list[str], golden: pd.DataFrame) -> dict[int, pd.DataFrame]:
    runs: dict[int, pd.DataFrame] = {}
    for path in sorted((Path(p) for p in paths), key=seed_from_path):
        seed = seed_from_path(path)
        if seed in runs:
            raise SystemExit(f"Seed {seed} given twice")
        runs[seed] = load_run(path, golden)
    return runs


# ---------- basic pieces ----------

def pair_correct(rel: pd.Series, info: pd.Series, run: pd.DataFrame) -> pd.Series:
    return (rel == run["gold_relevance"]) & (info == run["gold_information_type"])


def pair_valid(rel: pd.Series, info: pd.Series) -> pd.Series:
    allowed = rel.isin(RELEVANCE_LABELS) & info.isin(INFO_TYPE_LABELS)
    return allowed & ((rel != "Not related") | (info == NOT_APPLICABLE))


def final_correct(run: pd.DataFrame) -> pd.Series:
    """Same rule as score_runs: an invalid final pair counts as wrong."""
    return valid_final(run) & pair_correct(run["pred_relevance"], run["pred_information_type"], run)


def stage_correct(run: pd.DataFrame, prefix: str) -> pd.Series:
    """A saved intermediate pair counts as correct only if it is valid and matches gold."""
    rel, info = run[f"{prefix}_relevance"], run[f"{prefix}_information_type"]
    return pair_valid(rel, info) & pair_correct(rel, info, run)


def mean_sd(values: list[float]) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")


# ---------- 1. final-stage changes ----------

def final_stage_changes(run: pd.DataFrame) -> dict[str, float]:
    has_first = (run["initial_relevance"].isin(RELEVANCE_LABELS)
                 & run["initial_information_type"].isin(INFO_TYPE_LABELS))
    first_ok = stage_correct(run, "initial")
    final_ok = final_correct(run)
    changed = (valid_final(run) & has_first
               & ((run["pred_relevance"] != run["initial_relevance"])
                  | (run["pred_information_type"] != run["initial_information_type"])))
    return {
        "change_rate": changed.mean(),
        "helpful_change_rate": (changed & ~first_ok & final_ok).mean(),
        "harmful_change_rate": (changed & first_ok & ~final_ok).mean(),
        "wrong_to_wrong_rate": (changed & ~first_ok & ~final_ok).mean(),
    }


# ---------- 2. stage ablation ----------

def merge_relevance_first(run: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Keep the Relevance Agent's label; Not related forces Not applicable."""
    rel = run["initial_relevance"]
    info = run["initial_information_type"].where(rel != "Not related", NOT_APPLICABLE)
    return rel, info


def merge_type_first(run: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Keep the Information-Type Agent's label; a type other than Not applicable forces Related."""
    info = run["initial_information_type"]
    rel = run["initial_relevance"].where(
        (run["initial_relevance"] != "Not related") | (info == NOT_APPLICABLE), "Related")
    return rel, info


def stage_ablation(base_runs, treat_runs) -> pd.DataFrame:
    variants = {
        ("baseline", "Initial call only (first of three calls)"):
            lambda r: stage_correct(r, "initial"),
        ("baseline", "After self-review (second of three calls)"):
            lambda r: stage_correct(r, "review"),
        ("baseline", "Full baseline (final call)"): final_correct,
        ("treatment", "Specialist pair, no Judge (rule violations count as wrong)"):
            lambda r: stage_correct(r, "initial"),
        ("treatment", "Specialists + relevance-first rule instead of Judge"):
            lambda r: pair_valid(*merge_relevance_first(r)) & pair_correct(*merge_relevance_first(r), r),
        ("treatment", "Specialists + type-first rule instead of Judge"):
            lambda r: pair_valid(*merge_type_first(r)) & pair_correct(*merge_type_first(r), r),
        ("treatment", "Full treatment (Judge)"): final_correct,
    }
    rows = []
    for (system, variant), fn in variants.items():
        runs = base_runs if system == "baseline" else treat_runs
        per_seed = {seed: float(fn(run).mean()) for seed, run in runs.items()}
        mean, sd = mean_sd(list(per_seed.values()))
        rows.append({"system": system, "variant": variant,
                     **{f"seed_{s}": v for s, v in per_seed.items()},
                     "mean": mean, "sd": sd})
    table = pd.DataFrame(rows)
    for system in ("baseline", "treatment"):
        full = table.loc[(table["system"] == system) & table["variant"].str.startswith("Full"), "mean"].iloc[0]
        table.loc[table["system"] == system, "difference_from_full"] = (
            table.loc[table["system"] == system, "mean"] - full)
    return table


# ---------- 3. pass@k and pass^k ----------

def pass_at_k(n: int, c: int, k: int) -> float:
    return 1 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    return comb(c, k) / comb(n, k)


def pass_table(runs: dict[int, pd.DataFrame], system: str) -> pd.DataFrame:
    successes = pd.concat([final_correct(run) for run in runs.values()], axis=1).sum(axis=1).astype(int)
    n = len(runs)
    rows = []
    for k in range(1, n + 1):
        rows.append({"system": system, "k": k,
                     "pass_at_k": float(np.mean([pass_at_k(n, c, k) for c in successes])),
                     "pass_hat_k": float(np.mean([pass_hat_k(n, c, k) for c in successes]))})
    return pd.DataFrame(rows)


# ---------- 4. error categories ----------

def error_category(gold_rel: str, gold_info: str, pred_rel: str, pred_info: str, valid: bool) -> str | None:
    """Category of one final pair, or None when the pair is correct."""
    if not valid:
        return "E1_invalid_output"
    if (pred_rel, pred_info) == (gold_rel, gold_info):
        return None
    if gold_rel == "Not related":
        return "E2_false_flood_alarm"
    if pred_rel == "Not related":
        return "E3_missed_flood_tweet"
    if gold_info == NOT_APPLICABLE:
        return "E6_not_applicable_to_type"
    if pred_info == NOT_APPLICABLE:
        return "E5_type_to_not_applicable"
    if pred_info == OTHER:
        return "E4_other_useful_overuse"
    return "E7_wrong_specific_type"


def categorize(run: pd.DataFrame) -> pd.Series:
    valid = valid_final(run)
    return pd.Series([
        error_category(gr, gi, pr, pi, v)
        for gr, gi, pr, pi, v in zip(run["gold_relevance"], run["gold_information_type"],
                                     run["pred_relevance"], run["pred_information_type"], valid)
    ], index=run.index)


def error_tables(base_runs, treat_runs):
    count_rows, origin_rows, example_rows = [], [], []
    for system, runs in (("baseline", base_runs), ("treatment", treat_runs)):
        cats = {seed: categorize(run) for seed, run in runs.items()}
        total_wrong = sum(int(c.notna().sum()) for c in cats.values())
        for category, definition in CATEGORIES.items():
            per_seed = {seed: int((c == category).sum()) for seed, c in cats.items()}
            count_rows.append({"system": system, "category": category, "definition": definition,
                               **{f"seed_{s}": v for s, v in per_seed.items()},
                               "total": sum(per_seed.values()),
                               "share_of_wrong": sum(per_seed.values()) / total_wrong if total_wrong else np.nan})
            first_seed = min(runs)
            ids = list(cats[first_seed][cats[first_seed] == category].index)
            example_rows.append({"system": system, "category": category, "seed": first_seed,
                                 "cases": len(ids), "case_ids": " ".join(ids)})
        for seed, run in runs.items():
            wrong = cats[seed].notna()
            first_wrong = ~stage_correct(run, "initial")
            origin = {
                "system": system, "seed": seed, "wrong_final": int(wrong.sum()),
                "already_wrong_in_first_output": int((wrong & first_wrong).sum()),
                "introduced_by_last_stage": int((wrong & ~first_wrong).sum()),
            }
            if system == "treatment":
                missed = cats[seed] == "E3_missed_flood_tweet"
                alarm = cats[seed] == "E2_false_flood_alarm"
                origin["missed_flood_relevance_agent_said_not_related"] = int(
                    (missed & (run["initial_relevance"] == "Not related")).sum())
                origin["false_alarm_relevance_agent_said_related"] = int(
                    (alarm & (run["initial_relevance"] == "Related")).sum())
            origin_rows.append(origin)
    return pd.DataFrame(count_rows), pd.DataFrame(origin_rows), pd.DataFrame(example_rows)


def known_patterns(base_runs, treat_runs) -> pd.DataFrame:
    """The two patterns named in the feedback, counted over all case runs."""
    rows = []
    for system, runs in (("baseline", base_runs), ("treatment", treat_runs)):
        false_related = sum(int((valid_final(r) & (r["gold_relevance"] == "Not related")
                                 & (r["pred_relevance"] == "Related")).sum()) for r in runs.values())
        wrong_other = sum(int((valid_final(r) & (r["pred_information_type"] == OTHER)
                               & (r["gold_information_type"] != OTHER)).sum()) for r in runs.values())
        rows.append({"system": system, "case_runs": sum(len(r) for r in runs.values()),
                     "not_related_labelled_related": false_related,
                     "wrong_other_useful_information_predictions": wrong_other})
    return pd.DataFrame(rows)


# ---------- 5. latency ----------

def latency_table(runs: dict[int, pd.DataFrame], system: str) -> pd.DataFrame:
    rows = []
    for seed, run in runs.items():
        returned = run["error"].str.strip() == ""
        latency = pd.to_numeric(run.loc[returned, "latency_seconds"], errors="coerce")
        attempts = pd.to_numeric(run.loc[returned, "api_attempts"], errors="coerce")
        calls = pd.to_numeric(run.loc[returned, "model_calls"], errors="coerce")
        no_retry = attempts == calls
        rows.append({"system": system, "seed": seed, "cases": int(returned.sum()),
                     "cases_with_retries": int((~no_retry).sum()),
                     "mean_all": latency.mean(), "median_all": latency.median(),
                     "mean_without_retry_cases": latency[no_retry].mean(),
                     "median_without_retry_cases": latency[no_retry].median()})
    return pd.DataFrame(rows)


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--golden", default="m5/golden_set_ids.csv")
    ap.add_argument("--baseline", nargs="+", required=True, help="Baseline run files, seed_<n>.csv")
    ap.add_argument("--treatment", nargs="+", required=True, help="Treatment run files, seed_<n>.csv")
    ap.add_argument("--out", required=True, help="Folder for the result tables")
    args = ap.parse_args()

    golden = load_golden(args.golden)
    base_runs = load_runs(args.baseline, golden)
    treat_runs = load_runs(args.treatment, golden)
    if sorted(base_runs) != sorted(treat_runs):
        raise SystemExit("Baseline and treatment must cover the same seeds")
    for seed, run in treat_runs.items():
        if not (run["system"] == "treatment").all():
            raise SystemExit(f"Treatment seed {seed}: the system column is not 'treatment'")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for system, runs in (("baseline", base_runs), ("treatment", treat_runs)):
        per_seed = {seed: final_stage_changes(run) for seed, run in runs.items()}
        for metric in next(iter(per_seed.values())):
            values = [per_seed[s][metric] for s in runs]
            mean, sd = mean_sd(values)
            rows.append({"system": system, "metric": metric,
                         **{f"seed_{s}": per_seed[s][metric] for s in runs}, "mean": mean, "sd": sd})
    changes = pd.DataFrame(rows)
    ablation = stage_ablation(base_runs, treat_runs)
    passes = pd.concat([pass_table(base_runs, "baseline"), pass_table(treat_runs, "treatment")])
    categories, origins, examples = error_tables(base_runs, treat_runs)
    patterns = known_patterns(base_runs, treat_runs)
    latency = pd.concat([latency_table(base_runs, "baseline"), latency_table(treat_runs, "treatment")])

    changes.to_csv(out / "final_stage_changes.csv", index=False, float_format="%.6f")
    ablation.to_csv(out / "stage_ablation.csv", index=False, float_format="%.6f")
    passes.to_csv(out / "pass_at_k.csv", index=False, float_format="%.6f")
    categories.to_csv(out / "error_categories.csv", index=False, float_format="%.6f")
    origins.to_csv(out / "error_origin.csv", index=False)
    examples.to_csv(out / "error_example_ids.csv", index=False)
    patterns.to_csv(out / "known_patterns.csv", index=False)
    latency.to_csv(out / "latency.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", 70)
    print("Final-stage changes (share of all cases):")
    print(changes.to_string(index=False, float_format=lambda v: f"{100 * v:.2f}%"))
    print("\nStage ablation (joint exact match):")
    print(ablation.to_string(index=False, float_format=lambda v: f"{100 * v:.2f}%"))
    print("\npass@k and pass^k:")
    print(passes.to_string(index=False, float_format=lambda v: f"{100 * v:.2f}%"))
    print("\nError categories:")
    print(categories.drop(columns=["definition"]).to_string(index=False, float_format=lambda v: f"{100 * v:.1f}%"))
    print("\nError origin:")
    print(origins.to_string(index=False))
    print("\nPatterns named in the feedback:")
    print(patterns.to_string(index=False))
    print("\nLatency (s):")
    print(latency.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nTables saved in {out}/")


if __name__ == "__main__":
    main()
