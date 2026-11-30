"""Offline tests for extra_analysis.py, using small hand-made runs."""
import math
import sys

import pandas as pd
import pytest

import extra_analysis as ea

GOLD = [
    ("A", "Related", "Affected individuals"),
    ("B", "Related", "Caution and advice"),
    ("C", "Not related", "Not applicable"),
    ("D", "Related", "Not applicable"),
]
COLUMNS = ["case_id", "gold_relevance", "gold_information_type",
           "initial_relevance", "initial_information_type",
           "review_relevance", "review_information_type",
           "pred_relevance", "pred_information_type", "exact_match", "valid_final_pair",
           "initial_violation", "latency_seconds", "model_calls", "api_attempts", "repairs",
           "input_tokens", "output_tokens", "reasoning_tokens", "total_tokens", "error",
           "system", "model", "seed", "judge_changed_pair"]


def make_run(first, final, review=None, system="treatment", attempts=None, latency=None):
    """first, final, review: lists of (relevance, information_type) in GOLD order."""
    review = review or [("", "")] * len(GOLD)
    attempts = attempts or [3] * len(GOLD)
    latency = latency or [2.0] * len(GOLD)
    rows = []
    for (cid, g_rel, g_info), (i_rel, i_info), (r_rel, r_info), (p_rel, p_info), att, lat in zip(
            GOLD, first, review, final, attempts, latency):
        rows.append({
            "case_id": cid, "gold_relevance": g_rel, "gold_information_type": g_info,
            "initial_relevance": i_rel, "initial_information_type": i_info,
            "review_relevance": r_rel, "review_information_type": r_info,
            "pred_relevance": p_rel, "pred_information_type": p_info,
            "exact_match": str((p_rel, p_info) == (g_rel, g_info)), "valid_final_pair": "True",
            "initial_violation": str(i_rel == "Not related" and i_info != "Not applicable"),
            "latency_seconds": str(lat), "model_calls": "3", "api_attempts": str(att),
            "repairs": "0", "input_tokens": "1000", "output_tokens": "50", "reasoning_tokens": "",
            "total_tokens": "1050", "error": "", "system": system, "model": "m", "seed": "1",
            "judge_changed_pair": "",
        })
    return pd.DataFrame(rows, columns=COLUMNS).set_index("case_id")


CORRECT = [(r, i) for _, r, i in GOLD]


def test_final_stage_changes_helpful_harmful_and_wrong_to_wrong():
    first = [("Related", "Other useful information"),   # A wrong
             ("Related", "Caution and advice"),         # B right
             ("Related", "Not applicable"),             # C wrong
             ("Related", "Not applicable")]             # D right
    final = [("Related", "Affected individuals"),       # A fixed
             ("Related", "Other useful information"),   # B broken
             ("Related", "Sympathy and emotional support"),  # C wrong to wrong
             ("Related", "Not applicable")]             # D unchanged
    m = ea.final_stage_changes(make_run(first, final))
    assert m["change_rate"] == 0.75
    assert m["helpful_change_rate"] == 0.25
    assert m["harmful_change_rate"] == 0.25
    assert m["wrong_to_wrong_rate"] == 0.25


def test_rule_merges_resolve_specialist_disagreement_both_ways():
    first = [("Not related", "Affected individuals"),   # A: disagreement, gold Related
             ("Related", "Caution and advice"),
             ("Not related", "Not applicable"),
             ("Related", "Not applicable")]
    run = make_run(first, CORRECT)
    rel, info = ea.merge_relevance_first(run)
    assert (rel["A"], info["A"]) == ("Not related", "Not applicable")
    rel, info = ea.merge_type_first(run)
    assert (rel["A"], info["A"]) == ("Related", "Affected individuals")
    assert (rel["C"], info["C"]) == ("Not related", "Not applicable")   # agreement kept
    assert (rel["D"], info["D"]) == ("Related", "Not applicable")       # allowed pair kept


def test_raw_specialist_pair_with_rule_violation_counts_as_wrong():
    first = [("Not related", "Affected individuals")] + CORRECT[1:]
    run = make_run(first, CORRECT)
    assert list(ea.stage_correct(run, "initial")) == [False, True, True, True]


def test_stage_ablation_difference_from_full():
    base_first = [("Related", "Other useful information")] + CORRECT[1:]
    base = {1: make_run(base_first, CORRECT, review=CORRECT, system="baseline")}
    treat_first = [("Not related", "Affected individuals")] + CORRECT[1:]
    treat = {1: make_run(treat_first, CORRECT)}
    table = ea.stage_ablation(base, treat).set_index("variant")
    assert table.loc["Initial call only (first of three calls)", "mean"] == 0.75
    assert table.loc["Initial call only (first of three calls)", "difference_from_full"] == -0.25
    assert table.loc["Specialists + type-first rule instead of Judge", "mean"] == 1.0
    assert table.loc["Specialists + relevance-first rule instead of Judge", "mean"] == 0.75


def test_pass_at_k_matches_template_example():
    # Template example, n = 3 runs: case successes 3, 2, 1, 0.
    successes = [3, 2, 1, 0]
    mean = lambda f, k: sum(f(3, c, k) for c in successes) / len(successes)
    assert mean(ea.pass_at_k, 1) == pytest.approx(0.50)
    assert mean(ea.pass_at_k, 2) == pytest.approx(2 / 3)
    assert mean(ea.pass_hat_k, 2) == pytest.approx(1 / 3)
    assert mean(ea.pass_hat_k, 1) == pytest.approx(0.50)


def test_pass_table_from_runs():
    wrong_a = [("Related", "Caution and advice")] + CORRECT[1:]
    runs = {1: make_run(CORRECT, CORRECT), 2: make_run(CORRECT, wrong_a), 3: make_run(CORRECT, CORRECT)}
    table = ea.pass_table(runs, "treatment").set_index("k")
    assert table.loc[1, "pass_at_k"] == pytest.approx(11 / 12)
    assert table.loc[3, "pass_at_k"] == 1.0
    assert table.loc[3, "pass_hat_k"] == 0.75


@pytest.mark.parametrize("gold, pred, valid, expected", [
    (("Related", "Affected individuals"), ("Related", "Affected individuals"), True, None),
    (("Related", "Affected individuals"), ("Related", "Affected individuals"), False, "E1_invalid_output"),
    (("Not related", "Not applicable"), ("Related", "Not applicable"), True, "E2_false_flood_alarm"),
    (("Related", "Caution and advice"), ("Not related", "Not applicable"), True, "E3_missed_flood_tweet"),
    (("Related", "Caution and advice"), ("Related", "Other useful information"), True, "E4_other_useful_overuse"),
    (("Related", "Other useful information"), ("Related", "Not applicable"), True, "E5_type_to_not_applicable"),
    (("Related", "Not applicable"), ("Related", "Other useful information"), True, "E6_not_applicable_to_type"),
    (("Related", "Other useful information"), ("Related", "Affected individuals"), True, "E7_wrong_specific_type"),
])
def test_error_category(gold, pred, valid, expected):
    assert ea.error_category(*gold, *pred, valid) == expected


def test_every_wrong_case_gets_exactly_one_category():
    final = [("Related", "Other useful information"), ("Not related", "Not applicable"),
             ("Related", "Not applicable"), ("Related", "Affected individuals")]
    cats = ea.categorize(make_run(CORRECT, final))
    assert cats.notna().sum() == 4
    assert list(cats) == ["E4_other_useful_overuse", "E3_missed_flood_tweet",
                          "E2_false_flood_alarm", "E6_not_applicable_to_type"]


def test_latency_without_retry_cases():
    run = make_run(CORRECT, CORRECT, attempts=[3, 4, 3, 3], latency=[2.0, 60.0, 4.0, 6.0])
    row = ea.latency_table({1: run}, "baseline").iloc[0]
    assert row["cases_with_retries"] == 1
    assert row["mean_all"] == 18.0
    assert row["mean_without_retry_cases"] == 4.0


def test_main_writes_all_tables(tmp_path, monkeypatch):
    golden = pd.DataFrame(GOLD, columns=["ID", "Relevance", "Information Type"])
    golden_path = tmp_path / "golden.csv"
    golden.to_csv(golden_path, index=False)
    paths = {}
    for system in ("baseline", "treatment"):
        for seed in (1, 2):
            run = make_run(CORRECT, CORRECT, review=CORRECT if system == "baseline" else None, system=system)
            path = tmp_path / system / f"seed_{seed}.csv"
            path.parent.mkdir(exist_ok=True)
            run.reset_index().to_csv(path, index=False)
            paths.setdefault(system, []).append(str(path))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["extra_analysis.py", "--golden", str(golden_path),
                                      "--baseline", *paths["baseline"],
                                      "--treatment", *paths["treatment"], "--out", str(out)])
    ea.main()
    for name in ("final_stage_changes", "stage_ablation", "pass_at_k", "error_categories",
                 "error_origin", "error_example_ids", "known_patterns", "latency"):
        assert (out / f"{name}.csv").exists()
    ablation = pd.read_csv(out / "stage_ablation.csv")
    assert (ablation["mean"] == 1.0).all()
    assert not math.isnan(ablation["sd"].iloc[0])
