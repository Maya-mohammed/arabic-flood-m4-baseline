"""Offline test for make_figures.py: the figure data match the report's tables."""
import pandas as pd

import make_figures as mf
from extra_analysis import load_runs
from score_runs import load_golden


def test_figure_data_match_the_saved_runs():
    golden = load_golden("m5/golden_set_ids.csv")
    runs = {"Single agent": load_runs(mf.BASELINE, golden),
            "Multi-agent": load_runs(mf.TREATMENT, golden)}
    groups = mf.per_gold_pair(runs).set_index(["system", "group"])
    assert groups.loc[("Single agent", "All"), "mean"] == 56.43
    assert groups.loc[("Multi-agent", "All"), "mean"] == 54.05
    assert groups.loc[("Multi-agent", "OUI"), "mean"] == 28.33
    assert groups.xs("Single agent")["n"].drop("All").sum() == 140
    stages = mf.stages(runs).set_index(["system", "stage"])["mean"]
    assert stages[("Single agent", "First pair")] == stages[("Multi-agent", "First pair")] == 52.86
    assert stages[("Single agent", "Second call")] == 55.24
    tokens = mf.tokens_vs_accuracy(runs)
    assert len(tokens) == 6 and set(tokens["seed"]) == {42, 123, 2026}
