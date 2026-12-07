"""Offline tests for retrieval_analysis.py helpers."""
import pandas as pd
import pytest

import retrieval_analysis as ra


def test_holm_matches_hand_computation():
    # p sorted: 0.01 (x3 = 0.03), 0.04 (x2 = 0.08), 0.5 (x1 = 0.5)
    assert ra.holm([0.04, 0.5, 0.01]) == pytest.approx([0.08, 0.5, 0.03])


def test_holm_is_monotone_and_capped():
    adjusted = ra.holm([0.3, 0.2, 0.9, 0.25])
    assert adjusted == pytest.approx([0.8, 0.8, 0.9, 0.8])  # step-down keeps the running maximum
    assert max(ra.holm([0.6, 0.7])) == 1.0


def test_missed_and_false_alarm_flags():
    run = pd.DataFrame({"gold_relevance": ["Related", "Related", "Not related", "Not related"],
                        "pred_relevance": ["Not related", "Related", "Related", "Not related"]},
                       index=["a", "b", "c", "d"])
    assert list(ra.missed(run)) == [True, False, False, False]
    assert list(ra.false_alarm(run)) == [False, False, True, False]
    assert ra.run_pairs({7: run}, ra.missed) == {("a", 7)}
