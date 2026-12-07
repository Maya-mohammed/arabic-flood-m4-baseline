"""Offline tests for demo.py. No API calls."""
import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

import baseline
import demo
import evaluate
import treatment


class FakeClient:
    """Specialists answer Related / CAU; the Judge and the baseline answer the gold pair."""

    def __init__(self):
        self.models = self

    def generate_content(self, *, model, contents, config):
        if 'Return only JSON: {"relevance":"..."}' in contents:
            reply = {"relevance": "Related"}
        elif 'Return only JSON: {"information_type":"..."}' in contents:
            reply = {"information_type": "Caution and advice"}
        else:
            reply = {"relevance": "Related", "information_type": "Affected individuals"}
        return SimpleNamespace(text=json.dumps(reply), usage_metadata=SimpleNamespace(
            prompt_token_count=30, candidates_token_count=10,
            thoughts_token_count=None, total_token_count=40))


@pytest.fixture
def fake(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(baseline, "make_client", lambda: client)
    monkeypatch.setattr(treatment, "make_client", lambda: client)


CASE = {"ID": "[1]", "tweet_text": "tweet", "Relevance": "Related",
        "Information Type": "Affected individuals", "Event": "Kuwait floods"}


@pytest.mark.parametrize("system, stages", [
    ("baseline", ["initial", "self_review", "final"]),
    ("treatment", ["relevance_agent", "information_type_agent", "judge"]),
])
def test_live_run_uses_the_harness_and_keeps_every_stage(fake, system, stages):
    row, trace = demo.run_live(CASE, system, 42)
    assert [s["stage"] for s in trace] == stages
    assert row["exact_match"] is True
    assert row["case_id"] == "[1]" and row["seed"] == 42
    assert evaluate.classifier_for("baseline") is baseline.classify_tweet  # restored


def test_specialist_pair_is_shown_before_the_judge(fake):
    _, trace = demo.run_live(CASE, "treatment", 42)
    assert demo.label(trace[0]["prediction"]) == "Related"
    assert demo.label(trace[1]["prediction"]) == "CAU"
    assert demo.label(trace[2]["prediction"]) == "Related / AI"


def test_pick_by_number_and_at_random():
    cases = [{"ID": str(i)} for i in range(140)]
    assert demo.pick(cases, 17) == (17, cases[16])
    number, case = demo.pick(cases, None)
    assert 1 <= number <= 140 and case is cases[number - 1]
    with pytest.raises(SystemExit):
        demo.pick(cases, 141)


def test_saved_mode_reads_the_real_run_logs(monkeypatch, capsys):
    ids = pd.read_csv(demo.GOLDEN_IDS, dtype=str)
    monkeypatch.setattr(sys, "argv", ["demo.py", "--number", "1", "--saved",
                                      "--cases", "missing.csv"])
    demo.main()
    out = capsys.readouterr().out
    assert ids.loc[0, "ID"] in out
    assert out.count("seed 42:") == 2 and "not found" not in out
