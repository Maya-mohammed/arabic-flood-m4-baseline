"""Offline tests for evaluate_model.py (original systems with another model). No API calls."""
import csv
import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

import baseline
import evaluate
import evaluate_model
import treatment

PAIR = {"relevance": "Related", "information_type": "Caution and advice"}


class FakeClient:
    def __init__(self):
        self.calls = []
        self.models = self

    def generate_content(self, *, model, contents, config):
        self.calls.append((model, contents, config))
        if 'Return only JSON: {"relevance":"..."}' in contents:
            reply = {"relevance": "Related"}
        elif 'Return only JSON: {"information_type":"..."}' in contents:
            reply = {"information_type": "Caution and advice"}
        else:
            reply = PAIR
        return SimpleNamespace(text=json.dumps(reply), usage_metadata=SimpleNamespace(
            prompt_token_count=30, candidates_token_count=10,
            thoughts_token_count=None, total_token_count=40))


@pytest.fixture
def fake(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(baseline, "make_client", lambda: client)
    monkeypatch.setattr(treatment, "make_client", lambda: client)
    return client


@pytest.fixture
def cases(tmp_path):
    path = tmp_path / "cases.csv"
    pd.DataFrame([{"ID": f"c{i}", "tweet_text": f"tweet {i}", "Relevance": "Related",
                   "Information Type": "Caution and advice"} for i in range(3)]).to_csv(path, index=False)
    return path


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["evaluate_model.py", *args])
    evaluate_model.main()


@pytest.mark.parametrize("system", ["baseline", "treatment"])
def test_every_call_uses_the_given_model_with_the_same_settings(fake, cases, tmp_path, monkeypatch, system):
    out = tmp_path / "run.csv"
    run(monkeypatch, "--model", "other-model", "--system", system, "--cases", str(cases),
        "--out", str(out), "--seed", "42")
    assert len(fake.calls) == 9
    for model, _, config in fake.calls:
        assert model == "other-model"
        assert config == {"response_mime_type": "application/json", "seed": 42}
    with open(out, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert [r["model"] for r in rows] == ["other-model"] * 3
    assert all(r["system"] == system and r["exact_match"] == "True" for r in rows)
    assert list(rows[0]) == evaluate.FIELDS


def test_prompts_are_the_same_as_the_original_system(fake, cases, tmp_path, monkeypatch):
    run(monkeypatch, "--model", "other-model", "--system", "treatment", "--cases", str(cases),
        "--out", str(tmp_path / "a.csv"), "--seed", "1", "--limit", "1")
    new_prompts = [c[1] for c in fake.calls]
    fake.calls.clear()
    treatment.classify_tweet("tweet 0", seed=1)
    assert new_prompts == [c[1] for c in fake.calls]


def test_original_classifier_is_restored(fake, cases, tmp_path, monkeypatch):
    run(monkeypatch, "--model", "other-model", "--system", "baseline", "--cases", str(cases),
        "--out", str(tmp_path / "a.csv"), "--limit", "1")
    assert evaluate.classifier_for("baseline") is baseline.classify_tweet
    assert evaluate.classifier_for("treatment") is treatment.classify_tweet


def test_resume_continues_and_refuses_rows_from_another_model(fake, cases, tmp_path, monkeypatch):
    out = tmp_path / "run.csv"
    run(monkeypatch, "--model", "m1", "--system", "baseline", "--cases", str(cases),
        "--out", str(out), "--limit", "2")
    run(monkeypatch, "--model", "m1", "--system", "baseline", "--cases", str(cases),
        "--out", str(out), "--resume")
    assert len(fake.calls) == 9
    with pytest.raises(SystemExit):
        run(monkeypatch, "--model", "m2", "--system", "baseline", "--cases", str(cases),
            "--out", str(out), "--resume")
