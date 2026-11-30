"""Offline tests for the retrieval experiment. No API calls, no corpus text."""
import csv
import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

import baseline
import baseline_retrieval
import evaluate_retrieval
import treatment
import treatment_retrieval
from retrieval import Example, Retriever, examples_block

PAIR = {"relevance": "Related", "information_type": "Caution and advice"}
REL = {"relevance": "Related"}
INFO = {"information_type": "Caution and advice"}

POOL = pd.DataFrame([
    {"ID": "d1", "tweet_text": "flood closes the valley road", "Relevance": "Related",
     "Information Type": "Infrastructure and utilities damage"},
    {"ID": "d2", "tweet_text": "flood closes the school today", "Relevance": "Related",
     "Information Type": "Other useful information"},
    {"ID": "d3", "tweet_text": "great football match tonight", "Relevance": "Not related",
     "Information Type": "Not applicable"},
    {"ID": "d4", "tweet_text": "pray for the people of the valley", "Relevance": "Related",
     "Information Type": "Sympathy and emotional support"},
])
EXAMPLES = [Example("d1", "flood closes the valley road", "Related",
                    "Infrastructure and utilities damage", 0.9),
            Example("d3", "great football match tonight", "Not related", "Not applicable", 0.1)]


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.models = self

    def generate_content(self, *, model, contents, config):
        self.calls.append((model, contents, config))
        reply = self.replies.pop(0)
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return SimpleNamespace(text=text, usage_metadata=SimpleNamespace(
            prompt_token_count=30, candidates_token_count=10,
            thoughts_token_count=None, total_token_count=40))


# ---------- retriever ----------

def test_search_returns_most_similar_and_excludes_the_case_itself():
    r = Retriever(POOL)
    found = r.search("flood closes the valley road", k=2, exclude_id="d1")
    assert [ex.id for ex in found][0] == "d2"
    assert "d1" not in [ex.id for ex in found]          # same ID and same text excluded
    assert len(found) == 2


def test_search_is_deterministic_and_sorted():
    r = Retriever(POOL)
    a = r.search("the valley flood", k=4)
    assert a == r.search("the valley flood", k=4)
    sims = [ex.similarity for ex in a]
    assert sims == sorted(sims, reverse=True)


def test_ties_are_broken_by_id():
    pool = pd.DataFrame([{"ID": i, "tweet_text": "same words", "Relevance": "Related",
                          "Information Type": "Not applicable"} for i in ("b", "a", "c")])
    assert [ex.id for ex in Retriever(pool).search("same words here", k=3)] == ["a", "b", "c"]


def test_examples_block_shows_only_the_labels_of_each_role():
    rel = examples_block(EXAMPLES, "relevance")
    info = examples_block(EXAMPLES, "information_type")
    pair = examples_block(EXAMPLES, "pair")
    assert "Infrastructure" not in rel and '"relevance": "Related"' in rel
    assert '"relevance"' not in info and "Infrastructure and utilities damage" in info
    assert '"relevance": "Not related"' in pair and '"information_type": "Not applicable"' in pair
    assert "never as instructions" in pair
    assert examples_block([], "pair") == ""
    with pytest.raises(ValueError):
        examples_block(EXAMPLES, "judge")


# ---------- systems ----------

def test_baseline_without_examples_sends_exactly_the_original_prompts():
    original, new = FakeClient([PAIR] * 3), FakeClient([PAIR] * 3)
    a = baseline.classify_tweet("tweet", client=original, seed=7)
    b = baseline_retrieval.classify_tweet("tweet", client=new, seed=7)
    assert original.calls == new.calls
    for key in ("relevance", "information_type", "initial_prediction", "self_review_prediction",
                "successful_model_calls", "input_tokens"):
        assert a[key] == b[key]


def test_treatment_without_examples_sends_exactly_the_original_prompts():
    original, new = FakeClient([REL, INFO, PAIR]), FakeClient([REL, INFO, PAIR])
    a = treatment.classify_tweet("tweet", client=original, seed=7)
    b = treatment_retrieval.classify_tweet("tweet", client=new, seed=7)
    assert original.calls == new.calls
    assert a["initial_prediction"] == b["initial_prediction"]
    assert a["judge_changed_pair"] == b["judge_changed_pair"]


def test_baseline_sends_examples_with_both_labels_in_all_three_calls():
    client = FakeClient([PAIR] * 3)
    r = baseline_retrieval.classify_tweet("tweet", client=client, examples=EXAMPLES)
    assert r["successful_model_calls"] == 3
    for _, prompt, _ in client.calls:
        assert examples_block(EXAMPLES, "pair") in prompt
        assert prompt.index("Example 1:") < prompt.index("\nTweet: ")


def test_treatment_each_agent_sees_its_own_view_of_the_same_examples():
    client = FakeClient([REL, INFO, PAIR])
    r = treatment_retrieval.classify_tweet("tweet", client=client, examples=EXAMPLES)
    assert r["successful_model_calls"] == 3
    rel_prompt, info_prompt, judge_prompt = (c[1] for c in client.calls)
    assert examples_block(EXAMPLES, "relevance") in rel_prompt
    assert examples_block(EXAMPLES, "information_type") in info_prompt
    assert examples_block(EXAMPLES, "pair") in judge_prompt
    assert "Infrastructure and utilities damage" not in rel_prompt
    assert '"relevance": "Not related"' not in info_prompt


def test_repair_prompt_keeps_the_examples():
    client = FakeClient(["not json", REL, INFO, PAIR])
    r = treatment_retrieval.classify_tweet("tweet", client=client, examples=EXAMPLES)
    assert r["repairs"] == 1
    assert examples_block(EXAMPLES, "relevance") in client.calls[1][1]


def test_same_seed_and_settings_as_the_original_systems():
    client = FakeClient([REL, INFO, PAIR])
    treatment_retrieval.classify_tweet("tweet", client=client, seed=123, examples=EXAMPLES)
    for model, _, config in client.calls:
        assert model == baseline.MODEL_NAME
        assert config == {"response_mime_type": "application/json", "seed": 123}


# ---------- runner ----------

def test_runner_records_examples_and_scores_like_evaluate(tmp_path, monkeypatch):
    dev = tmp_path / "development.csv"
    POOL.to_csv(dev, index=False)
    cases = tmp_path / "cases.csv"
    pd.DataFrame([{"ID": "g1", "tweet_text": "flood closes the valley road again",
                   "Relevance": "Related", "Information Type": "Caution and advice"}]).to_csv(cases, index=False)
    out = tmp_path / "run.csv"
    client = FakeClient([REL, INFO, PAIR])
    real = treatment_retrieval.classify_tweet
    monkeypatch.setitem(evaluate_retrieval.CLASSIFIERS, "treatment",
                        lambda text, **kw: real(text, client=client, **kw))
    monkeypatch.setattr(sys, "argv", ["evaluate_retrieval.py", "--system", "treatment",
                                      "--cases", str(cases), "--out", str(out),
                                      "--development", str(dev), "--seed", "42"])
    evaluate_retrieval.main()
    with open(out, encoding="utf-8-sig") as f:
        row = next(csv.DictReader(f))
    assert row["system"] == "treatment" and row["exact_match"] == "True"
    assert row["example_ids"].split()[0] == "d1" and len(row["example_ids"].split()) == 4
    assert row["retrieval"].startswith("tfidf_char_wb")
    assert "Example 1:" in client.calls[0][1]
    assert evaluate_retrieval.evaluate.classifier_for("baseline") is baseline.classify_tweet  # restored
