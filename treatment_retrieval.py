"""Three-agent treatment with retrieved examples (M7 retrieval experiment).

Same agents, star topology, single round and three planned calls as
treatment.py. The only change: each prompt (including a repair prompt) also
holds the retrieved similar development tweets, placed between the rules and
the tweet. Each agent sees the examples with the labels of its own role: the
Relevance Agent sees their relevance, the Information-Type Agent their
information type, and the Judge both labels, as in baseline_retrieval.py.
Prompts, rules, parser, model, settings, retry and repair rules are imported
from treatment.py and baseline.py, which this file does not change. With no
examples the prompts are identical to treatment.py; tests/test_retrieval.py
checks this.
"""
from __future__ import annotations

import json
import time
from typing import Any

from baseline import (MAX_API_ATTEMPTS, MAX_FORMAT_REPAIRS, MODEL_NAME,
                      RATE_LIMIT_WAIT, is_consistent, make_client)
from retrieval import Example, examples_block
from treatment import INFO_TYPE_RULES, JUDGE_RULES, RELEVANCE_RULES, _parse

__all__ = ["classify_tweet", "MODEL_NAME"]


def classify_tweet(tweet_text: str, *, client=None, model: str = MODEL_NAME,
                   seed: int | None = None,
                   examples: list[Example] | None = None) -> dict[str, Any]:
    """Classify one tweet with the three-agent system.

    Returns the same keys as baseline.classify_tweet. Here
    initial_prediction is the specialist pair (the first complete output),
    and self_review_prediction is None. Treatment-only fields describe the
    specialist outputs and what the Judge changed.
    """
    if not isinstance(tweet_text, str) or not tweet_text.strip():
        raise ValueError("Please enter a nonempty tweet")
    tweet_text = tweet_text.strip()
    if client is None:
        client = make_client()

    usage = {"input_tokens": 0, "output_tokens": 0,
             "reasoning_tokens": 0, "total_tokens": 0}
    usage_available = {k: True for k in usage}
    counters = {"api_attempts": 0, "successful_model_calls": 0, "repairs": 0}
    call_log: list[dict[str, Any]] = []
    began = time.perf_counter()
    config: dict[str, Any] = {"response_mime_type": "application/json"}
    if seed is not None:
        config["seed"] = seed

    # Same request, usage and retry handling as baseline.classify_tweet.
    def model_call(prompt: str, stage: str) -> str:
        for retry in range(MAX_API_ATTEMPTS):
            counters["api_attempts"] += 1
            call_started = time.perf_counter()
            try:
                resp = client.models.generate_content(
                    model=model, contents=prompt, config=config
                )
                duration = time.perf_counter() - call_started
                counters["successful_model_calls"] += 1
                metadata = getattr(resp, "usage_metadata", None)
                for output_key, sdk_key in (
                    ("input_tokens", "prompt_token_count"),
                    ("output_tokens", "candidates_token_count"),
                    ("reasoning_tokens", "thoughts_token_count"),
                    ("total_tokens", "total_token_count"),
                ):
                    number = getattr(metadata, sdk_key, None) if metadata is not None else None
                    if number is None:
                        usage_available[output_key] = False
                    else:
                        usage[output_key] += int(number)
                call_log.append({"stage": stage, "duration_seconds": round(duration, 4),
                                 "usage_metadata_present": metadata is not None})
                return resp.text
            except Exception as exc:
                code = getattr(exc, "code", None)
                if code not in (429, 500, 502, 503, 504) or retry == MAX_API_ATTEMPTS - 1:
                    raise
                time.sleep(RATE_LIMIT_WAIT * (retry + 1) if code == 429 else 2 ** retry)
        raise RuntimeError("Unreachable retry state")

    safe_tweet = json.dumps(tweet_text, ensure_ascii=False)
    examples = examples or []
    fields = {
        "relevance": ({"relevance"}, RELEVANCE_RULES + examples_block(examples, "relevance")),
        "information_type": ({"information_type"},
                             INFO_TYPE_RULES + examples_block(examples, "information_type")),
        "pair": ({"relevance", "information_type"}, JUDGE_RULES + examples_block(examples, "pair")),
    }

    def get_output(prompt: str, stage: str, kind: str, *, final: bool = False) -> dict[str, str]:
        keys, rules = fields[kind]
        raw = model_call(prompt, stage)
        for repair in range(MAX_FORMAT_REPAIRS + 1):
            try:
                result = _parse(raw, keys)
                if final and not is_consistent(result):
                    raise ValueError("Final pair violates Not related => Not applicable")
                call_log[-1]["prediction"] = dict(result)
                return result
            except (ValueError, json.JSONDecodeError) as exc:
                if repair == MAX_FORMAT_REPAIRS:
                    raise ValueError(f"{stage}: invalid output after bounded repair: {exc}") from exc
                counters["repairs"] += 1
                repair_prompt = (
                    "Repair the following output so it uses the closed labels "
                    "and the JSON format, and, for the final stage, the one-way consistency rule.\n"
                    + rules + "\nTweet: " + safe_tweet
                    + "\nPrevious output: " + json.dumps(raw, ensure_ascii=False)
                )
                raw = model_call(repair_prompt, stage + "_repair")
        raise AssertionError("Unreachable output repair state")

    relevance_out = get_output(
        "You are the Relevance Agent for Arabic flood-crisis tweets. "
        "Decide only whether the tweet is about a flood event.\n"
        + fields["relevance"][1] + "\nTweet: " + safe_tweet,
        "relevance_agent", "relevance",
    )
    info_out = get_output(
        "You are the Information-Type Agent for Arabic flood-crisis tweets. "
        "Decide only which type of information the tweet gives.\n"
        + fields["information_type"][1] + "\nTweet: " + safe_tweet,
        "information_type_agent", "information_type",
    )
    specialist_pair = {"relevance": relevance_out["relevance"],
                       "information_type": info_out["information_type"]}
    final = get_output(
        "You are the Judge. Two specialists classified the same tweet independently. "
        "Produce the FINAL joint classification using the original tweet and both specialist outputs.\n"
        + fields["pair"][1] + "\nTweet: " + safe_tweet
        + "\nRelevance Agent: " + json.dumps(relevance_out, ensure_ascii=False)
        + "\nInformation-Type Agent: " + json.dumps(info_out, ensure_ascii=False),
        "judge", "pair", final=True,
    )
    return {
        **final,
        "model": model,
        "seed": seed,
        "latency_seconds": round(time.perf_counter() - began, 4),
        "planned_model_calls": 3,
        **counters,
        **{k: (v if usage_available[k] else None) for k, v in usage.items()},
        "initial_prediction": specialist_pair,
        "self_review_prediction": None,
        "initial_consistency_violation": not is_consistent(specialist_pair),
        "judge_changed_pair": final != specialist_pair,
        "stages": call_log,
    }
