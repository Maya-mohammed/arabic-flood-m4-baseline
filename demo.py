"""Live demo for the final presentation (M8).

Runs one golden-set tweet through the single-agent baseline and then the
multi-agent system, prints what each stage returned, and scores both final
pairs with the same harness used for the experiments (evaluate.run_case).
If the API fails, --saved shows the same tweet from the saved run logs, with
no API call.

The tweet text comes from private_data/golden_set.csv, which is rebuilt from
the authors' repository and is never committed. The prompts, labels and
systems are imported unchanged; this file only calls and prints them.

Examples:
    python demo.py                      # random golden-set tweet, live
    python demo.py --number 17          # tweet 17 of 140, live
    python demo.py --number 17 --saved  # same tweet from the saved logs
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import evaluate

HERE = Path(__file__).parent
GOLDEN_TEXT = HERE / "private_data" / "golden_set.csv"
GOLDEN_IDS = HERE / "m5" / "golden_set_ids.csv"
SAVED = {
    "baseline": HERE / "m5" / "runs" / "baseline",
    "treatment": HERE / "m6" / "runs" / "treatment",
}
SEEDS = (42, 123, 2026)

SHORT = {
    "Affected individuals": "AI", "Infrastructure and utilities damage": "INF",
    "Donations and volunteering": "DON", "Caution and advice": "CAU",
    "Sympathy and emotional support": "SYM", "Other useful information": "OUI",
    "Not applicable": "NA", "Related": "Related", "Not related": "Not related",
}
STAGE_NAMES = {
    "initial": "1. Initial classification",
    "self_review": "2. Self-review",
    "final": "3. Final classification",
    "relevance_agent": "1. Relevance Agent",
    "information_type_agent": "2. Information-Type Agent",
    "judge": "3. Judge (final)",
}
TITLES = {"baseline": "SINGLE AGENT (baseline): one agent, 3 calls",
          "treatment": "MULTI-AGENT: Relevance Agent + Information-Type Agent -> Judge, 3 calls"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def pick(cases: list[dict[str, str]], number: int | None) -> tuple[int, dict[str, str]]:
    """Case `number` (1-based), or a random one when number is None."""
    if number is None:
        number = random.SystemRandom().randint(1, len(cases))
    if not 1 <= number <= len(cases):
        raise SystemExit(f"Choose a number from 1 to {len(cases)}.")
    return number, cases[number - 1]


def label(pair: dict | None, rel: str = "relevance", info: str = "information_type") -> str:
    if not pair:
        return "-"
    parts = [SHORT.get(pair.get(k, ""), pair.get(k, "")) for k in (rel, info) if pair.get(k)]
    return " / ".join(parts) if parts else "-"


def run_live(case: dict[str, str], system: str, seed: int) -> tuple[dict, list[dict]]:
    """Score one case with the experiment harness and keep each stage's output."""
    captured: dict = {}
    original = evaluate.classifier_for

    def capturing(name: str):
        classify = original(name)

        def call(text, seed=None):
            captured["result"] = classify(text, seed=seed)
            return captured["result"]
        return call

    evaluate.classifier_for = capturing
    try:
        row = evaluate.run_case(0, case, seed, system)
    finally:
        evaluate.classifier_for = original
    return row, captured.get("result", {}).get("stages", [])


def print_live(system: str, row: dict, stages: list[dict]) -> None:
    print(f"\n=== {TITLES[system]} ===")
    for s in stages:
        print(f"  {STAGE_NAMES.get(s['stage'], s['stage']):<28} -> {label(s.get('prediction')):<22}"
              f" ({s['duration_seconds']:.1f} s)")
    print_score(row)
    if system == "treatment" and row.get("judge_changed_pair") != "":
        print(f"  Judge changed the specialists' pair: {'yes' if row['judge_changed_pair'] else 'no'}")
    if row.get("error"):
        print(f"  Error: {row['error']}")
    else:
        print(f"  Calls: {row['model_calls']} | API attempts: {row['api_attempts']} | "
              f"repairs: {row['repairs']} | tokens: {row['total_tokens']} | "
              f"time: {float(row['latency_seconds']):.1f} s")


def print_score(row: dict) -> None:
    final = label(row, "pred_relevance", "pred_information_type")
    gold = label(row, "gold_relevance", "gold_information_type")
    verdict = "CORRECT" if str(row.get("exact_match")) == "True" else "WRONG"
    print(f"  Final pair: {final}   Gold: {gold}   Harness score (joint exact match): {verdict}")


def print_saved(case_id: str) -> None:
    """The same tweet in the saved runs: every stage, every seed."""
    for system, folder in SAVED.items():
        print(f"\n=== {TITLES[system]} | saved run logs ===")
        for seed in SEEDS:
            rows = {r["case_id"]: r for r in read_csv(folder / f"seed_{seed}.csv")}
            row = rows.get(case_id)
            if row is None:
                print(f"  seed {seed}: not found")
                continue
            first = label(row, "initial_relevance", "initial_information_type")
            review = label(row, "review_relevance", "review_information_type")
            middle = f" -> review {review}" if system == "baseline" else ""
            first_name = "initial" if system == "baseline" else "specialists"
            print(f"  seed {seed}: {first_name} {first}{middle} -> final "
                  f"{label(row, 'pred_relevance', 'pred_information_type')} | "
                  f"{'CORRECT' if row['exact_match'] == 'True' else 'WRONG'} | "
                  f"file {folder.relative_to(HERE)}/seed_{seed}.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--number", type=int, help="golden-set tweet 1-140 (default: random)")
    parser.add_argument("--seed", type=int, default=42, help="seed for the live run (default 42)")
    parser.add_argument("--saved", action="store_true", help="show the saved run logs, no API call")
    parser.add_argument("--cases", type=Path, default=GOLDEN_TEXT)
    args = parser.parse_args()

    have_text = args.cases.exists()
    if not have_text and not args.saved:
        raise SystemExit(f"{args.cases} not found. Rebuild it (see README) or use --saved.")
    cases = read_csv(args.cases if have_text else GOLDEN_IDS)
    number, case = pick(cases, args.number)
    case_id = evaluate.case_id_of(number, case)

    print(f"Golden-set tweet {number} of {len(cases)} | ID {case_id} | event: {case.get('Event', '-')}")
    if have_text:
        print(f"Tweet: {case['tweet_text']}")
    print(f"Gold labels: {label(case, 'Relevance', 'Information Type')}")
    print("Codes: AI affected individuals, INF infrastructure, DON donations, CAU caution, "
          "SYM sympathy, OUI other useful information, NA not applicable")

    if args.saved:
        print_saved(case_id)
        return
    for system in ("baseline", "treatment"):
        try:
            row, stages = run_live(case, system, args.seed)
        except evaluate.QuotaStop:
            print(f"\nThe API quota is used up (429). Saved logs: python demo.py --number {number} --saved")
            return
        print_live(system, row, stages)
    print(f"\nSaved logs for the same tweet: python demo.py --number {number} --saved")


if __name__ == "__main__":
    main()
