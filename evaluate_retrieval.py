"""Run the baseline or the treatment WITH retrieved examples and save one row per case.

Same runner rules as evaluate.py (its run_case is reused): every case stays in
the denominator, results are saved after every case, and a run that hits the
daily quota stops and continues with --resume. For each case, the five most
similar development tweets are retrieved (retrieval.py) and passed to
baseline_retrieval.py or treatment_retrieval.py.

The output has the same columns as evaluate.py, so score_runs.py,
compare_runs.py and extra_analysis.py can score it, plus two columns:
retrieval (the method) and example_ids (the IDs of the examples used).

Example:
    python evaluate_retrieval.py --system treatment \
        --cases private_data/golden_set.csv --out RUNS/treatment/seed_42.csv \
        --seed 42 --pause 10 --resume
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import baseline_retrieval
import evaluate
import treatment_retrieval
from retrieval import DEVELOPMENT, K, METHOD, Retriever, case_text

FIELDS = evaluate.FIELDS + ["retrieval", "example_ids"]
CLASSIFIERS = {"baseline": baseline_retrieval.classify_tweet,
               "treatment": treatment_retrieval.classify_tweet}


def run_case(idx: int, case: dict[str, str], seed: int | None, system: str,
             retriever: Retriever, k: int = K) -> dict:
    case_id = evaluate.case_id_of(idx, case)
    examples = retriever.search(case_text(case), k, exclude_id=case_id)

    def classify(text, seed=None):
        return CLASSIFIERS[system](text, seed=seed, examples=examples)

    original = evaluate.classifier_for
    evaluate.classifier_for = lambda _system: classify  # reuse evaluate.run_case unchanged
    try:
        row = evaluate.run_case(idx, case, seed, system)
    finally:
        evaluate.classifier_for = original
    row["retrieval"] = METHOD
    row["example_ids"] = " ".join(ex.id for ex in examples)
    return row


def save(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def load_saved(path: Path) -> list[dict]:
    rows = []
    for row in evaluate.read_cases(str(path)):
        for key in ("exact_match", "valid_final_pair"):
            if row.get(key) in ("True", "False"):
                row[key] = row[key] == "True"
        rows.append({k: row.get(k, "") for k in FIELDS})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", required=True, help="CSV of labelled cases")
    ap.add_argument("--out", required=True, help="Where to save the results CSV")
    ap.add_argument("--system", choices=sorted(CLASSIFIERS), required=True)
    ap.add_argument("--development", default=DEVELOPMENT, help="Pool of labelled examples")
    ap.add_argument("--limit", type=int, default=0, help="Run only the first N cases (0 = all)")
    ap.add_argument("--seed", type=int, default=None, help="Seed sent to the model")
    ap.add_argument("--pause", type=float, default=0, help="Seconds to wait between tweets")
    ap.add_argument("--resume", action="store_true",
                    help="Keep the cases already saved in --out and run only the rest")
    args = ap.parse_args()

    cases = evaluate.read_cases(args.cases)
    if args.limit:
        cases = cases[:args.limit]
    if not cases:
        raise ValueError("No cases found")
    retriever = Retriever.from_csv(args.development)

    out = Path(args.out)
    rows: list[dict] = load_saved(out) if args.resume and out.exists() else []
    done = {r["case_id"] for r in rows}
    if done:
        print(f"Resuming: {len(done)} cases already saved in {out}")
    first = True
    for idx, case in enumerate(cases, start=1):
        if evaluate.case_id_of(idx, case) in done:
            continue
        if not first and args.pause:
            time.sleep(args.pause)
        first = False
        try:
            row = run_case(idx, case, args.seed, args.system, retriever)
        except evaluate.QuotaStop as exc:
            print(f"\nStopped at case {idx}/{len(cases)}: the API quota is used up ({exc}).")
            print(f"{len(rows)} cases are saved in {out}. Run the same command with --resume to continue.")
            sys.exit(2)
        rows.append(row)
        save(rows, out)
        status = (f"FAILED ({row['error'].split(':')[0]})" if row["error"] else
                  f"{row['pred_relevance']} / {row['pred_information_type']}; "
                  f"match={row['exact_match']}; {row['latency_seconds']}s")
        print(f"[{idx}/{len(cases)}] {row['case_id']}: {status}")
    print(evaluate.summary(rows))
    print("Results saved to", out)


if __name__ == "__main__":
    main()
