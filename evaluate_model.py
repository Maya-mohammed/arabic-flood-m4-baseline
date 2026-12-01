"""Run the ORIGINAL baseline or treatment with another model and save one row per case.

Everything is the same as evaluate.py (its run_case, save and resume logic are
reused): the same prompts, label definitions, settings (JSON output and the
seed), retry and repair rules, validator and output columns. The only change
is the model name passed to baseline.classify_tweet or treatment.classify_tweet,
and the model column of each row records it.

Example:
    python evaluate_model.py --model MODEL_ID --system treatment \
        --cases private_data/golden_set.csv --out RUNS/treatment/seed_42.csv \
        --seed 42 --pause 6 --resume
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import evaluate


def run_case(idx: int, case: dict[str, str], seed: int | None, system: str, model: str) -> dict:
    original = evaluate.classifier_for
    classify = original(system)
    evaluate.classifier_for = lambda _system: (lambda text, seed=None: classify(text, seed=seed, model=model))
    try:
        row = evaluate.run_case(idx, case, seed, system)  # reused unchanged
    finally:
        evaluate.classifier_for = original
    row["model"] = model
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Model ID, for example as listed by the API")
    ap.add_argument("--system", choices=evaluate.SYSTEMS, required=True)
    ap.add_argument("--cases", required=True, help="CSV of labelled cases")
    ap.add_argument("--out", required=True, help="Where to save the results CSV")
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

    out = Path(args.out)
    rows = evaluate.load_saved(out) if args.resume and out.exists() else []
    if rows and any(r["model"] != args.model for r in rows):
        raise SystemExit(f"{out} holds rows from another model; use a new --out file")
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
            row = run_case(idx, case, args.seed, args.system, args.model)
        except evaluate.QuotaStop as exc:
            print(f"\nStopped at case {idx}/{len(cases)}: the API quota is used up ({exc}).")
            print(f"{len(rows)} cases are saved in {out}. Run the same command with --resume to continue.")
            sys.exit(2)
        rows.append(row)
        evaluate.save(rows, out)
        status = (f"FAILED ({row['error'][:120]})" if row["error"] else
                  f"{row['pred_relevance']} / {row['pred_information_type']}; "
                  f"match={row['exact_match']}; {row['latency_seconds']}s")
        print(f"[{idx}/{len(cases)}] {row['case_id']}: {status}")
    print(evaluate.summary(rows))
    print("Results saved to", out)


if __name__ == "__main__":
    main()
