#!/usr/bin/env bash
# Rebuilds every result table and figure of the final report from the saved run files.
# No API key and no tweet text are needed. Run from the repository root: bash reproduce.sh
set -euo pipefail

P="--price-input 0.30 --price-output 2.50"
B="m5/runs/baseline/seed_42.csv m5/runs/baseline/seed_123.csv m5/runs/baseline/seed_2026.csv"
T="m6/runs/treatment/seed_42.csv m6/runs/treatment/seed_123.csv m6/runs/treatment/seed_2026.csv"
RB="m7/runs/retrieval/baseline/seed_42.csv m7/runs/retrieval/baseline/seed_123.csv m7/runs/retrieval/baseline/seed_2026.csv"
RT="m7/runs/retrieval/treatment/seed_42.csv m7/runs/retrieval/treatment/seed_123.csv m7/runs/retrieval/treatment/seed_2026.csv"
EB="m6/runs/edge_cases/baseline/seed_42.csv m6/runs/edge_cases/baseline/seed_123.csv m6/runs/edge_cases/baseline/seed_2026.csv"
ET="m6/runs/edge_cases/treatment/seed_42.csv m6/runs/edge_cases/treatment/seed_123.csv m6/runs/edge_cases/treatment/seed_2026.csv"

python -m pytest -q tests

# M5 and M6: each system, the comparison, paired statistics and the edge cases
python score_runs.py --condition baseline --runs $B --out m5/results/baseline $P
python score_runs.py --condition treatment --runs $T --out m6/results/treatment $P
python compare_runs.py --baseline $B --treatment $T --out m6/results/comparison $P
python compare_runs.py --baseline $B --treatment $T --out m6/results/feedback_item_1 $P
python compare_runs.py --golden m6/edge_case_ids.csv --baseline $EB --treatment $ET --out m6/results/edge_cases $P

# After feedback: stage ablation, pass@k, error categories, latency
python extra_analysis.py --baseline $B --treatment $T --out m7/results/extra_analysis

# Retrieval condition
python compare_runs.py --baseline $RB --treatment $RT --out m7/results/retrieval/comparison $P
python compare_runs.py --baseline $B --treatment $RB --out m7/results/retrieval/baseline_without_vs_with $P
python compare_runs.py --baseline $T --treatment $RT --out m7/results/retrieval/treatment_without_vs_with $P
python extra_analysis.py --baseline $RB --treatment $RT --out m7/results/retrieval/extra_analysis
python retrieval_analysis.py --out m7/results/retrieval/retrieval_analysis

# Figures 2-4 of the report
python make_figures.py

echo "Done. 'git status' shows any result file that differs from the committed one."
