# M7: Analyses Added After the Instructor's Feedback

This folder holds the work we did after submitting M5 and M6, in response to the instructor's comments of 19 November 2026. The M5 and M6 folders and their tags (`m5`, `m6`) are kept as submitted.

Everything in this file was computed from the saved run files of the original comparison (140 golden-set tweets, seeds 42, 123 and 2026). No model calls were made, and no classifier, prompt, gold label or saved prediction was changed.

The paired statistical test (feedback item 1) was added earlier and is described in [`m6/README.md`](../m6/README.md#paired-statistical-analysis), with its output in [`m6/results/feedback_item_1/`](../m6/results/feedback_item_1/).

## How to run

No API key is needed:

```bash
python -m pytest -q tests
python extra_analysis.py \
    --baseline m5/runs/baseline/seed_42.csv m5/runs/baseline/seed_123.csv m5/runs/baseline/seed_2026.csv \
    --treatment m6/runs/treatment/seed_42.csv m6/runs/treatment/seed_123.csv m6/runs/treatment/seed_2026.csv \
    --out m7/results/extra_analysis
```

`extra_analysis.py` loads the runs with the same functions as `score_runs.py`, so it stops if a run does not cover exactly the 140 golden-set cases with the same gold labels. As in `score_runs.py`, a failed request or an invalid pair counts as wrong. The script gives the same output on every run. `tests/test_extra_analysis.py` checks each analysis on small hand-made runs.

## Files

| File | Content |
|---|---|
| `results/extra_analysis/final_stage_changes.csv` | How often the last stage changed the first complete output, per seed |
| `results/extra_analysis/stage_ablation.csv` | Joint exact match of the intermediate pairs and of the specialist pair without the Judge |
| `results/extra_analysis/pass_at_k.csv` | pass@k and pass^k for k = 1, 2, 3 |
| `results/extra_analysis/error_categories.csv` | Wrong final pairs per error category, system and seed |
| `results/extra_analysis/error_origin.csv` | Whether each error was already in the first complete output |
| `results/extra_analysis/error_example_ids.csv` | Case IDs per error category for seed 42 (IDs only, no tweet text) |
| `results/extra_analysis/known_patterns.csv` | The two error patterns named in the feedback |
| `results/extra_analysis/latency.csv` | Latency per seed, with and without the cases that needed API retries |

## 1. Last-stage changes as the trajectory metric (feedback item 3)

In M5 our trajectory metric was the first-output consistency violation rate. It was 0% in every baseline run, so it could not show differences between seeds or systems. We now report how often the last stage of each system changed the first complete output, and whether the change fixed or broke the pair. For the treatment, the first complete output is the specialist pair and the last stage is the Judge, so these are the Judge override measures from M6. For the baseline, the first complete output is the initial call and the last stages are the self-review and final calls.

This tells us whether the stage that has the final say fixes earlier mistakes or creates new ones.

Shares of all 140 cases, mean ± sample SD across seeds:

| Measure | Baseline (self-review + final) | Treatment (Judge) |
|---|---|---|
| Pair changed | 27.38% ± 8.58 | 5.71% ± 0.71 |
| Wrong pair fixed (helpful) | 9.52% ± 3.22 | 1.90% ± 0.82 |
| Right pair broken (harmful) | 5.95% ± 3.60 | 0.71% ± 0.00 |
| Wrong pair changed to another wrong pair | 11.90% ± 1.80 | 3.10% ± 0.41 |
| Net gain (helpful minus harmful) | 3.57 points | 1.19 points |

Over the three seeds, the baseline's last stages changed 115 of 420 pairs (40 fixed, 25 broken), and the Judge changed 24 (8 fixed, 3 broken). The baseline's last stages changed far more pairs and gained more on balance, but they also broke more correct pairs.

## 2. Stage ablation from saved intermediate outputs (feedback item 4, first part)

The run files keep the first complete output of both systems and the self-review output of the baseline. This lets us score some variants without new runs. We defined the two rules that replace the Judge after seeing the M6 results, so these are post-hoc analyses of the same runs; we made no new runs for them. We report both rules.

- **Relevance-first rule:** keep the Relevance Agent's label; if it is Not related, the type becomes Not applicable.
- **Type-first rule:** keep the Information-Type Agent's label; if it is a type other than Not applicable, relevance becomes Related.

Joint exact match, mean ± sample SD across seeds:

| System | Variant | Joint exact match | Difference from full system (points) |
|---|---|---|---|
| Baseline | Initial call only (first of three calls) | 52.86% ± 2.58 | -3.57 |
| Baseline | After self-review (second of three calls) | 55.24% ± 1.09 | -1.19 |
| Baseline | Full baseline (final call) | 56.43% ± 1.89 | 0 |
| Treatment | Specialist pair, no Judge (rule violations count as wrong) | 52.86% ± 0.71 | -1.19 |
| Treatment | Specialists + relevance-first rule instead of the Judge | 53.57% ± 0.71 | -0.48 |
| Treatment | Specialists + type-first rule instead of the Judge | 55.24% ± 0.41 | +1.19 |
| Treatment | Full treatment (Judge) | 54.05% ± 0.41 | 0 |

The first baseline call uses the same prompt and seed as a one-call version of the baseline would, because it does not depend on the later calls; we did not run a separate one-call system. The token counts in the run files are per case, not per stage, so we cannot give the token cost of each variant.

The type-first rule scored 1.19 points above the Judge. This matches the M6 failure analysis: when the specialists disagreed, the Judge mostly kept the Relevance Agent's Not related, while the Information-Type Agent was more often right about relevance. The difference is small, comes from rules defined after seeing the results, and was not tested for significance, so we do not claim that a fixed rule is better than the Judge.

The other parts of feedback item 4 (removing one specialist, a second LLM, a larger Judge) need new runs and are not covered here.

## 3. pass@k and pass^k

For each case we count the seeds in which the final pair was correct (c of n = 3) and average over the 140 cases. pass@k is the chance that at least one of k runs is correct; pass^k is the chance that all k runs are correct.

| k | Baseline pass@k | Baseline pass^k | Treatment pass@k | Treatment pass^k |
|---|---:|---:|---:|---:|
| 1 | 56.43% | 56.43% | 54.05% | 54.05% |
| 2 | 59.76% | 53.10% | 55.00% | 53.10% |
| 3 | 60.00% | 50.00% | 55.71% | 52.86% |

The baseline got 84 of the 140 tweets right in at least one seed and 70 in all three seeds. The treatment got 78 right in at least one seed and 74 in all three. The treatment's pass@3 and pass^3 are closer together, which matches its smaller spread across seeds.

## 4. Error categories (feedback item 6)

Each wrong final pair is placed in exactly one category, assigned by rule from the gold and predicted labels (not by hand):

| Category | Definition |
|---|---|
| E1 Invalid output | No valid final pair (failed request, label outside the closed sets, or rule violation) |
| E2 False flood alarm | Gold Not related, predicted Related |
| E3 Missed flood tweet | Gold Related, predicted Not related |
| E4 Other useful information overuse | Relevance correct; gold is one of the five specific types; predicted Other useful information |
| E5 Type to Not applicable | Relevance correct; gold is a specific type or Other useful information; predicted Not applicable |
| E6 Not applicable to type | Gold Related with Not applicable; predicted Related with an information type |
| E7 Wrong specific type | Relevance correct; gold and prediction are two different types, the prediction not Other useful information or Not applicable |

Counts over the three seeds (420 case runs per system):

| Category | Baseline | Treatment |
|---|---:|---:|
| E1 Invalid output | 0 | 0 |
| E2 False flood alarm | 23 | 15 |
| E3 Missed flood tweet | 5 | 21 |
| E4 Other useful information overuse | 91 | 47 |
| E5 Type to Not applicable | 19 | 40 |
| E6 Not applicable to type | 6 | 3 |
| E7 Wrong specific type | 39 | 67 |
| **Total wrong** | **183** | **193** |

**The two patterns named in the feedback.** Not related tweets labelled Related fell from 23 (baseline) to 15 (treatment). Wrong Other useful information predictions fell from 100 to 48. Of these, 91 (baseline) and 47 (treatment) are E4; the baseline's other 9 are 6 E6 cases and 3 false alarms (E2), and the treatment's other one is a false alarm. Both patterns shrank in the treatment, but other errors grew: missed flood tweets (5 to 21), specific types labelled Not applicable (19 to 40) and confusions between specific types (39 to 67).

**Where the errors start** (`error_origin.csv`). Of the treatment's 193 wrong final pairs, 190 were already wrong in the specialist pair; the Judge introduced 3. All 21 missed flood tweets started with the Relevance Agent labelling them Not related, and all 15 false alarms started with it labelling them Related. Of the baseline's 183 wrong final pairs, 158 were already wrong after the initial call, and the self-review and final calls introduced 25.

`error_example_ids.csv` lists the case IDs of each category for seed 42. The tweet text is not in this repository; it can be looked up from the corpus with these IDs.

## 5. Latency without retry waits

End-to-end latency includes waits after rate-limit errors, because the code retries inside a case. Cases with a retry are those with more API attempts than successful model calls. Median latency per seed, in seconds:

| Seed | Baseline, all cases | Baseline, no retries | Treatment, all cases | Treatment, no retries |
|---|---:|---:|---:|---:|
| 42 | 39.39 | 39.39 (2 cases removed) | 1.96 | 1.96 (0 removed) |
| 123 | 1.73 | 1.72 (5 removed) | 2.19 | 2.15 (10 removed) |
| 2026 | 1.70 | 1.67 (6 removed) | 2.00 | 1.94 (13 removed) |

Removing these cases lowers the treatment's mean for seed 123 from 5.61 s to 3.47 s and for seed 2026 from 4.45 s to 2.08 s (all values in `latency.csv`). The baseline's seed 42 latency stays near 39 s without retries, so the slow service that day was not caused by rate limits. The two systems still ran on different days, so we do not compare their latency directly.
