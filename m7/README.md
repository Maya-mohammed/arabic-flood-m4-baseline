# M7: Analyses Added After the Instructor's Feedback

Retrieval experiment: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Maya-mohammed/arabic-flood-m4-baseline/blob/main/M7_retrieval_colab.ipynb)

Second model: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Maya-mohammed/arabic-flood-m4-baseline/blob/main/M7_second_model_colab.ipynb)

This folder holds the work we did after submitting M5 and M6, in response to the instructor's comments of 19 November 2026. The M5 and M6 folders and their tags (`m5`, `m6`) are kept as submitted.

Sections 1 to 5 were computed from the saved run files of the original comparison (140 golden-set tweets, seeds 42, 123 and 2026). No model calls were made, and no classifier, prompt, gold label or saved prediction was changed. Section 6 describes the retrieval experiment, its plan written before the runs and its results. Section 7 describes the second-model attempt.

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
| `retrieval/golden_set_examples.csv` | The five retrieved examples of every golden-set tweet (IDs, ranks, similarities, labels) |
| `runs/retrieval/{baseline,treatment}/seed_*.csv` | Retrieval run files, one row per tweet, with the example IDs used (no tweet text) |
| `results/retrieval/comparison/` | Treatment vs baseline, both with retrieval (`compare_runs.py`) |
| `results/retrieval/baseline_without_vs_with/`, `treatment_without_vs_with/` | Each system without vs with retrieval (`compare_runs.py`) |
| `results/retrieval/extra_analysis/` | Section 1 to 5 analyses of the retrieval runs (`extra_analysis.py`) |
| `results/retrieval/retrieval_analysis/` | Holm-adjusted tests, relevance errors, seed consistency, example labels, near copies (`retrieval_analysis.py`) |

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

## 6. Retrieval experiment

### Plan (written before the runs)

**Why.** The feedback (item 2) asks for a retrieval tool that returns similar labelled tweets from the development split, with the same tool for the generalist. It also asks (item 6) for a targeted fix for the largest error pattern. In the M6 failure analysis, most of the treatment's missed flood tweets mention the flood indirectly (school closures, postponed exams, a dam), and many Donations and volunteering errors are reports of official aid. Similar labelled tweets could show both systems how such tweets were labelled.

**Design.** Only the retrieved examples are added. Everything else is the same as in M4 to M6.

| Part | Choice |
|---|---|
| Example pool | The 805 development tweets only (`private_data/development.csv`). The golden set comes from the separate evaluation split |
| Similarity | TF-IDF on character 2- to 5-grams within word boundaries, cosine similarity, computed locally (`retrieval.py`); ties broken by tweet ID |
| Number of examples | k = 5 for every tweet |
| Baseline | All three calls see the five examples with both labels |
| Treatment | Same five examples. The Relevance Agent sees their relevance label, the Information-Type Agent their information type, the Judge both labels |
| Placement | Between the label rules and the tweet, in every prompt, including a repair prompt |
| Unchanged | Model, settings, seeds (42, 123, 2026), 140 golden-set tweets, three planned calls per tweet, prompts, retry and repair rules, validator, scoring code |
| Runs | Each seed runs both systems on the same account on the same day |

The new files are `retrieval.py`, `baseline_retrieval.py`, `treatment_retrieval.py`, `evaluate_retrieval.py` and `M7_retrieval_colab.ipynb`. `baseline.py`, `treatment.py` and `evaluate.py` are not changed. `tests/test_retrieval.py` checks that, without examples, both new systems send exactly the same prompts as the original systems, and that each agent sees only its own labels of the examples.

**Choice of k.** We chose k on the development set only. For each development tweet we retrieved its nearest development tweets (leaving the tweet out) and counted how often at least one had the same label pair: 53% for k = 1, 71% for k = 3, 79% for k = 5 and 85% for k = 8. We took k = 5 as a balance between this and prompt length. We did not look at golden-set accuracy to choose any setting.

**Overlap check.** No golden-set tweet shares an ID or exact text with a development tweet (`prepare_data.py` stops if they do). Some are close, probably retweets or reworded copies: the closest example has similarity of at least 0.95 for 3 golden-set tweets, 0.9 for 4 and 0.8 for 9. We keep them and will report these cases separately, so we can see whether any gain comes from near copies. `m7/retrieval/golden_set_examples.csv` lists the examples of every golden-set tweet (IDs, ranks, similarities and labels, no text).

**What we expect.** Before running, we expect retrieval to raise joint exact match in both systems, and to reduce the treatment's missed flood tweets (21 in the original runs), because the Relevance Agent will see similar tweets labelled Related. These are expectations, not results.

**What we will compare.** (1) Treatment with retrieval against baseline with retrieval, with the same paired analysis as item 1. (2) Each system with and without retrieval. The runs without retrieval are the original M5 and M6 runs, made on other days and accounts, so latency is not compared across them.

**Limits of this design.** Retrieval runs for every tweet; the agents do not decide when to look things up. The prompts become longer, so token use and estimated cost rise; we will report the measured counts. The one-round specialist debate (also in item 2) is not part of this experiment.

### Results (added after the runs)

The runs were made on Maya's account between 30 November and 5 December 2026, with the code frozen at commit f23101c. Because of the daily quota, the two systems of each seed ran on consecutive days. All 840 case runs returned a valid pair, with no failed requests and no repairs. Every run file records the five example IDs used for each tweet, and they match `m7/retrieval/golden_set_examples.csv`.

Commands (no API key needed):

```bash
python compare_runs.py --baseline m7/runs/retrieval/baseline/seed_{42,123,2026}.csv --treatment m7/runs/retrieval/treatment/seed_{42,123,2026}.csv --out m7/results/retrieval/comparison --price-input 0.30 --price-output 2.50
python compare_runs.py --baseline m5/runs/baseline/seed_{42,123,2026}.csv --treatment m7/runs/retrieval/baseline/seed_{42,123,2026}.csv --out m7/results/retrieval/baseline_without_vs_with --price-input 0.30 --price-output 2.50
python compare_runs.py --baseline m6/runs/treatment/seed_{42,123,2026}.csv --treatment m7/runs/retrieval/treatment/seed_{42,123,2026}.csv --out m7/results/retrieval/treatment_without_vs_with --price-input 0.30 --price-output 2.50
python extra_analysis.py --baseline m7/runs/retrieval/baseline/seed_{42,123,2026}.csv --treatment m7/runs/retrieval/treatment/seed_{42,123,2026}.csv --out m7/results/retrieval/extra_analysis
python retrieval_analysis.py --out m7/results/retrieval/retrieval_analysis
```

In the two "without vs with" folders, the column labelled baseline is the system without retrieval and the column labelled treatment is the same system with retrieval.

**Main results** (mean ± sample SD across seeds):

| Metric | Baseline, no retrieval | Treatment, no retrieval | Baseline + retrieval | Treatment + retrieval |
|---|---:|---:|---:|---:|
| Joint exact match | 56.43% ± 1.89 | 54.05% ± 0.41 | 59.76% ± 0.82 | 60.24% ± 0.41 |
| Relevance macro-F1 | 80.13% ± 1.44 | 80.05% ± 3.19 | 68.72% ± 1.98 | 72.98% ± 0.66 |
| Information Type macro-F1 | 57.89% ± 2.08 | 53.86% ± 0.83 | 63.58% ± 0.83 | 63.03% ± 0.48 |
| Total tokens per case | 1,143.0 | 846.6 | 2,465.1 | 2,081.9 |
| Estimated cost per case (USD) | 0.000456 | 0.000329 | 0.000853 | 0.000700 |
| Tweets whose final pair changed across seeds | 23 | 13 | 6 | 10 |

**Paired tests** (`retrieval_analysis/holm.csv`; the tweet is the unit, as in item 1; Holm adjustment over the four paired McNemar tests):

| Comparison | Difference (points) | 95% bootstrap CI | Only first right / only second right | McNemar p | Holm-adjusted p |
|---|---:|---|---:|---:|---:|
| Original: treatment vs baseline | -2.38 | [-7.86, +3.10] | 14 / 6 | 0.115 | 0.461 |
| With retrieval: treatment vs baseline | +0.48 | [-3.81, +4.52] | 5 / 5 | 1.000 | 1.000 |
| Baseline: with vs without retrieval | +3.33 | [-4.52, +11.19] | 17 / 18 | 1.000 | 1.000 |
| Treatment: with vs without retrieval | +6.19 | [-1.19, +13.57] | 11 / 20 | 0.150 | 0.461 |

Every interval includes zero and no test is significant, so we do not claim that retrieval improved either system or that one system beats the other with retrieval.

**Against the expectations written before the runs.** Joint exact match rose in both systems, as expected, but the changes are not significant. The treatment's missed flood tweets fell from 21 to 13 case runs (9 to 5 distinct tweets): retrieval fixed 17 of the original misses and caused 9 new ones (`retrieval_analysis/relevance_errors.csv`).

**What we did not expect: more false flood alarms.** Not related tweets labelled Related rose from 23 to 34 case runs for the baseline and from 15 to 27 for the treatment, which is why Relevance macro-F1 fell in both systems. The likely reason is in the examples themselves: for the 16 Not related golden-set tweets, 81% of the retrieved examples are Related, and 15 of the 16 got at least three Related examples (`retrieval_analysis/example_relevance.csv`). Not related tweets often share words with flood tweets, so their nearest neighbours are mostly flood tweets. This explanation fits the data but was not tested separately.

**Error categories with retrieval** (420 case runs per system; `extra_analysis/error_categories.csv`):

| Category | Baseline + retrieval | Treatment + retrieval | (without: baseline / treatment) |
|---|---:|---:|---|
| E2 False flood alarm | 34 | 27 | 23 / 15 |
| E3 Missed flood tweet | 4 | 13 | 5 / 21 |
| E4 Other useful information overuse | 25 | 17 | 91 / 47 |
| E5 Type to Not applicable | 36 | 32 | 19 / 40 |
| E6 Not applicable to type | 3 | 5 | 6 / 3 |
| E7 Wrong specific type | 67 | 73 | 39 / 67 |
| **Total wrong** | **169** | **167** | 183 / 193 |

Retrieval mostly removed the baseline's overuse of Other useful information (91 to 25), while confusions between specific types grew (39 to 67).

**Stages with retrieval** (`extra_analysis/final_stage_changes.csv`, `stage_ablation.csv`). The baseline's self-review raised joint exact match from 55.95% to 59.76%, and its final call changed nothing further on average. Its last two calls changed 13.33% of pairs (5.00% helpful, 1.19% harmful). The Judge changed 3.10% of pairs (1.43% helpful, 0% harmful) and raised the specialist pair from 58.81% to 60.24%; the relevance-first rule gives the same score as the Judge, and the type-first rule 59.52%.

**Near copies** (`retrieval_analysis/near_copies.csv`). On the 9 tweets whose closest example has similarity of at least 0.8, both systems went from 81.48% to 88.89%; on the other 131 tweets the baseline went from 54.71% to 57.76% and the treatment from 52.16% to 58.27%. So the gains do not come only from near copies.

**Cost and latency.** Retrieval more than doubled the tokens per tweet (baseline +116%, treatment +146%), because each prompt carries five example tweets. With retrieval the treatment still used 15.5% fewer tokens than the baseline. Latency is not compared: the runs were on different days, and on 3 to 5 December many requests needed retries on a busy service (`extra_analysis/latency.csv`).

## 7. Second model: tried and stopped

**Why.** The feedback (item 4) and the report template ask whether the result holds with another LLM. All M5 and M6 runs used `gemini-3.5-flash-lite`.

**Which model.** On our free-tier project, the larger Gemini Flash models allow 20 requests per day, and the Pro models are not available. Running both systems on the golden set with three seeds needs 2,520 planned requests (840 per seed), so we cannot use them. For the same reason, we cannot test a larger Judge with a Gemini Flash model (420 requests at 20 per day). We first tried the two Gemma 4 models that the same API serves with a limit of 14,400 requests per day (`gemma-4-31b-it` and `gemma-4-26b-a4b-it`). Neither passed the compatibility check below: most requests returned `503 UNAVAILABLE` ("This model is currently experiencing high demand"), on two attempts for the 31B model and one for the 26B model, and once the 26B Judge returned JSON with extra keys after its repair attempt. We therefore use Gemini 3.1 Flash Lite, which has its own limit of 500 requests per day, separate from the model of our main runs. It is an older model of the same family and provider, so it is a weaker test of whether the result holds for other models than a different family would be; we report this as a limitation.

**Design.** We run the ORIGINAL baseline and treatment (no retrieval) with the second model, with the same prompts, settings, seeds, 140 golden-set tweets, retry and repair rules, validator and scoring. Only the model name changes (`evaluate_model.py`). `tests/test_evaluate_model.py` checks that every call uses the given model with the same settings and prompts.

**Compatibility check first.** Before the full run, both systems classify 5 development tweets twice with seed 42 (60 calls). We run the full comparison only if every output is a valid pair and the two runs give the same answers. If the check fails, we will report why and not run this model.

**Outcome.** Gemini 3.1 Flash Lite did not pass the check either. On 2 December most requests returned 503 errors. On 3 December the check was run again; requests succeeded only after 35 to 85 s of retries, and two cases kept the failures of the day before. At that rate a full run (2,520 calls) could not finish before the deadline, so we stopped and did not run the second-model comparison. The check files are kept in our Google Drive as evidence, and `evaluate_model.py` and `M7_second_model_colab.ipynb` remain for a future run. Whether the result holds for other models is reported as a limitation.
