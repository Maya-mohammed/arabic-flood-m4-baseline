# Arabic Flood-Crisis Tweet Classification: Single-Agent vs Multi-Agent (CPCS683, Group 6)

**Team:** Maya Kroma - Ghaida Fakery - Rasha Ghilan

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Maya-mohammed/arabic-flood-m4-baseline/blob/main/M4_baseline_colab.ipynb)

We compare a **single self-reviewing agent** (baseline, Milestone 4) with a **three-agent star system** (a Relevance Agent and an Information-Type Agent, then a Judge; Milestone 6) for classifying Arabic flood-crisis tweets. Both use the same model, label definitions and three planned calls per tweet.

**Final report:** [`report/CPCS683_Group6_Final_Report.pdf`](report/CPCS683_Group6_Final_Report.pdf) · **Graded code commit:** `965c8b4`

**Main result (140 golden-set tweets, 3 seeds):**

| | Single agent | Multi-agent |
|---|---|---|
| Joint exact match | 56.43% ± 1.89 | 54.05% ± 0.41 |
| Tokens per tweet | 1,143.0 | 846.6 (26% fewer) |
| With 5 retrieved examples | 59.76% | 60.24% |

The difference (−2.38 points, 95% CI [−7.86, +3.10], McNemar p = 0.115) is not statistically significant: we found no evidence that the role split improves accuracy, while it used 26% fewer tokens.

**Milestone 5 (evaluation harness):** golden set, scoring code and the baseline scored across three seeds are described in [`m5/README.md`](m5/README.md).

**Milestone 6 (experimental condition and results):** the three-agent treatment, its runs on the golden set and on the team-written edge cases, and the comparison with the baseline are described in [`m6/README.md`](m6/README.md).

**After the instructor's feedback:** further analyses of the saved runs (trajectory measures for both systems, a stage ablation, pass@k, error categories and latency without retry waits), the retrieval experiment with its results and the second-model attempt are described in [`m7/README.md`](m7/README.md).

**Rebuild every result:** `bash reproduce.sh` runs the tests and regenerates every result table and the report's figures from the saved run files, with no API key.

**Final presentation (M8) demo:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Maya-mohammed/arabic-flood-m4-baseline/blob/main/M8_demo_colab.ipynb) runs one golden-set tweet (random, or a number from 1 to 140) through the single agent and then the multi-agent system, prints what each stage returned, and scores both with the same harness as the experiments. If the API fails, the same notebook shows that tweet from the saved run logs. From a terminal: `python demo.py --number 17` (live) or `python demo.py --number 17 --saved` (saved logs, no key needed).

## What the system does

For each tweet it predicts:

- **Relevance:** `Related` or `Not related`
- **Information Type:** `Affected individuals`, `Infrastructure and utilities damage`, `Donations and volunteering`, `Caution and advice`, `Sympathy and emotional support`, `Other useful information`, or `Not applicable`

One generalist agent makes **three sequential calls** to the same Gemini model:

1. Initial classification of both labels
2. Self-review of that classification
3. Final classification of both labels

Every prompt includes the closed label sets and a one-line definition of each label (`labels.py`). The M6 treatment imports the same file, so both systems see the same labels and definitions.

**Consistency rule (one way only):** if Relevance is `Not related`, Information Type must be `Not applicable`. The reverse is not required: `Related / Not applicable` is valid (452 tweets in the corpus have this pair).

**Model and settings:** `gemini-3.5-flash-lite` with its default settings and JSON output. We do not send `temperature`, because Gemini 3.5 models ignore it. The baseline uses no training, extra agents or retrieval (retrieval is a separate condition, described in [`m7/README.md`](m7/README.md)).

**Repairs and retries:** if a stage returns malformed JSON or a label outside the closed sets, or if the final pair breaks the consistency rule, the agent gets **one** repair request for that stage. Rate-limit errors (429) are retried after waiting 15, 30, 45 and 60 seconds; temporary server errors (5xx) are retried after a short wait. Each request is tried at most 5 times. All calls, repairs and attempts are counted and reported.

## Files

| File | Purpose |
|---|---|
| `baseline.py` | The single-agent baseline: three calls, validation, bounded repair, usage logging |
| `labels.py` | Closed label sets and label definitions (shared with the M6 treatment) |
| `app.py` | Gradio user interface: type a tweet or pick a test case |
| `M4_baseline_colab.ipynb` | Colab notebook that runs everything from start to finish |
| `prepare_data.py` | Cleans the original dataset and creates the development and reserved splits |
| `evaluate.py` | Runs the baseline (or, from M6, the treatment) on a labelled CSV and saves one result row per tweet |
| `edge_cases_labelled_m4.csv` | 11 team-written edge cases with reference labels |
| `M4_TEST_EVIDENCE.md` | Recorded M4 test results and limitations |
| `make_golden_set.py` | M5: draws the frozen golden set from the reserved split |
| `score_runs.py` | M5: scores saved runs per seed, with mean and standard deviation |
| `M5_evaluation_colab.ipynb` | M5: runs the tests and scoring in Colab |
| `m5/` | M5: golden set IDs, saved baseline runs, results and [`m5/README.md`](m5/README.md) |
| `treatment.py` | M6: the three-agent treatment (Relevance Agent, Information-Type Agent, Judge) |
| `compare_runs.py` | M6: compares baseline and treatment runs seed by seed |
| `M6_treatment_colab.ipynb` | M6: runs the checks, the treatment runs, the scoring, the comparison and the edge-case runs in Colab |
| `m6/` | M6: treatment runs, checks, results, edge-case runs and [`m6/README.md`](m6/README.md) |
| `extra_analysis.py` | After feedback: extra analyses of the saved runs (no API calls) |
| `m7/` | After feedback: results of `extra_analysis.py` and [`m7/README.md`](m7/README.md) |
| `retrieval.py` | After feedback: finds similar labelled development tweets (no API calls) |
| `baseline_retrieval.py`, `treatment_retrieval.py` | After feedback: the two systems with retrieved examples in their prompts |
| `evaluate_retrieval.py`, `M7_retrieval_colab.ipynb` | After feedback: runner and Colab notebook for the retrieval experiment |
| `evaluate_model.py`, `M7_second_model_colab.ipynb` | After feedback: the original systems with a second model, and its Colab notebook |
| `retrieval_analysis.py` | After feedback: Holm-adjusted tests and further analyses of the retrieval runs (no API calls) |
| `reproduce.sh` | Rebuilds every result table and the report's figures from the saved run files (no API key) |
| `make_figures.py`, `figures/` | Figures 2-4 of the final report and their data, computed from the saved run files |
| `demo.py`, `M8_demo_colab.ipynb` | Final presentation: live demo of one golden-set tweet through both systems, with a saved-log fallback |
| `tests/` | Offline unit tests (no API calls) |
| `requirements.txt` | Python packages |
| `.env.example`, `.gitignore` | Key template and files kept out of Git |

## Run in Google Colab (easiest)

1. Create a Gemini API key in Google AI Studio.
2. In Colab, open the key icon on the left (**Secrets**), add a secret named `GEMINI_API_KEY`, and turn on notebook access.
3. Click the **Open in Colab** badge above and run the cells in order.

The notebook downloads the code and the dataset, runs the unit tests, classifies one tweet, runs the test cases, and opens the interface.

## Run on your own computer

Use Python 3.10 or newer.

```bash
git clone https://github.com/Maya-mohammed/arabic-flood-m4-baseline.git
cd arabic-flood-m4-baseline
python -m pip install -r requirements.txt
```

Set your key as an environment variable. Never put the key in a file that goes to GitHub.

```bash
export GEMINI_API_KEY='YOUR_PRIVATE_KEY'        # macOS / Linux
$env:GEMINI_API_KEY='YOUR_PRIVATE_KEY'          # Windows PowerShell
```

Start the interface and open the link it prints:

```bash
python app.py
```

Set `GRADIO_SHARE=1` before starting it if you need a temporary public link. Anyone with that link uses your API key, so stop the app after the demo.

Run the offline unit tests (no key needed):

```bash
python -m pip install pytest
python -m pytest -q tests
```

## Dataset

We use the Arabic Twitter Corpus for Flood Detection (Alharbi & Lee, 2019): 4,037 human-labelled tweets from four 2018 floods (Jordan, Kuwait, Qurayyat, Al Lith). The repository does not state a licence, so **we do not redistribute the corpus**. Download it from the [authors' repository](https://github.com/alaa-a-a/Arabic-Twitter-corpus-for-flood-detection):

```bash
git clone --depth 1 https://github.com/alaa-a-a/Arabic-Twitter-corpus-for-flood-detection.git source_data
mkdir -p private_data && cp source_data/ArabicFloods.csv private_data/
python prepare_data.py --csv private_data/ArabicFloods.csv
```

`prepare_data.py` gives **4,028 clean rows**: 7 tweet IDs appear twice in the corpus, 2 of them with conflicting labels (both copies removed) and 5 with the same labels (one copy kept). It then makes a stratified split: **805 development** rows and **3,223 reserved** rows, with no shared IDs or identical tweet text. The reserved rows were not used in M4; the M5 evaluation set will be sampled from them and frozen before formal evaluation. All files go to `private_data/`, which Git ignores.

## Test cases

**Normal cases:** `private_data/normal_cases.csv` has 8 development tweets, one for each valid label pair, covering all four floods.

```bash
python evaluate.py --cases private_data/normal_cases.csv --out private_data/normal_results.csv --pause 15
```

**Edge cases:** `edge_cases_labelled_m4.csv` has 11 team-written tweets: English, Arabic dialects, mixed Arabic-English, Arabizi, rain without a flood, sarcasm, very short tweets, and confusing cases seen during development. One team member reviewed the reference labels before Gemini was run. They are not labels from the original corpus and were not double-annotated. A twelfth candidate (EDGE10) was dropped before testing because its label was unclear.

```bash
python evaluate.py --cases edge_cases_labelled_m4.csv --out private_data/edge_results.csv --pause 15
```

`--pause 15` waits 15 seconds between tweets so a free-tier key does not hit its per-minute request limit (each tweet needs three requests). `evaluate.py` keeps every case in the results. A request that fails (for example an API error) counts as an invalid pair and, if the case has a reference label, as a wrong answer. Results are saved after each case. The edge cases also appear as clickable examples in the interface.

## Recorded M4 results

Both runs were on 13 October 2026 with `gemini-3.5-flash-lite`, on the same 8 normal cases and 11 edge cases.

| Test | Run 1: earlier prompts (no label definitions) | Run 2: current code |
|---|---|---|
| 8 normal cases: valid pairs | 8/8 (100%) | 8/8 (100%) |
| 8 normal cases: both labels correct | 5/8 (62.5%) | 4/8 (50.0%) |
| 11 edge cases: valid pairs | 9/11 (81.8%) | 11/11 (100%) |
| 11 edge cases: both labels correct | 8/11 (72.7%) | 9/11 (81.8%) |
| Failed requests | 2 (503 errors) | 0 |
| Mean time per tweet | 57.17 s (normal), 243.18 s (9 completed edge cases) | 2.01 s (normal), 2.13 s (edge) |

**Run 2 errors.** Normal cases: a Not related tweet was labelled `Related / Not applicable`; Caution and advice and Donations and volunteering tweets were labelled `Other useful information`; an Other useful information tweet was labelled `Not applicable`. Edge cases: EDGE06 (prayer for rain) was labelled `Related / Sympathy and emotional support`, and EDGE09 (road closed for maintenance) was labelled `Related / Infrastructure and utilities damage`. Most errors are tweets wrongly marked `Related` or confusion with `Other useful information`; we will look at these in M5 on the larger development set rather than tune prompts on these few cases.

These are small selected tests. A difference of one tweet between the runs is not evidence that one version is better. Time per tweet dropped from minutes to about 2 seconds between the runs; we do not know how much of this came from Gemini service conditions and how much from the code changes. Run 2 used `--pause 15` between tweets, which is not counted in the time per tweet. Details are in [`M4_TEST_EVIDENCE.md`](M4_TEST_EVIDENCE.md).

## Scope and limitations (written for M4)

This section describes the M4 baseline at that milestone. The final limitations of the study are in the final report.

- M4 covers the single-agent baseline only. The multi-agent treatment and the comparison come in M6.
- The plan is three model calls per tweet. Repairs and retries can add requests, and we count and report them.
- Response time depends on the Gemini service. In Run 1, single tweets took from about 30 seconds to several minutes and two requests failed with 503 errors; in Run 2, every tweet took about 2 seconds. A free-tier key can also hit its per-minute limit (429), which the code now waits out.
- `classify_tweet` and `evaluate.py` accept a `seed`, but Google's documentation for this model does not confirm that the seed is applied. This will be checked before the three-seed runs in M5.
- The 99% valid-output target in our evaluation plan is a team goal. Run 2 returned valid pairs for all 19 test tweets, but that is too small a sample to show the target is met.
- USD cost is not calculated yet; token counts are recorded so it can be calculated from the official price list.
- This is a classification demo. It is not meant for real flood warnings.

## Data notes

Do not upload the corpus, the `private_data/` folder, or any API key to this repository.
