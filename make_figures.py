"""Figures 2-4 of the final report, computed from the saved run files (no API calls).

Writes, into figures/:
  per_gold_pair.png / .csv   joint exact match by gold pair, mean and SD over seeds
  tokens_vs_accuracy.png / .csv   one point per system and seed
  stages.png / .csv          joint exact match of each saved intermediate pair

Run: python make_figures.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from extra_analysis import final_correct, load_runs, mean_sd, stage_correct  # noqa: E402
from score_runs import load_golden  # noqa: E402

SEEDS = (42, 123, 2026)
BASELINE = [f"m5/runs/baseline/seed_{s}.csv" for s in SEEDS]
TREATMENT = [f"m6/runs/treatment/seed_{s}.csv" for s in SEEDS]
SYSTEMS = {"Single agent": "#4C72B0", "Multi-agent": "#DD8452"}
GROUPS = [  # (label, gold relevance, gold information type)
    ("NR", "Not related", "Not applicable"),
    ("AI", "Related", "Affected individuals"),
    ("INF", "Related", "Infrastructure and utilities damage"),
    ("DON", "Related", "Donations and volunteering"),
    ("CAU", "Related", "Caution and advice"),
    ("SYM", "Related", "Sympathy and emotional support"),
    ("OUI", "Related", "Other useful information"),
    ("R/NA", "Related", "Not applicable"),
]

plt.rcParams.update({"font.family": "serif", "font.size": 11, "axes.grid": True,
                     "grid.color": "#dddddd", "axes.axisbelow": True,
                     "svg.hashsalt": "fixed"})


def per_gold_pair(runs: dict[str, dict[int, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for system, by_seed in runs.items():
        for label, rel, info in GROUPS + [("All", None, None)]:
            accs = []
            for run in by_seed.values():
                mask = (pd.Series(True, index=run.index) if rel is None else
                        (run["gold_relevance"] == rel) & (run["gold_information_type"] == info))
                accs.append(100 * final_correct(run)[mask].mean())
            m, sd = mean_sd(accs)
            rows.append({"system": system, "group": label, "n": int(mask.sum()),
                         "mean": round(m, 2), "sd": round(sd, 2)})
    return pd.DataFrame(rows)


def tokens_vs_accuracy(runs) -> pd.DataFrame:
    rows = []
    for system, by_seed in runs.items():
        for seed, run in by_seed.items():
            rows.append({"system": system, "seed": seed,
                         "joint_exact_match": round(100 * final_correct(run).mean(), 2),
                         "total_tokens_per_case": round(pd.to_numeric(run["total_tokens"]).mean(), 1)})
    return pd.DataFrame(rows)


def stages(runs) -> pd.DataFrame:
    plan = {"Single agent": [("First pair", "initial"), ("Second call", "review"), ("Final", None)],
            "Multi-agent": [("First pair", "initial"), ("Final", None)]}
    rows = []
    for system, steps in plan.items():
        for stage, prefix in steps:
            accs = [100 * (final_correct(run) if prefix is None else stage_correct(run, prefix)).mean()
                    for run in runs[system].values()]
            m, sd = mean_sd(accs)
            rows.append({"system": system, "stage": stage, "mean": round(m, 2), "sd": round(sd, 2)})
    return pd.DataFrame(rows)


def plot_groups(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.1))
    labels = [g[0] for g in GROUPS] + ["All"]
    width = 0.38
    for i, (system, color) in enumerate(SYSTEMS.items()):
        d = df[df.system == system].set_index("group").loc[labels]
        x = [j + (i - 0.5) * width for j in range(len(labels))]
        ax.bar(x, d["mean"], width, yerr=d["sd"], capsize=3, color=color, label=system)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Joint exact match (%)")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300, metadata={"Software": None})
    plt.close(fig)


def plot_tokens(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 2.6))
    for (system, color), marker in zip(SYSTEMS.items(), ("o", "s")):
        d = df[df.system == system]
        ax.scatter(d["total_tokens_per_case"], d["joint_exact_match"], s=60, color=color,
                   marker=marker, label=f"{system} (3 seeds)")
    ax.set_xlim(800, 1200)
    ax.set_ylim(52, 59)
    ax.set_xlabel("Total tokens per case")
    ax.set_ylabel("Joint exact match (%)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=300, metadata={"Software": None})
    plt.close(fig)


def plot_stages(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 2.6))
    position = {"First pair": 0, "Second call": 1, "Final": 2}
    names = {"Single agent": "Single agent (initial, review, final)",
             "Multi-agent": "Multi-agent (specialists, Judge)"}
    for (system, color), marker in zip(SYSTEMS.items(), ("o", "s")):
        d = df[df.system == system]
        ax.errorbar([position[s] for s in d["stage"]], d["mean"], yerr=d["sd"], color=color,
                    marker=marker, markersize=8, capsize=4, linewidth=2, label=names[system])
    ax.set_xticks(list(position.values()), list(position))
    ax.set_xlim(-0.2, 2.2)
    ax.set_ylim(46, 60)
    ax.set_xlabel("Pipeline stage")
    ax.set_ylabel("Joint exact match (%)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=300, metadata={"Software": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--golden", default="m5/golden_set_ids.csv")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()
    golden = load_golden(args.golden)
    runs = {"Single agent": load_runs(BASELINE, golden),
            "Multi-agent": load_runs(TREATMENT, golden)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, table, plot in (("per_gold_pair", per_gold_pair(runs), plot_groups),
                              ("tokens_vs_accuracy", tokens_vs_accuracy(runs), plot_tokens),
                              ("stages", stages(runs), plot_stages)):
        table.to_csv(out / f"{name}.csv", index=False)
        plot(table, out / f"{name}.png")
        print(f"Wrote {out / name}.png and .csv")


if __name__ == "__main__":
    main()
