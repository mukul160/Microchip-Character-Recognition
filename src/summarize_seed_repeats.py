"""Build the seed-repeat tables of the Task 7-1 sensitivity study.

Inputs (all in results/task7_cnn/):
    experiments/<name>.json        seed 42 (sensitivity study)
    experiments/<name>_s1.json     seed 1  (run_cnn_experiments.py --only <name> --seed 1)
    experiments/<name>_s2.json     seed 2  (same with --seed 2)
    final/seed_1.json, seed_2.json baseline repeats (train_cnn.py, same configuration as 'base')
Outputs:
    seed_repeats.csv               one row per configuration and seed
    seed_repeats_summary.csv       mean / sample std per configuration

Usage (repo root): python src/summarize_seed_repeats.py
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "task7_cnn"
CONFIGS = ["base", "A_gap", "P_stretch", "P_nocrop", "P_aug", "P_size16", "P_binarize"]


def row(config, seed, d):
    return dict(config=config, seed=seed, best_val_acc=round(d["best_val_acc"], 4),
                test_acc=round(d["test_acc"], 4), chip_pred=d["chip_pred"], chip_correct=d["chip_correct"])


def main():
    rows = []
    for c in CONFIGS:
        rows.append(row(c, 42, json.loads((RES / "experiments" / f"{c}.json").read_text())))
        for s in (1, 2):
            f = (RES / "final" / f"seed_{s}.json") if c == "base" else (RES / "experiments" / f"{c}_s{s}.json")
            rows.append(row(c, s, json.loads(f.read_text())))
    rep = pd.DataFrame(rows)
    rep.to_csv(RES / "seed_repeats.csv", index=False)
    summ = rep.groupby("config", sort=False).agg(
        val_mean=("best_val_acc", "mean"), test_mean=("test_acc", "mean"),
        test_sd=("test_acc", "std"), chip_mean=("chip_correct", "mean")).round(4)
    summ.to_csv(RES / "seed_repeats_summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    main()
