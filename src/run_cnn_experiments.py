"""Task 7-1 sensitivity study: preprocessing and hyperparameters of the CNN.

Variants of the baseline (DEFAULT_CONFIG in task7_cnn.py): 24 change ONE setting and keep
everything else fixed; two (P_nocrop_stretch, P_aug_stroke) combine two changes.
Without the bounding-box crop the margin is also 0 (see char_preprocess.normalize_char).

Selection rule: configurations are compared on the VALIDATION set (10% of
train). Test accuracy and the chip characters are recorded for every run but
are not used to choose the final configuration.

Usage (from the repo root, me5411 environment):
    python src/run_cnn_experiments.py                 # all experiments (~1 h on CPU)
    python src/run_cnn_experiments.py --only base P_stretch
    python src/run_cnn_experiments.py --list
    python src/run_cnn_experiments.py --only A_gap P_stretch P_nocrop P_aug P_size16 P_binarize --seed 1
                                                  # seed repeats -> experiments/<name>_s1.json
    python src/summarize_seed_repeats.py         # -> seed_repeats.csv (baseline repeats = final/seed_1, seed_2)
Outputs:
    results/task7_cnn/experiments/<name>.json         one record per run
    results/task7_cnn/sensitivity_summary.csv         one row per run
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task7_cnn import DEFAULT_CONFIG, REPO_ROOT, get_device, run_experiment  # noqa: E402

# (name, group, factor, value shown in tables, config overrides)
EXPERIMENTS = [
    ("base",             "baseline",       "-",              "baseline",       {}),
    # --- model head
    ("A_gap",            "architecture",   "head",           "global avg pool", {"head": "gap"}),
    ("H_ch_small",       "architecture",   "channels",       "16-32-64",       {"channels": (16, 32, 64)}),
    ("H_ch_large",       "architecture",   "channels",       "64-128-256",     {"channels": (64, 128, 256)}),
    ("H_ch2blocks",      "architecture",   "conv blocks",    "2 (32-64)",      {"channels": (32, 64)}),
    ("H_ch4blocks",      "architecture",   "conv blocks",    "4 (32-...-256)", {"channels": (32, 64, 128, 256)}),
    # --- preprocessing
    ("P_size16",         "preprocessing",  "input size",     "16",             {"out_size": 16}),
    ("P_size48",         "preprocessing",  "input size",     "48",             {"out_size": 48}),
    ("P_size64",         "preprocessing",  "input size",     "64",             {"out_size": 64}),
    ("P_stretch",        "preprocessing",  "squaring",       "stretch",        {"keep_aspect": False}),
    ("P_nocrop",         "preprocessing",  "bbox crop",      "no crop (pad)",  {"crop": False}),
    ("P_nocrop_stretch", "preprocessing",  "bbox crop",      "no crop (stretch)", {"crop": False, "keep_aspect": False}),
    ("P_binarize",       "preprocessing",  "binarize",       "Otsu",           {"binarize": True}),
    ("P_margin0",        "preprocessing",  "margin",         "0.00",           {"margin": 0.0}),
    ("P_margin25",       "preprocessing",  "margin",         "0.25",           {"margin": 0.25}),
    # --- augmentation
    ("P_aug",            "augmentation",   "augmentation",   "affine",         {"augment": True}),
    ("P_aug_stroke",     "augmentation",   "augmentation",   "affine + stroke", {"augment": True, "stroke_aug": True}),
    # --- training hyperparameters
    ("H_lr1e-4",         "hyperparameter", "learning rate",  "1e-4",           {"lr": 1e-4}),
    ("H_lr3e-4",         "hyperparameter", "learning rate",  "3e-4",           {"lr": 3e-4}),
    ("H_lr3e-3",         "hyperparameter", "learning rate",  "3e-3",           {"lr": 3e-3}),
    ("H_lr1e-2",         "hyperparameter", "learning rate",  "1e-2",           {"lr": 1e-2}),
    ("H_bs16",           "hyperparameter", "batch size",     "16",             {"batch": 16}),
    ("H_bs256",          "hyperparameter", "batch size",     "256",            {"batch": 256}),
    ("H_drop0",          "hyperparameter", "dropout",        "0.0",            {"dropout": 0.0}),
    ("H_drop5",          "hyperparameter", "dropout",        "0.5",            {"dropout": 0.5}),
    ("H_ep5",            "hyperparameter", "epochs",         "5",              {"epochs": 5}),
    ("H_ep30",           "hyperparameter", "epochs",         "30",             {"epochs": 30}),
]

OUT_DIR = REPO_ROOT / "results" / "task7_cnn"


def summary_row(name, group, factor, value, res):
    return dict(name=name, group=group, factor=factor, value=value, params=res["params"],
                train_time_s=res["train_time_s"], final_train_acc=round(res["final_train_acc"], 4),
                best_val_acc=round(res["best_val_acc"], 4), test_acc=round(res["test_acc"], 4),
                chip_pred=res["chip_pred"], chip_correct=res["chip_correct"],
                chip_min_conf=min(res["chip_conf"]), device=res["device"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="run only these experiment names")
    ap.add_argument("--list", action="store_true", help="list experiments and exit")
    ap.add_argument("--cpu", action="store_true", help="force CPU (default: MPS/CUDA if available)")
    ap.add_argument("--seed", type=int, help="run with this seed instead of 42; results get the suffix _s<seed> "
                                             "and are not added to sensitivity_summary.csv")
    args = ap.parse_args()

    if args.list:
        for e in EXPERIMENTS:
            print(f"{e[0]:18s} {e[1]:15s} {e[2]:14s} {e[3]}")
        return
    device = torch.device("cpu") if args.cpu else get_device()
    (OUT_DIR / "experiments").mkdir(parents=True, exist_ok=True)
    todo = [e for e in EXPERIMENTS if not args.only or e[0] in args.only]
    for name, group, factor, value, overrides in todo:
        print(f"\n=== {name}: {factor} = {value} ===")
        cfg = {**overrides, **({"seed": args.seed} if args.seed is not None else {})}
        out_name = name if args.seed is None else f"{name}_s{args.seed}"
        _, res = run_experiment(cfg, device=device, verbose=False)
        res.pop("_arrays")
        res.update(name=out_name, group=group, factor=factor, value=value, overrides=str(cfg))
        (OUT_DIR / "experiments" / f"{out_name}.json").write_text(json.dumps(res, indent=1))
        print(f"val {res['best_val_acc']:.4f}  test {res['test_acc']:.4f}  "
              f"chip {res['chip_pred']} ({res['chip_correct']}/10)  {res['train_time_s']:.0f}s")

    rows = []
    for name, group, factor, value, _ in EXPERIMENTS:
        f = OUT_DIR / "experiments" / f"{name}.json"
        if f.exists():
            rows.append(summary_row(name, group, factor, value, json.loads(f.read_text())))
    pd.DataFrame(rows).to_csv(OUT_DIR / "sensitivity_summary.csv", index=False)
    print(f"\nsummary: {OUT_DIR / 'sensitivity_summary.csv'} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
