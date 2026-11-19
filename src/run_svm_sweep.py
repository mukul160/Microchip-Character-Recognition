"""Task 7-2: preprocessing / feature sensitivity of the SVM baseline.

One factor is changed at a time from the final SVM (32x32, direct resize, grayscale, HOG with
8 px cells, 2x2 blocks, 9 bins). Every variant is trained with src/train_svm.py (unchanged) and
gets its own C / gamma by 3-fold cross-validation on the training side, as the final SVM did.
Variants are compared on that CV accuracy; test accuracy and the chip result are recorded for
information only and are not used to choose anything.

Usage (from the repository root):
    python src/run_svm_sweep.py               # all variants (~10 minutes)
    python src/run_svm_sweep.py --skip-train  # re-summarise existing runs
Outputs:
    results/task7_2_svm_sweep/sweep_summary.csv       one row per variant
    results/task7_2_svm_sweep/experiments/, chip_inference/, logs/   the scripts' own outputs
    results/task7_2_svm_sweep/models/                 SVM bundles (not tracked by git)
    report_figs/T7_2_SVM_01_sweep.png
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from progress import Progress

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "task7_2_svm_sweep"
FIG = ROOT / "report_figs" / "T7_2_SVM_01_sweep.png"
SPLIT, DATA, TASK6 = "data/splits/split.csv", "data", "data/processed/task6"
REFERENCE = "HD44780A00"

BASE = {"--input-size": "32", "--resize": "direct", "--representation": "gray",
        "--feature-source": "hog", "--hog-cell": "8", "--hog-block": "2", "--hog-bins": "9"}

# (name, factor, value shown in the table, options changed from BASE)
VARIANTS = [
    ("base",        "baseline",       "32, direct, gray, HOG 8/2/9", {}),
    ("resize_pad",  "resize to 32x32", "aspect-preserving pad",      {"--resize": "aspect_pad"}),
    ("size16",      "input size",     "16",                          {"--input-size": "16"}),
    ("size48",      "input size",     "48",                          {"--input-size": "48"}),
    ("size64",      "input size",     "64",                          {"--input-size": "64"}),
    ("binary",      "representation", "binary (train Otsu)",         {"--representation": "binary", "--threshold-from-train": None}),
    ("pixels",      "features",       "raw pixels",                  {"--feature-source": "pixels"}),
    ("both",        "features",       "pixels + HOG",                {"--feature-source": "both"}),
    ("cell4",       "HOG cell",       "4 px",                        {"--hog-cell": "4"}),
    ("cell16",      "HOG cell",       "16 px",                       {"--hog-cell": "16"}),
    ("bins6",       "HOG bins",       "6",                           {"--hog-bins": "6"}),
    ("bins12",      "HOG bins",       "12",                          {"--hog-bins": "12"}),
    ("block1",      "HOG block",      "1x1 (no block norm.)",        {"--hog-block": "1"}),
    ("block3",      "HOG block",      "3x3",                         {"--hog-block": "3"}),
]

BAR = None   # set to a progress.Progress before training starts


def run(cmd, log_name):
    log = OUT / "logs" / f"{log_name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if BAR is not None:
        BAR.start(log_name)
    with open(log, "w") as f:
        result = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        print()
        raise SystemExit(f"{log_name} failed, see {log.relative_to(ROOT)}")
    if BAR is not None:
        BAR.step(log_name)


def train_all():
    global BAR
    BAR = Progress(2 * len(VARIANTS), "SVM sweep")
    for name, _, _, change in VARIANTS:
        opts = {**BASE, **change}
        args = [a for k, v in opts.items() for a in ((k,) if v is None else (k, v))]
        exp = f"svm_{name}"
        run([sys.executable, "src/train_svm.py", "--split-file", SPLIT, "--dataset-root", DATA,
             "--exp-name", exp, *args, "--kernel", "rbf",
             "--tune", "--tune-C", "1,10,100", "--tune-gamma", "scale,0.01,0.001",
             "--cv-folds", "3", "--seed", "42",
             "--models-dir", str(OUT / "models"), "--results-dir", str(OUT)], f"{exp}_train")
        run([sys.executable, "src/infer_chip_svm.py", "--model", str(OUT / "models" / f"{exp}_svm.joblib"),
             "--task6-dir", TASK6, "--results-dir", str(OUT), "--tag", exp], f"{exp}_chip")


def chip_kernel_similarity(name):
    """Smallest, over the 10 chip characters, of the largest RBF kernel value to any support vector.

    Near 0 means some chip character is far from every training example the SVM kept, so its
    decision values reduce to the intercepts and the prediction no longer depends on the input.
    """
    import joblib
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    import dataset as ds
    import task6
    from features import HOGConfig, build_features
    bundle = joblib.load(OUT / "models" / f"svm_{name}_svm.joblib")
    pp = ds.PreprocessConfig.from_dict(bundle["preprocess_config"])
    _, images = task6.load_task6_crops(ROOT / TASK6, ds.build_preprocessor(pp), "binary")
    X = build_features(np.stack([np.asarray(im, np.float32) for im in images]),
                       int(bundle.get("input_size", pp.input_size)), bundle.get("feature_source", "hog"),
                       HOGConfig.from_dict(bundle.get("hog_config", {})))
    scaler, svc = bundle["pipeline"].named_steps["scaler"], bundle["pipeline"].named_steps["svc"]
    d2 = ((scaler.transform(X)[:, None, :] - svc.support_vectors_[None]) ** 2).sum(-1)
    return float(np.exp(-svc._gamma * d2).max(axis=1).min())


def collect():
    rows = []
    for name, factor, value, _ in VARIANTS:
        r = json.loads((OUT / "experiments" / f"svm_{name}.json").read_text())
        chip_df = pd.read_csv(OUT / "chip_inference" / f"svm_{name}_chip_predictions.csv").sort_values("index")
        chip = "".join(chip_df.predicted_character.astype(str))
        best = r["tuning"]["best_params"]
        rows.append(dict(
            variant=name, factor=factor, value=value,
            n_features=r["feature_config"]["total_features"],
            best_C=best["svc__C"], best_gamma=best["svc__gamma"],
            cv_acc=r["tuning"]["best_cv_accuracy"], test_acc=r["effectiveness"]["accuracy"],
            chip=chip, chip_correct=sum(a == b for a, b in zip(chip, REFERENCE)),
            chip_kernel_min=chip_kernel_similarity(name),
            support_vectors=r["complexity"]["n_support_vectors"],
            train_s=r["efficiency"]["training_seconds_total"],
            ms_per_img_batched=r["efficiency"]["batched"]["ms_per_sample"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sweep_summary.csv", index=False)
    return df


def plot(df):
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    labels = [f"{f}: {v}" if f != "baseline" else f"baseline ({v})" for f, v in zip(df.factor, df.value)]
    y = np.arange(len(df))[::-1]
    fig, (ax, ax_chip) = plt.subplots(1, 2, figsize=(9, 6.2), sharey=True,
                                      gridspec_kw={"width_ratios": [3, 1.1], "wspace": 0.05})
    ax.scatter(df.cv_acc * 100, y, s=40, color="#2a78d6", label="CV accuracy (used to compare)", zorder=3)
    ax.scatter(df.test_acc * 100, y, s=40, marker="D", color="#eb6834", label="test accuracy (information only)", zorder=3)
    base = df.loc[df.variant == "base", "cv_acc"].item() * 100
    ax.axvline(base, color="#999999", ls=":", lw=1)
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.7, len(df) - 0.3)
    ax.set_xlabel("Accuracy (%)")
    ax.set_xlim(min(df.cv_acc.min(), df.test_acc.min()) * 100 - 0.3, 100)
    ax.xaxis.grid(True, color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9, frameon=False)

    # chip predictions in their own column, so the accuracy axis stays at 0-100 %
    ax_chip.axis("off")
    ax_chip.set_xlim(0, 1)
    ax_chip.set_title("chip prediction", fontsize=10, color="#555555")
    for yi, (c, n) in zip(y, zip(df.chip, df.chip_correct)):
        ax_chip.text(0.02, yi, f"{c} ({n}/10)", va="center", fontsize=9, family="monospace",
                     color="#222222", fontweight="bold" if n == 10 else "normal")
    fig.suptitle("SVM sensitivity: one factor changed at a time (C, gamma re-tuned by CV for each)", y=0.98)
    fig.tight_layout()
    fig.savefig(FIG, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-train", action="store_true", help="reuse existing runs")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.skip_train:
        train_all()
    df = collect()
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\n" + df.drop(columns=["value"]).to_string(index=False))
    plot(df)
    print(f"\nwrote {(OUT / 'sweep_summary.csv').relative_to(ROOT)} and {FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
