"""Task 7-3: train and time the three Task 7 classifiers on ONE computer.

The members' own scripts are run unchanged, with the same five seeds, and their outputs are
redirected to results/task7_3_comparison/ (the members' committed results are not touched):

    CNN (Task 7-1)  src/train_cnn.py            final configuration, 15 epochs
    MLP (Task 7-2)  src/train.py --stage final  pre_pad32 configuration, E* = 20 epochs
                    src/evaluate.py, src/infer_chip.py
    SVM (Task 7-2)  src/train_svm.py --tune     HOG + RBF SVM, C/gamma by 3-fold CV per seed
                    src/infer_chip_svm.py

Training runs on the CPU for all three (the SVM has no GPU version), so the training times are
comparable. The frozen seed-42 models are then timed with one shared procedure (`time_predict`)
on the CPU, and the CNN and MLP also on the GPU if one is available.

Usage (from the repository root):
    python src/run_task7_comparison.py                # train + time + summarise
    python src/run_task7_comparison.py --skip-train   # re-time and re-summarise only
Outputs:
    results/task7_3_comparison/per_seed.csv           one row per method and seed
    results/task7_3_comparison/summary.csv            mean / std over the seeds
    results/task7_3_comparison/timing.csv             shared timing procedure, per device
    results/task7_3_comparison/environment.json       hardware and versions
    results/task7_3_comparison/{cnn,mlp,svm}/         the members' scripts' own outputs
    report_figs/T7_3_01_accuracy_seeds.png, report_figs/T7_3_02_inference_time.png
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from progress import Progress

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUT = ROOT / "results" / "task7_3_comparison"
FIG_DIR = ROOT / "report_figs"
SPLIT = "data/splits/split.csv"
DATA = "data"
TASK6 = "data/processed/task6"
SEEDS = [42, 1, 2, 3, 4]          # the seeds used for the CNN in Task 7-1
METHODS = ["CNN", "MLP", "SVM"]
COLOURS = {"CNN": "#2a78d6", "MLP": "#eb6834", "SVM": "#1baf7a"}   # fixed categorical order


# ------------------------------------------------------------------ training
BAR = None   # set to a progress.Progress before training starts


def run(cmd, log_name):
    """Run one member script from the repository root; keep its console output as a log."""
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


def train_all(seeds):
    global BAR
    py = sys.executable
    BAR = Progress(1 + 5 * len(seeds), "training")
    # CNN: train_cnn.py writes to a fixed results folder, so its OUT_DIR is redirected here.
    cnn_dir = OUT / "cnn"
    snippet = (f"import sys; sys.path.insert(0, {str(SRC)!r}); import train_cnn; "
               f"train_cnn.OUT_DIR = __import__('pathlib').Path({str(cnn_dir)!r}); "
               f"sys.argv = ['train_cnn.py', '--cpu', '--model', {str(cnn_dir / 'models' / 'cnn_s42.pt')!r}, "
               f"'--seeds', {', '.join(repr(str(s)) for s in seeds)}]; train_cnn.main()")
    run([py, "-c", snippet], "cnn_train")

    mlp, svm = OUT / "mlp", OUT / "svm"
    for s in seeds:
        run([py, "src/train.py", "--split-file", SPLIT, "--dataset-root", DATA,
             "--exp-name", f"mlp_s{s}", "--stage", "final",
             "--retrain-from", "results/experiments/pre_pad32.json",
             "--input-size", "32", "--representation", "gray", "--resize", "aspect_pad",
             "--normalization", "unit", "--hidden-sizes", "256", "--activation", "relu",
             "--dropout", "0.0", "--batch-size", "128", "--learning-rate", "1e-3",
             "--weight-decay", "0.0", "--seed", str(s), "--device", "cpu",
             "--models-dir", str(mlp / "models"), "--results-dir", str(mlp)], f"mlp_s{s}_train")
        ckpt = str(mlp / "models" / f"mlp_s{s}_final.pt")
        run([py, "src/evaluate.py", "--checkpoint", ckpt, "--split-file", SPLIT,
             "--dataset-root", DATA, "--device", "cpu", "--results-dir", str(mlp),
             "--tag", f"mlp_s{s}"], f"mlp_s{s}_test")
        run([py, "src/infer_chip.py", "--checkpoint", ckpt, "--task6-dir", TASK6,
             "--results-dir", str(mlp), "--device", "cpu", "--tag", f"mlp_s{s}"], f"mlp_s{s}_chip")

        run([py, "src/train_svm.py", "--split-file", SPLIT, "--dataset-root", DATA,
             "--exp-name", f"svm_s{s}", "--input-size", "32", "--feature-source", "hog",
             "--hog-cell", "8", "--hog-block", "2", "--hog-bins", "9", "--kernel", "rbf",
             "--tune", "--tune-C", "1,10,100", "--tune-gamma", "scale,0.01,0.001",
             "--cv-folds", "3", "--seed", str(s),
             "--models-dir", str(svm / "models"), "--results-dir", str(svm)], f"svm_s{s}_train")
        run([py, "src/infer_chip_svm.py", "--model", str(svm / "models" / f"svm_s{s}_svm.joblib"),
             "--task6-dir", TASK6, "--results-dir", str(svm), "--tag", f"svm_s{s}"], f"svm_s{s}_chip")


# ------------------------------------------------------------------ collecting
def chip_string(csv_path):
    df = pd.read_csv(csv_path).sort_values("index")
    return "".join(df.predicted_character.astype(str))


def collect(seeds):
    rows = []
    for s in seeds:
        c = json.loads((OUT / "cnn" / f"seed_{s}.json").read_text())
        rows.append(dict(method="CNN", seed=s, test_acc=c["test_acc"], chip=c["chip_pred"],
                         train_s=c["train_time_s"], params=c["params"], note=""))

        t = json.loads((OUT / "mlp" / "experiments" / f"mlp_s{s}_test.json").read_text())
        f = json.loads((OUT / "mlp" / "experiments" / f"mlp_s{s}_final.json").read_text())
        rows.append(dict(method="MLP", seed=s, test_acc=t["effectiveness"]["accuracy"],
                         chip=chip_string(OUT / "mlp" / "chip_inference" / f"mlp_s{s}_chip_predictions.csv"),
                         train_s=f["timings"]["training_total_seconds"], params=t["parameter_count"], note=""))

        v = json.loads((OUT / "svm" / "experiments" / f"svm_s{s}.json").read_text())
        best = v["tuning"]["best_params"]
        rows.append(dict(method="SVM", seed=s, test_acc=v["effectiveness"]["accuracy"],
                         chip=chip_string(OUT / "svm" / "chip_inference" / f"svm_s{s}_chip_predictions.csv"),
                         train_s=v["efficiency"]["training_seconds_total"],
                         params=v["complexity"]["n_support_vectors"],
                         note=f"C={best['svc__C']}, gamma={best['svc__gamma']}"))
    df = pd.DataFrame(rows)
    ref = "HD44780A00"
    df["chip_correct"] = [sum(a == b for a, b in zip(p, ref)) for p in df.chip]
    df.to_csv(OUT / "per_seed.csv", index=False)

    summary = df.groupby("method", sort=False).agg(
        seeds=("seed", "count"), test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"),
        test_acc_min=("test_acc", "min"), test_acc_max=("test_acc", "max"),
        chip_10_of_10=("chip_correct", lambda x: int((x == 10).sum())),
        chip_correct_mean=("chip_correct", "mean"), train_s_mean=("train_s", "mean"),
        size=("params", "first"))
    summary.to_csv(OUT / "summary.csv")
    return df, summary


# ------------------------------------------------------------------ timing
def time_predict(predict, X, sync=lambda: None, batch=256, repeats=5, warmup=2, n_single=256):
    """The ONE timing procedure for all three models.

    `predict` maps a batch of the model's numeric input to class indices. Two warm-up
    batches, then `repeats` passes over all of X in batches of `batch` (throughput),
    then `n_single` images one at a time (latency). Returns ms per image.
    """
    for i in range(warmup):
        predict(X[i * batch:(i + 1) * batch])
    sync()
    t0 = time.perf_counter()
    for _ in range(repeats):
        for i in range(0, len(X), batch):
            predict(X[i:i + batch])
    sync()
    batched = (time.perf_counter() - t0) / repeats / len(X) * 1000
    t0 = time.perf_counter()
    for i in range(n_single):
        predict(X[i:i + 1])
    sync()
    single = (time.perf_counter() - t0) / n_single * 1000
    return batched, single


def time_all():
    import joblib
    import torch
    sys.path.insert(0, str(SRC))
    import dataset as ds                     # Task 7-2 preprocessing
    import evaluate as d_eval                # Task 7-2 MLP checkpoint loader
    import task7_cnn                         # Task 7-1 data / checkpoint helpers
    from features import HOGConfig, build_features
    from labels import CLASS_NAMES

    split = pd.read_csv(ROOT / SPLIT)
    test = split[split.split == "test"].reset_index(drop=True)
    y = test.label.map({c: i for i, c in enumerate(CLASS_NAMES)}).to_numpy()
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    rows = []

    def d_preprocess(pp_config):
        """Task 7-2 preprocessing of the test images -> (N, n_features), with its time."""
        pre = ds.build_preprocessor(pp_config)
        t0 = time.perf_counter()
        X = np.stack([np.asarray(pre(ds.load_gray(ROOT / p)), np.float32).ravel() for p in test.path])
        return X, (time.perf_counter() - t0) / len(X) * 1000

    # CNN
    model, cfg = task7_cnn.load_checkpoint(OUT / "cnn" / "models" / "cnn_s42.pt", torch.device("cpu"))
    t0 = time.perf_counter()
    X_cnn, _ = task7_cnn.build_arrays(test, **task7_cnn.prep_kwargs(cfg))
    prep_ms = (time.perf_counter() - t0) / len(test) * 1000
    for dev in devices:
        m = model.to(dev)
        x = torch.from_numpy(X_cnn).float().div(255.0).unsqueeze(1).to(dev)
        sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
        with torch.no_grad():
            predict = lambda b: m(b).argmax(1)
            acc = float((torch.cat([predict(x[i:i + 256]) for i in range(0, len(x), 256)]).cpu().numpy() == y).mean())
            batched, single = time_predict(predict, x, sync)
        rows.append(dict(method="CNN", device=dev, preprocess_ms=prep_ms, features_ms=0.0,
                         classifier_batched_ms=batched, classifier_single_ms=single, test_acc_check=acc))

    # MLP
    ckpt = d_eval.load_checkpoint(OUT / "mlp" / "models" / "mlp_s42_final.pt")
    for dev in devices:
        m, _, pp = d_eval.rebuild_model(ckpt, torch.device(dev))
        X_mlp, prep_ms = d_preprocess(pp) if dev == "cpu" else (X_mlp, prep_ms)
        x = torch.from_numpy(X_mlp).to(dev)
        sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
        with torch.no_grad():
            predict = lambda b: m(b).argmax(1)
            acc = float((torch.cat([predict(x[i:i + 256]) for i in range(0, len(x), 256)]).cpu().numpy() == y).mean())
            batched, single = time_predict(predict, x, sync)
        rows.append(dict(method="MLP", device=dev, preprocess_ms=prep_ms, features_ms=0.0,
                         classifier_batched_ms=batched, classifier_single_ms=single, test_acc_check=acc))

    # SVM (scikit-learn, CPU only); HOG extraction is timed separately as the feature step
    bundle = joblib.load(OUT / "svm" / "models" / "svm_s42_svm.joblib")
    X_img, prep_ms = d_preprocess(ds.PreprocessConfig.from_dict(bundle["preprocess_config"]))
    size = int(bundle.get("input_size", 32))
    t0 = time.perf_counter()
    X_hog = build_features(X_img, size, bundle.get("feature_source", "hog"),
                           HOGConfig.from_dict(bundle.get("hog_config", {})))
    feat_ms = (time.perf_counter() - t0) / len(X_hog) * 1000
    pipe = bundle["pipeline"]
    acc = float((np.asarray(pipe.predict(X_hog)) == y).mean())
    batched, single = time_predict(pipe.predict, X_hog)
    rows.append(dict(method="SVM", device="cpu", preprocess_ms=prep_ms, features_ms=feat_ms,
                     classifier_batched_ms=batched, classifier_single_ms=single, test_acc_check=acc))

    df = pd.DataFrame(rows)
    df["total_batched_ms"] = df.preprocess_ms + df.features_ms + df.classifier_batched_ms
    df.to_csv(OUT / "timing.csv", index=False)

    env = dict(platform=platform.platform(), processor=platform.processor() or platform.machine(),
               cpu_count=__import__("os").cpu_count(), torch_threads=torch.get_num_threads(),
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
               sklearn=__import__("sklearn").__version__, pandas=pd.__version__,
               note="training on CPU for all three methods; scikit-learn SVC prediction is single-threaded")
    try:
        env["cpu_model"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    (OUT / "environment.json").write_text(json.dumps(env, indent=1))
    return df


# ------------------------------------------------------------------ figures
def plot(per_seed, timing):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})

    # 1. test accuracy per seed (one dot per seed, bar = mean +- std), chip result underneath
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, m in enumerate(METHODS):
        d = per_seed[per_seed.method == m]
        acc = d.test_acc.to_numpy() * 100
        jitter = np.linspace(-0.12, 0.12, len(acc))
        ax.scatter(i + jitter, acc, s=36, color=COLOURS[m], edgecolor="white", linewidth=1.5, zorder=3)
        ax.errorbar(i + 0.3, acc.mean(), yerr=acc.std(ddof=1), fmt="_", color="#444444",
                    markersize=14, capsize=4, linewidth=1.5)
        ax.text(i + 0.38, acc.mean(), f"{acc.mean():.2f} ± {acc.std(ddof=1):.2f} %", va="center",
                fontsize=9, color="#222222")
        n10 = int((d.chip_correct == 10).sum())
        ax.text(i, 0.02, f"chip 10/10 in {n10}/{len(d)} seeds", transform=ax.get_xaxis_transform(),
                ha="center", fontsize=9, color="#555555")
    ax.set_xticks(range(len(METHODS)), METHODS)
    ax.set_xlim(-0.5, len(METHODS) - 0.1)
    lo = per_seed.test_acc.min() * 100
    ax.set_ylim(lo - 0.5, 100)
    ax.set_ylabel("Test accuracy (%)")
    ax.yaxis.grid(True, color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.set_title(f"Test accuracy over {per_seed.seed.nunique()} seeds (same split, same computer)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "T7_3_01_accuracy_seeds.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. inference time per image, batched, shared procedure; log scale (values differ ~100x)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    labels, values, colours = [], [], []
    for m in METHODS:
        for _, r in timing[timing.method == m].iterrows():
            labels.append(f"{m} ({r.device.upper() if r.device == 'cpu' else 'GPU'})")
            values.append(r.classifier_batched_ms + r.features_ms)
            colours.append(COLOURS[m])
    ypos = np.arange(len(labels))[::-1]
    ax.barh(ypos, values, color=colours, height=0.6)
    for yp, v in zip(ypos, values):
        ax.text(v * 1.08, yp, f"{v:.4f} ms", va="center", fontsize=9, color="#222222")
    ax.set_yticks(ypos, labels)
    ax.set_xscale("log")
    ax.set_xlim(min(values) / 2, max(values) * 6)
    ax.set_xlabel("ms per image, batches of 256 (log scale); SVM includes HOG features")
    ax.xaxis.grid(True, color="#e5e5e5", which="major")
    ax.set_axisbelow(True)
    ax.set_title("Inference time per image (image loading/resizing excluded)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "T7_3_02_inference_time.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-train", action="store_true", help="reuse the existing training outputs")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.skip_train:
        print("training (CPU) ...")
        train_all(args.seeds)
    per_seed, summary = collect(args.seeds)
    print("\n" + per_seed.to_string(index=False))
    print("\n" + summary.to_string())
    print("\ntiming (shared procedure) ...")
    timing = time_all()
    print(timing.to_string(index=False))
    plot(per_seed, timing)
    print(f"\nwrote {OUT.relative_to(ROOT)}/ and report_figs/T7_3_0*.png")


if __name__ == "__main__":
    main()
