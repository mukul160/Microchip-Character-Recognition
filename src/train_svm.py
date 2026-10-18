"""OPTIONAL non-CNN baseline: linear / RBF SVM on HOG and/or raw pixel features.

This file is deliberately separate from the mandatory MLP pipeline.  It imports
only ``dataset``, ``labels``, ``metrics`` and ``features`` -- never ``train.py``,
``model.py`` or ``evaluate.py`` -- so the SVM baseline cannot break, slow down or
alter the MLP deliverable.  If the SVM is skipped entirely, Task 7-2 is still
complete.

Discipline shared with the MLP pipeline:
  * the SAME shared split.csv is used; no independent re-splitting;
  * the SAME preprocessing options are available;
  * the SAME metric definitions (src/metrics.py) are used;
  * Figure 1 / Task 6 crops are never read here.

Anything that could inflate the reported score (tuning on the test set, feature
selection using test labels) is avoided: hyperparameter search, if requested,
runs on the training side only via cross-validation.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import dataset as ds
import metrics as M
from dirs import ensure_project_dirs
from features import HOGConfig, build_features, hog_feature_length
from labels import CLASS_NAMES


def require_sklearn():
    """Import scikit-learn, or stop with an actionable message."""
    try:
        import joblib  # noqa: F401
        from sklearn.model_selection import GridSearchCV, StratifiedKFold
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit(
            "The optional SVM baseline needs scikit-learn and joblib:\n"
            "  pip install scikit-learn\n"
            "(or: pip install -r requirements.txt)\n"
            "The mandatory MLP pipeline does not need them - you can ignore this "
            "script and still deliver Task 7-2."
        ) from exc
    return {
        "joblib": __import__("joblib"),
        "GridSearchCV": GridSearchCV,
        "StratifiedKFold": StratifiedKFold,
        "Pipeline": Pipeline,
        "StandardScaler": StandardScaler,
        "SVC": SVC,
    }


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def estimator_parameter_count(estimator: Any) -> dict[str, Any]:
    """Complexity accounting for an SVM, analogous to an MLP parameter count.

    An SVM has no weight matrices; its capacity is the number of support
    vectors and their dual coefficients.  These are recorded so Task 7-3 can
    compare model size honestly instead of comparing incomparable units.
    """
    if not hasattr(estimator, "support_vectors_"):
        return {"note": "estimator is not fitted"}
    n_sv = int(estimator.support_vectors_.shape[0])
    n_features = int(estimator.support_vectors_.shape[1])
    dual_coef = int(np.size(estimator.dual_coef_))
    return {
        "n_support_vectors": n_sv,
        "support_vector_dimensions": n_features,
        "dual_coefficients": dual_coef,
        "estimated_stored_floats": n_sv * n_features + dual_coef,
        "note": (
            "an SVM stores support vectors, not a fixed parameter matrix; "
            "'estimated_stored_floats' is the comparable size measure, while the "
            "MLP reports a trainable parameter count"
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "OPTIONAL Task 7-2 SVM baseline on the shared Task 7 split. "
            "Independent of the mandatory MLP pipeline."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--results-dir", default="results")

    parser.add_argument("--input-size", type=int, default=32)
    parser.add_argument("--resize", choices=ds.RESIZE_MODES, default="direct")
    parser.add_argument("--polarity", choices=ds.POLARITY_MODES, default="auto_dark_bg")
    parser.add_argument("--normalization", choices=ds.NORMALIZATIONS, default="unit")
    parser.add_argument("--representation", choices=ds.REPRESENTATIONS, default="gray")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--threshold-from-train", action="store_true")

    parser.add_argument("--feature-source", choices=["pixels", "hog", "both"],
                        default="hog")
    parser.add_argument("--hog-cell", type=int, default=8)
    parser.add_argument("--hog-block", type=int, default=2)
    parser.add_argument("--hog-bins", type=int, default=9)

    parser.add_argument("--kernel", choices=["rbf", "linear"], default="rbf")
    parser.add_argument("--C", type=float, default=10.0)
    parser.add_argument("--gamma", default="scale",
                        help="'scale', 'auto', or a float")
    parser.add_argument("--tune", action="store_true",
                        help="3-fold cross-validated grid search on the TRAINING "
                             "side only; the official test split is never used")
    parser.add_argument("--tune-C", default="1,10,100")
    parser.add_argument("--tune-gamma", default="scale,0.01,0.001")
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--limit-train", type=int, default=None,
                        help="smoke test only: use the first N training rows")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _parse_float_list(text: str) -> list[float]:
    return [float(part) for part in text.replace(",", " ").split() if part]


def _parse_gamma_list(text: str) -> list[Any]:
    values: list[Any] = []
    for part in text.replace(",", " ").split():
        if part in ("scale", "auto"):
            values.append(part)
        else:
            values.append(float(part))
    return values


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sk = require_sklearn()

    from train import write_json  # shared JSON helper; no training logic imported

    set_seeds(args.seed)
    ensure_project_dirs(args.models_dir, args.results_dir)

    # -- preprocessing config (same class the MLP uses) --------------------
    threshold = args.threshold
    threshold_source = "provided" if threshold is not None else "none"
    if args.representation == "binary":
        if args.threshold_from_train:
            threshold = ds.dataset_train_otsu_threshold(
                args.split_file, args.dataset_root, seed=args.seed
            )
            threshold_source = "dataset_train_otsu"
        elif threshold is None:
            raise SystemExit(
                "representation='binary' needs --threshold or --threshold-from-train"
            )
    pp_config = ds.PreprocessConfig(
        input_size=args.input_size,
        resize=args.resize,
        representation=args.representation,
        threshold=threshold,
        threshold_source=threshold_source,
        polarity=args.polarity,
        normalization=args.normalization,
    )
    hog_config = HOGConfig(
        cell=args.hog_cell, block=args.hog_block, n_bins=args.hog_bins
    )
    if args.feature_source in ("hog", "both"):
        n_hog = hog_feature_length(args.input_size, hog_config)
    else:
        n_hog = 0

    print("=" * 72)
    print(f"Task 7-2 SVM baseline (optional): {args.exp_name}")
    print("=" * 72)
    print(f"preprocessing    : {pp_config.to_dict()}")
    print(f"feature source   : {args.feature_source}")
    if n_hog:
        print(f"HOG              : cells {hog_config.cell}, blocks "
              f"{hog_config.block}x{hog_config.block}, bins {hog_config.n_bins} "
              f"-> {n_hog} features")
    n_pixels = pp_config.n_features if args.feature_source in ("pixels", "both") else 0
    print(f"feature vector   : {n_pixels + n_hog} values per image")

    # -- data -------------------------------------------------------------
    rows, split_root = ds.load_split(args.split_file)
    ds_root = ds.resolve_dataset_root(args.dataset_root)
    split_report = ds.verify_split(rows, split_root, ds_root)
    if split_report["problems"]:
        raise SystemExit(
            "the shared split failed verification:\n  - "
            + "\n  - ".join(split_report["problems"])
        )

    train_rows = [r for r in rows if r.split == "train"]
    test_rows = [r for r in rows if r.split == "test"]
    if args.limit_train is not None:
        train_rows = train_rows[: args.limit_train]
        print(f"WARNING: --limit-train {args.limit_train} - smoke test only")

    train_set = ds.CharacterDataset(
        train_rows, ds_root, split_root, pp_config, cache=True, name="train"
    )
    test_set = ds.CharacterDataset(
        test_rows, ds_root, split_root, pp_config, cache=True, name="test"
    )
    print(f"train samples    : {len(train_set)}")
    print(f"test samples     : {len(test_set)} (official 25% side of the shared split)")

    # -- features ---------------------------------------------------------
    feature_start = time.perf_counter()
    x_train_images, y_train = train_set.raw_matrix()
    x_test_images, y_test = test_set.raw_matrix()
    x_train = build_features(
        x_train_images, args.input_size, args.feature_source, hog_config
    )
    x_test = build_features(
        x_test_images, args.input_size, args.feature_source, hog_config
    )
    feature_seconds = time.perf_counter() - feature_start
    print(f"feature matrix   : train {x_train.shape}, test {x_test.shape} "
          f"({feature_seconds:.1f}s to extract)")

    # Building the test feature matrix is part of the reported feature-extraction
    # time only; no test label was used to choose any feature setting.
    del x_train_images, x_test_images

    # -- model ------------------------------------------------------------
    scaler = sk["StandardScaler"]()
    svc = sk["SVC"](
        kernel=args.kernel,
        C=args.C,
        gamma=args.gamma if args.kernel == "rbf" else "scale",
        probability=False,
    )
    pipeline = sk["Pipeline"]([("scaler", scaler), ("svc", svc)])

    tuning: dict[str, Any] | None = None
    training_start = time.perf_counter()

    if args.tune:
        grid: dict[str, list[Any]] = {"svc__C": _parse_float_list(args.tune_C)}
        if args.kernel == "rbf":
            grid["svc__gamma"] = _parse_gamma_list(args.tune_gamma)
        folds = sk["StratifiedKFold"](
            n_splits=args.cv_folds, shuffle=True, random_state=args.seed
        )
        search = sk["GridSearchCV"](
            pipeline, grid, cv=folds, scoring="accuracy", n_jobs=1, refit=True,
        )
        print(f"\ngrid search ({args.cv_folds}-fold CV on the TRAINING side only): "
              f"{grid}")
        search.fit(x_train, y_train)
        tuning = {
            "method": f"{args.cv_folds}-fold stratified cross-validation",
            "search_space": {k: [str(v) for v in vals] for k, vals in grid.items()},
            "best_params": {k: str(v) for k, v in search.best_params_.items()},
            "best_cv_accuracy": round(float(search.best_score_), 6),
            "n_candidates": len(search.cv_results_["params"]),
            "note": (
                "selection used the training side only; the official test split "
                "was not involved in choosing these values"
            ),
        }
        pipeline = search.best_estimator_
        print(f"best params      : {tuning['best_params']} "
              f"(CV accuracy {tuning['best_cv_accuracy']:.4f})")
    else:
        pipeline.fit(x_train, y_train)

    training_seconds = time.perf_counter() - training_start

    # -- evaluate on the official test split ------------------------------
    predict_fn = lambda batch: pipeline.predict(batch)  # noqa: E731
    y_pred = np.asarray(pipeline.predict(x_test))

    matrix = M.confusion_matrix(y_test, y_pred)
    per_class = M.per_class_metrics(matrix)
    accuracy = M.print_report(args.exp_name, y_test, y_pred, matrix, per_class)
    complexity = estimator_parameter_count(pipeline.named_steps["svc"])

    print(f"\nsupport vectors  : {complexity.get('n_support_vectors')}")
    print(f"training time    : {training_seconds:.1f}s")

    batched_timing = M.time_batched_inference(
        predict_fn, x_test, "cpu", 256, warmup_batches=2
    )
    single_timing = M.time_single_sample(predict_fn, x_test, "cpu", 256)
    print(f"batched inference: {batched_timing['ms_per_sample']:.4f} ms/sample "
          f"(batch {batched_timing['batch_size']}, cpu)")
    print(f"single-sample    : {single_timing['ms_per_sample']:.4f} ms/sample "
          f"(batch 1, cpu)")

    # -- save -------------------------------------------------------------
    models_dir = Path(args.models_dir)
    results_dir = Path(args.results_dir)
    figures_dir = results_dir / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = models_dir / f"{args.exp_name}_svm.joblib"

    sk["joblib"].dump(
        {
            "exp_name": args.exp_name,
            "pipeline": pipeline,
            "preprocess_config": pp_config.to_dict(),
            "hog_config": hog_config.to_dict(),
            "feature_source": args.feature_source,
            "input_size": args.input_size,
            "class_names": list(CLASS_NAMES),
            "label_order_note": (
                "output index i corresponds to class_names[i]; the order is fixed "
                "in src/labels.py and matches the Task 7-1 split generator"
            ),
            "kernel": args.kernel,
            "C": args.C,
            "gamma": args.gamma if args.kernel == "rbf" else None,
            "tuning": tuning,
            "trained_on": {
                "split_file": str(Path(args.split_file).resolve()),
                "dataset_root": str(ds_root),
                "n_train": len(train_set),
            },
        },
        bundle_path,
    )

    M.plot_confusion_matrix(
        matrix, figures_dir / f"{args.exp_name}_confusion_matrix.png",
        f"{args.exp_name} (SVM): official test confusion matrix "
        f"(accuracy {accuracy:.4f})",
    )
    M.save_error_gallery(
        figures_dir / f"{args.exp_name}_test_errors.png",
        y_test, y_pred, test_set.raw_image,
    )
    predictions_path = results_dir / "experiments" / f"{args.exp_name}_test_predictions.csv"
    M.write_predictions_csv(predictions_path, test_rows, y_test, y_pred)

    result = {
        "kind": "svm",
        "optional": True,
        "exp_name": args.exp_name,
        "model_bundle": str(bundle_path),
        "preprocess_config": pp_config.to_dict(),
        "feature_config": {
            "feature_source": args.feature_source,
            "input_size": args.input_size,
            "pixels": n_pixels,
            "hog_features": n_hog,
            "total_features": n_pixels + n_hog,
            "hog": hog_config.to_dict(),
            "feature_extraction_seconds": round(feature_seconds, 3),
        },
        "svm_config": {
            "kernel": args.kernel,
            "C": args.C,
            "gamma": args.gamma if args.kernel == "rbf" else None,
            "scaler": "StandardScaler (fitted on the training side only)",
            "probability": False,
        },
        "tuning": tuning,
        "complexity": complexity,
        "test_set": {
            "split_file": str(Path(args.split_file).resolve()),
            "n_samples": int(len(y_test)),
            "per_class_support": {
                name: per_class[name]["support"] for name in CLASS_NAMES
            },
            "limited_smoke_test": args.limit_train is not None,
            "split_report": split_report,
        },
        "effectiveness": {
            "accuracy": round(accuracy, 6),
            "n_correct": int((y_test == y_pred).sum()),
            "macro_f1": round(M.macro_f1(per_class), 6),
            "per_class": per_class,
            "largest_confusions": M.top_confusions(matrix),
            "confusion_matrix": matrix.tolist(),
            "confusion_matrix_row_order": list(CLASS_NAMES),
            "confusion_matrix_col_order": list(CLASS_NAMES),
        },
        "efficiency": {
            "training_seconds_total": round(training_seconds, 3),
            "batched": batched_timing,
            "single_sample": single_timing,
            "timing_conditions": (
                "scikit-learn predict on CPU with the stated batch sizes; the "
                "reported single-sample figure includes per-call Python and "
                "sklearn overhead, which dominates for a single row"
            ),
        },
        "environment": {
            "device": "cpu (scikit-learn)",
            "note": "the SVM baseline was not run on a GPU",
        },
        "figures": {
            "confusion_matrix": str(
                figures_dir / f"{args.exp_name}_confusion_matrix.png"
            ),
        },
        "predictions_csv": str(predictions_path),
        "leakage_statement": (
            "Trained and tuned on rows marked 'train' in the shared split only. "
            "Figure 1 / Task 6 crops were not read."
        ),
    }
    experiment_path = results_dir / "experiments" / f"{args.exp_name}.json"
    write_json(experiment_path, result)

    print(f"\nmodel bundle     : {bundle_path.resolve()}")
    print(f"result record    : {experiment_path.resolve()}")
    print(f"predictions      : {predictions_path.resolve()}")
    print(
        "\nNext step (optional): Figure 1 inference with the SVM baseline\n"
        f"  python src/infer_chip_svm.py --model {bundle_path.as_posix()} "
        "--task6-dir <Task 6 output directory>"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
