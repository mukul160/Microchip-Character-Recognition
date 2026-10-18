"""OPTIONAL Figure 1 inference with the SVM baseline.

Mirrors ``infer_chip.py`` but loads the scikit-learn bundle produced by
``train_svm.py``.  It is kept separate so the SVM path can be skipped without
affecting the mandatory MLP deliverable.

Both scripts share ``src/task6.py`` for reading the Task 6 crops, so the reading
order and the reference-string handling cannot drift apart.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

import dataset as ds
import task6
from features import HOGConfig, build_features
from labels import CLASS_NAMES, index_to_class
from train import write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Predict the Figure 1 character string with the OPTIONAL Task 7-2 "
            "SVM baseline, using the Task 6 segmented characters."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True,
                        help="SVM bundle written by src/train_svm.py (*.joblib)")
    parser.add_argument("--task6-dir", required=True)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--crop-kind", choices=list(task6.CROP_KINDS), default="binary")
    parser.add_argument("--reference", default=None,
                        help="optional manual-check reference string (report only)")
    parser.add_argument("--tag", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        import joblib
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit(
            "This script needs scikit-learn/joblib: pip install scikit-learn"
        ) from exc

    bundle_path = Path(args.model).expanduser().resolve()
    if not bundle_path.is_file():
        raise SystemExit(f"SVM bundle not found: {bundle_path}")
    bundle = joblib.load(bundle_path)

    tag = args.tag or bundle.get("exp_name", "svm")
    pp_config = ds.PreprocessConfig.from_dict(bundle["preprocess_config"])
    hog_config = HOGConfig.from_dict(bundle.get("hog_config", {}))
    feature_source = bundle.get("feature_source", "hog")
    input_size = int(bundle.get("input_size", pp_config.input_size))
    pipeline = bundle["pipeline"]

    saved_order = list(bundle.get("class_names", []))
    if saved_order and saved_order != list(CLASS_NAMES):
        raise SystemExit(
            "the bundle's class order differs from src/labels.py:\n"
            f"  bundle: {saved_order}\n  code  : {list(CLASS_NAMES)}\n"
            "Do not relabel a bundle by hand; retrain with the current label order."
        )

    task6_dir = Path(args.task6_dir).expanduser().resolve()
    metadata = task6.read_task6_metadata(task6_dir)

    print("=" * 72)
    print(f"Figure 1 inference (Task 7-2 SVM baseline): {tag}")
    print("=" * 72)
    print(f"model bundle     : {bundle_path}")
    print(f"task6 dir        : {task6_dir}")
    print(f"crop kind        : {args.crop_kind}")
    print(f"preprocessing    : {pp_config.to_dict()}")
    print(f"feature source   : {feature_source}")
    if metadata.get("reference_string"):
        print(f"Task 6 reference : {metadata['reference_string']} "
              "(stored by Tasks 1-6; manual check only)")

    preprocessor = ds.build_preprocessor(pp_config)
    records, images = task6.load_task6_crops(task6_dir, preprocessor, args.crop_kind)
    print(f"characters       : {len(records)}")

    # The SVM bundle is only valid together with the preprocessing AND the
    # feature configuration it was trained on, so the checkpoint's values are
    # used rather than any command-line override.
    start = time.perf_counter()
    stacked = np.stack([np.asarray(img, dtype=np.float32) for img in images], axis=0)
    features = build_features(stacked, input_size, feature_source, hog_config)
    predicted = np.asarray(pipeline.predict(features))
    elapsed = time.perf_counter() - start

    for record, prediction in zip(records, predicted):
        record["predicted_index"] = int(prediction)
        record["predicted_character"] = index_to_class(int(prediction))
        # SVC(probability=False) exposes no calibrated confidence, so none is
        # reported rather than inventing one. A decision-function margin could be
        # added here if the report needs a confidence-like quantity.
        record["confidence"] = None

    predicted_string = "".join(r["predicted_character"] for r in records)

    print()
    print(f"{'#':>3} {'file':<28} {'pred':>5}  reference")
    for record in records:
        print(
            f"{record['index']:>3} {record['source_file']:<28} "
            f"{record['predicted_character']:>5}  "
            f"{record.get('reference_character') or '-'}"
        )
    print(f"\npredicted string : {predicted_string}")
    print(f"inference time   : {elapsed * 1e3:.2f} ms for {len(records)} characters "
          f"({elapsed / max(1, len(records)) * 1e3:.2f} ms/character, cpu)")

    reference = args.reference or metadata.get("reference_string")
    agreement = task6.reference_comparison(predicted_string, reference)
    if agreement:
        print(f"reference string : {agreement['reference']}")
        if agreement["comparable"]:
            print(f"character match  : {agreement['n_correct']}/"
                  f"{agreement['n_characters']} "
                  f"({agreement['character_accuracy'] * 100:.1f}%)")
        else:
            print("character match  : not comparable (different lengths)")
        print("NOTE: this comparison is for reporting only.")

    results_dir = Path(args.results_dir)
    out_dir = results_dir / "chip_inference"
    out_dir.mkdir(parents=True, exist_ok=True)

    export_records = [
        {k: v for k, v in record.items() if not k.startswith("_")}
        for record in records
    ]

    csv_path = out_dir / f"{tag}_chip_predictions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["index", "source_file", "predicted_index",
                        "predicted_character", "confidence", "reference_character",
                        "touches_roi_border"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(export_records)

    # plot_predictions expects a numeric confidence; the SVM has none, so the
    # figure is generated with an explicit placeholder-free variant.
    figure_path = results_dir / "figures" / f"{tag}_chip_predictions.png"
    _plot_svm_predictions(records, figure_path, predicted_string, tag)

    result = {
        "kind": "svm_chip_inference",
        "optional": True,
        "exp_name": tag,
        "model_bundle": str(bundle_path),
        "task6_dir": str(task6_dir),
        "task6_metadata_reference": metadata.get("reference_string"),
        "crop_kind": args.crop_kind,
        "preprocess_config": pp_config.to_dict(),
        "feature_config": {
            "feature_source": feature_source,
            "input_size": input_size,
            "hog": hog_config.to_dict(),
        },
        "class_order": list(CLASS_NAMES),
        "n_characters": len(records),
        "predicted_string": predicted_string,
        "predictions": export_records,
        "agreement_with_reference": agreement,
        "inference_time_seconds": round(elapsed, 6),
        "inference_timing_conditions": (
            "batched scikit-learn predict on all Task 6 characters at once, on CPU, "
            "including HOG extraction for those characters"
        ),
        "confidence_note": (
            "SVC(probability=False) provides no calibrated probability, so no "
            "confidence value is reported instead of fabricating one"
        ),
        "leakage_statement": (
            "The Figure 1 characters are inference-only and were not used for "
            "training, tuning or model selection."
        ),
        "figure": str(figure_path),
        "csv": str(csv_path),
    }
    json_path = out_dir / f"{tag}_chip_predictions.json"
    write_json(json_path, result)

    print(f"\npredictions csv  : {csv_path.resolve()}")
    print(f"predictions json : {json_path.resolve()}")
    print(f"figure           : {figure_path.resolve()}")
    return 0


def _plot_svm_predictions(
    records: list[dict], out_path: Path, predicted_string: str, tag: str
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(records)
    fig, axes = plt.subplots(2, n, figsize=(1.5 * n, 4.6))
    axes = np.atleast_2d(axes)
    for i, record in enumerate(records):
        axes[0, i].imshow(ds.load_gray(record["_gray_path"]), cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(f"#{record['index']}\n{record['source_file']}", fontsize=7)
        axes[1, i].imshow(ds.load_gray(record["_binary_path"]), cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_title(f"pred {record['predicted_character']}", fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"Task 7-2 SVM baseline ({tag})\nFigure 1 inference on Task 6 crops "
        f"(INFERENCE ONLY - not training data)\npredicted string: {predicted_string}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
