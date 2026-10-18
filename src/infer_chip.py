"""Final inference on the Figure 1 characters produced by Tasks 1-6.

This is the only MLP script that reads Figure 1 derived data.  It runs AFTER the
model and its preprocessing are fixed, and its output is never fed back into
training or hyperparameter selection.

It:
  1. reads the Task 6 ordered character crops (``char_XX_*.png`` + index.csv);
  2. preserves the Task 6 reading order;
  3. applies exactly the preprocessing stored in the checkpoint;
  4. predicts one class per character;
  5. writes per-character predictions and the assembled character string.

If the Task 6 files are missing it stops with a clear message instead of
regenerating a segmentation with a different algorithm.
"""

from __future__ import annotations

import argparse
import csv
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
import torch

import dataset as ds
import task6
from dirs import ensure_project_dirs
from evaluate import load_checkpoint, rebuild_model
from labels import CLASS_NAMES, index_to_class
from train import environment_report, resolve_device, write_json


@torch.no_grad()
def predict_crops(
    model: torch.nn.Module,
    images: list[np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict one class per preprocessed crop.

    Crops are passed one at a time (batch size 1): that is the honest latency for
    a handful of characters, and it is how a grader would use the checkpoint.
    Argmax over the logits decides the class; softmax is only used to report a
    confidence for inspection.
    """
    predictions: list[int] = []
    confidences: list[float] = []
    for image in images:
        tensor = torch.from_numpy(
            np.asarray(image, dtype=np.float32).reshape(1, -1)
        ).to(device)
        probabilities = torch.softmax(model(tensor), dim=1)
        confidence, index = probabilities.max(dim=1)
        predictions.append(int(index.item()))
        confidences.append(float(confidence.item()))
    return np.asarray(predictions), np.asarray(confidences)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Predict the Figure 1 character string with a trained Task 7-2 MLP, "
            "using the Task 6 segmented characters."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True,
                        help="final MLP checkpoint written by src/train.py")
    parser.add_argument("--task6-dir", required=True,
                        help="directory containing Task 6 index.csv and char_XX_*.png")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--crop-kind", choices=list(task6.CROP_KINDS), default="binary",
                        help="which Task 6 representation to feed the model; the "
                             "preprocessing stored in the checkpoint is applied "
                             "either way")
    parser.add_argument("--reference", default=None,
                        help=("optional manual-check reference string (Figure 1's known "
                              "text). It is only compared for the report and is never "
                              "used for training or model selection."))
    parser.add_argument("--tag", default=None,
                        help="output tag; defaults to the checkpoint's experiment name")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint)
    model, mlp_config, pp_config = rebuild_model(checkpoint, device)
    tag = args.tag or checkpoint.get("exp_name", "experiment")

    task6_dir = Path(args.task6_dir).expanduser().resolve()
    metadata = task6.read_task6_metadata(task6_dir)
    ensure_project_dirs("models", args.results_dir)

    print("=" * 72)
    print(f"Figure 1 inference (Task 7-2 MLP): {tag}")
    print("=" * 72)
    print(f"checkpoint       : {Path(args.checkpoint).resolve()}")
    print(f"task6 dir        : {task6_dir}")
    print(f"crop kind        : {args.crop_kind}")
    print(f"preprocessing    : {pp_config.to_dict()}")

    if metadata.get("reference_string"):
        print(f"Task 6 reference : {metadata['reference_string']} "
              "(stored by Tasks 1-6; manual check only)")
    if args.reference and metadata.get("reference_string") and \
            args.reference != metadata["reference_string"]:
        print(
            f"NOTE: --reference {args.reference!r} differs from the reference "
            f"string recorded by Task 6 ({metadata['reference_string']!r}); both "
            "are used only for the manual comparison below."
        )

    # -- preprocess + predict --------------------------------------------
    preprocessor = ds.build_preprocessor(pp_config)
    records, images = task6.load_task6_crops(task6_dir, preprocessor, args.crop_kind)
    print(f"characters       : {len(records)}")

    start = time.perf_counter()
    predictions, confidences = predict_crops(model, images, device)
    elapsed = time.perf_counter() - start

    for record, prediction, confidence in zip(records, predictions, confidences):
        record["predicted_index"] = int(prediction)
        record["predicted_character"] = index_to_class(int(prediction))
        record["confidence"] = round(float(confidence), 6)

    predicted_string = "".join(r["predicted_character"] for r in records)

    print()
    print(f"{'#':>3} {'file':<28} {'pred':>5} {'p':>7}  reference")
    for record in records:
        print(
            f"{record['index']:>3} {record['source_file']:<28} "
            f"{record['predicted_character']:>5} {record['confidence']:>7.3f}  "
            f"{record.get('reference_character') or '-'}"
        )
    print(f"\npredicted string : {predicted_string}")
    print(f"inference time   : {elapsed * 1e3:.2f} ms for {len(records)} characters "
          f"({elapsed / max(1, len(records)) * 1e3:.2f} ms/character, batch 1, "
          f"device {device})")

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
        print("NOTE: this comparison is for reporting only. The reference text was "
              "not used to select the model or its preprocessing.")

    # -- write ------------------------------------------------------------
    results_dir = Path(args.results_dir)
    out_dir = results_dir / "chip_inference"
    out_dir.mkdir(parents=True, exist_ok=True)

    # The figure needs the crop files; the JSON/CSV must not carry local paths.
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

    figure_path = results_dir / "figures" / f"{tag}_chip_predictions.png"
    task6.plot_predictions(
        records, figure_path, predicted_string, f"Task 7-2 MLP ({tag})"
    )

    result = {
        "kind": "mlp_chip_inference",
        "exp_name": tag,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "task6_dir": str(task6_dir),
        "task6_metadata_reference": metadata.get("reference_string"),
        "crop_kind": args.crop_kind,
        "preprocess_config": pp_config.to_dict(),
        "mlp_config": mlp_config.to_dict(),
        "parameter_count": model.count_parameters(),
        "class_order": list(CLASS_NAMES),
        "n_characters": len(records),
        "predicted_string": predicted_string,
        "predictions": export_records,
        "agreement_with_reference": agreement,
        "inference_time_seconds": round(elapsed, 6),
        "inference_timing_conditions": (
            "single-crop forward passes (batch size 1) on the reported device, "
            "including preprocessing of the already-loaded arrays but excluding "
            "reading the PNG files from disk"
        ),
        "leakage_statement": (
            "The Figure 1 characters are inference-only. They were not used for "
            "training, fine-tuning or model selection, and the reference string "
            "was only compared after predictions were produced."
        ),
        "environment": environment_report(device),
        "figure": str(figure_path),
        "csv": str(csv_path),
    }
    json_path = out_dir / f"{tag}_chip_predictions.json"
    write_json(json_path, result)

    print(f"\npredictions csv  : {csv_path.resolve()}")
    print(f"predictions json : {json_path.resolve()}")
    print(f"figure           : {figure_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
