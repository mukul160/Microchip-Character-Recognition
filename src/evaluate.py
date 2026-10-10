"""Evaluate a trained Task 7-2 MLP on the fixed official test split.

Records everything Task 7-3 will need for the CNN-vs-MLP comparison:
overall accuracy, confusion matrix, per-class performance, parameter count,
inference timing under a stated procedure, and the conditions of that timing.

This script only ever reads rows marked ``test`` in the shared split.csv.
Figure 1 / Task 6 crops are not touched here; that is infer_chip.py's job.

Metric definitions live in ``src/metrics.py`` and are shared with the optional
SVM baseline so the two methods are scored identically.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import dataset as ds
import metrics as M
from dirs import ensure_project_dirs
from labels import CLASS_NAMES, NUM_CLASSES
from model import MLPConfig, assert_no_convolution, build_model


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a Task 7-2 checkpoint.

    ``weights_only=False`` is required because the checkpoint deliberately
    carries non-tensor metadata (preprocessing config, split report, training
    settings) that inference needs in order to reproduce the exact pipeline.
    Only checkpoints written by this project should be loaded.
    """
    checkpoint_path = Path(path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    for key in ("model_state_dict", "mlp_config", "preprocess_config", "class_names"):
        if key not in checkpoint:
            raise ValueError(
                f"{checkpoint_path} is missing {key!r}; it does not look like a "
                "Task 7-2 MLP checkpoint written by src/train.py"
            )
    return checkpoint


def rebuild_model(
    checkpoint: dict[str, Any], device: torch.device
) -> tuple[nn.Module, MLPConfig, ds.PreprocessConfig]:
    """Recreate the exact model and preprocessing that the checkpoint used."""
    mlp_config = MLPConfig.from_dict(checkpoint["mlp_config"])
    pp_config = ds.PreprocessConfig.from_dict(checkpoint["preprocess_config"])

    model = build_model(mlp_config)
    assert_no_convolution(model)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    saved_order = list(checkpoint.get("class_names", []))
    if saved_order and saved_order != list(CLASS_NAMES):
        raise ValueError(
            "the checkpoint's class order differs from src/labels.py:\n"
            f"  checkpoint: {saved_order}\n  code      : {list(CLASS_NAMES)}\n"
            "Do not relabel a checkpoint by hand; retrain with the current label order."
        )

    saved_polarity = (checkpoint.get("preprocess_config") or {}).get("polarity")
    if saved_polarity not in ds.POLARITY_MODES:
        raise ValueError(
            f"the checkpoint records polarity {saved_polarity!r}, which is not one of "
            f"{ds.POLARITY_MODES}. Older checkpoints used 'auto_white_bg', a "
            "different convention; retrain rather than reinterpreting the weights."
        )
    return model, mlp_config, pp_config


def assert_final_stage(checkpoint: dict[str, Any], allow_selection: bool) -> None:
    """Refuse to treat a selection-stage checkpoint as the final model.

    The whole point of the two-stage protocol is that the official test set is
    read once, by the frozen model.  Running this script on every selection-stage
    checkpoint would turn the test set into a selection set, so that is blocked by
    default and requires an explicit override.
    """
    stage = checkpoint.get("stage")
    if stage == "final":
        return
    if allow_selection:
        print(
            f"WARNING: this checkpoint is stage={stage!r}, not 'final'. "
            "Evaluating selection-stage checkpoints on the official test set makes "
            "the test set part of selection, which invalidates the final number as "
            "an independent estimate. --allow-selection-stage was given, so the run "
            "continues; do not report this result as the final test accuracy."
        )
        return
    raise SystemExit(
        f"refusing to evaluate a stage={stage!r} checkpoint on the official test "
        "set.\n"
        "The protocol is:\n"
        "  1. run selection-stage training for candidate configurations;\n"
        "  2. choose the configuration and E* from validation metrics only;\n"
        "  3. retrain for E* epochs on the full official 75% with\n"
        "     train.py --stage final --retrain-from <selection record>;\n"
        "  4. evaluate THAT checkpoint here, once.\n"
        "If you really want a test number for a selection-stage checkpoint (for a "
        "smoke test, not for reporting), pass --allow-selection-stage."
    )


# ---------------------------------------------------------------------------
# Torch-specific predictors handed to the shared timing helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    character_dataset: ds.CharacterDataset,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(y_true, y_pred)`` for a whole split."""
    loader = DataLoader(character_dataset, batch_size=batch_size, shuffle=False)
    truths: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    for features, targets in loader:
        logits = model(features.to(device))
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        truths.append(targets.numpy())
    return np.concatenate(truths), np.concatenate(predictions)


def matrix_of(character_dataset: ds.CharacterDataset) -> np.ndarray:
    """All preprocessed samples of a split as one ``(n, n_features)`` array."""
    x, _ = character_dataset.as_matrix()
    return x


def make_predict_fn(
    model: nn.Module, device: torch.device, synchronize: bool
) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap the model so the shared timing helpers can call it on numpy batches.

    CUDA synchronisation happens inside the wrapped call, which is what makes a
    GPU timing meaningful: without it the measurement would only capture kernel
    launch, not execution.
    """

    @torch.no_grad()
    def predict_fn(batch: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(np.asarray(batch, dtype=np.float32)).to(device)
        logits = model(tensor)
        result = logits.argmax(dim=1).cpu().numpy()
        if synchronize:
            torch.cuda.synchronize()
        return result

    return predict_fn


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a Task 7-2 MLP checkpoint on the official test split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True,
                        help="checkpoint written by src/train.py")
    parser.add_argument("--split-file", required=True,
                        help="the same shared split.csv the model was trained on")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="batch size for the primary evaluation pass")
    parser.add_argument("--timing-batch-size", type=int, default=256,
                        help="batch size used for the reported batched timing")
    parser.add_argument("--timing-warmup-batches", type=int, default=5)
    parser.add_argument("--timing-single-samples", type=int, default=256,
                        help="number of samples for the batch-size-1 timing")
    parser.add_argument("--limit-test", type=int, default=None,
                        help="evaluate only the first N test rows (smoke test only)")
    parser.add_argument("--allow-selection-stage", action="store_true",
                        help="permit evaluating a selection-stage checkpoint. This "
                             "puts the official test set into the selection loop, so "
                             "the result must not be reported as the final test "
                             "accuracy. Intended only for smoke tests.")
    parser.add_argument("--tag", default=None,
                        help="output tag; defaults to the checkpoint's experiment name")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from train import environment_report, resolve_device, write_json

    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint)
    assert_final_stage(checkpoint, args.allow_selection_stage)
    model, mlp_config, pp_config = rebuild_model(checkpoint, device)
    tag = args.tag or checkpoint.get("exp_name", "experiment")
    ensure_project_dirs("models", args.results_dir)

    print("=" * 72)
    print(f"Task 7-2 evaluation: {tag}")
    print("=" * 72)
    print(f"checkpoint       : {Path(args.checkpoint).resolve()}")
    print(f"checkpoint stage : {checkpoint.get('stage', 'unknown')}")
    if checkpoint.get("stage") == "final":
        print(f"epochs trained   : {checkpoint.get('epochs_trained')} (E*)")
        print(f"trained on       : {checkpoint.get('data', {}).get('n_train')} samples "
              "(full official 75%)")
    print(f"device           : {device}")
    print(f"preprocessing    : {pp_config.to_dict()}")
    print(f"parameter count  : {model.count_parameters():,}")

    # -- test split -------------------------------------------------------
    rows, split_root = ds.load_split(args.split_file)
    ds_root = ds.resolve_dataset_root(args.dataset_root)
    split_report = ds.verify_split(rows, split_root, ds_root)
    if split_report["problems"]:
        raise SystemExit(
            "the shared split failed verification:\n  - "
            + "\n  - ".join(split_report["problems"])
        )

    test_rows = [r for r in rows if r.split == "test"]
    if args.limit_test is not None:
        test_rows = test_rows[: args.limit_test]
        print(f"WARNING: --limit-test {args.limit_test} - this is a smoke test, "
              "not the official evaluation")
    test_set = ds.CharacterDataset(
        test_rows, ds_root, split_root, pp_config, cache=True, name="test"
    )
    print(f"test samples     : {len(test_set)} (official 25% side of the shared split)")

    # -- accuracy ---------------------------------------------------------
    y_true, y_pred = predict_dataset(model, test_set, device, args.batch_size)
    matrix = M.confusion_matrix(y_true, y_pred)
    per_class = M.per_class_metrics(matrix)
    accuracy = M.print_report(tag, y_true, y_pred, matrix, per_class)

    # -- timing -----------------------------------------------------------
    x_test = matrix_of(test_set)
    synchronize = device.type == "cuda"
    predict_fn = make_predict_fn(model, device, synchronize)
    batched_timing = M.time_batched_inference(
        predict_fn, x_test, str(device), args.timing_batch_size,
        args.timing_warmup_batches,
    )
    single_timing = M.time_single_sample(
        predict_fn, x_test, str(device), args.timing_single_samples
    )
    print(f"\nbatched inference: {batched_timing['ms_per_sample']:.4f} ms/sample "
          f"({batched_timing['samples_per_second']:.1f} samples/s, "
          f"batch {batched_timing['batch_size']}, device {batched_timing['device']})")
    print(f"single-sample    : {single_timing['ms_per_sample']:.4f} ms/sample "
          f"({single_timing['samples_per_second']:.1f} samples/s, "
          f"batch 1, device {single_timing['device']})")

    # -- write ------------------------------------------------------------
    results_dir = Path(args.results_dir)
    figures_dir = results_dir / "figures"
    experiment_path = results_dir / "experiments" / f"{tag}_test.json"
    predictions_path = results_dir / "experiments" / f"{tag}_test_predictions.csv"

    M.plot_confusion_matrix(
        matrix, figures_dir / f"{tag}_confusion_matrix.png",
        f"{tag}: official test confusion matrix (accuracy {accuracy:.4f})",
    )

    history_file = results_dir / "experiments" / f"{tag}_history.json"
    history_available = history_file.is_file()
    if history_available:
        with open(history_file, encoding="utf-8") as handle:
            history = json.load(handle).get("history", [])
        M.plot_training_history(
            history, figures_dir / f"{tag}_training_curves.png",
            f"{tag}: training history",
        )

    n_mistakes = M.save_error_gallery(
        figures_dir / f"{tag}_test_errors.png", y_true, y_pred, test_set.raw_image
    )
    M.write_predictions_csv(predictions_path, test_rows, y_true, y_pred)

    result = {
        "kind": "mlp",
        "exp_name": tag,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_stage": checkpoint.get("stage", "unknown"),
        "epochs_trained": checkpoint.get("epochs_trained"),
        "is_reportable_final_result": bool(
            checkpoint.get("stage") == "final" and args.limit_test is None
        ),
        "protocol_note": (
            "This is the single official-test evaluation of a frozen final "
            "checkpoint. Selection of preprocessing, architecture and "
            "hyperparameters used validation metrics only; Figure 1 / Task 6 crops "
            "were not read by this script."
            if checkpoint.get("stage") == "final" else
            "WARNING: this checkpoint is not a final-stage checkpoint. The official "
            "test set has been used outside the frozen-model protocol, so this "
            "number must not be reported as the final test accuracy."
        ),
        "preprocess_config": pp_config.to_dict(),
        "mlp_config": mlp_config.to_dict(),
        "parameter_count": model.count_parameters(),
        "parameter_count_note": (
            "total trainable parameters of the MLP; for the SVM baseline the "
            "comparable quantity is the number of support vectors, which is "
            "recorded in its own result file"
        ),
        "architecture_summary": model.layer_summary(),
        "test_set": {
            "split_file": str(Path(args.split_file).resolve()),
            "n_samples": int(len(y_true)),
            "per_class_support": {
                name: per_class[name]["support"] for name in CLASS_NAMES
            },
            "limited_smoke_test": args.limit_test is not None,
            "split_report": split_report,
        },
        "effectiveness": {
            "accuracy": round(accuracy, 6),
            "n_correct": int((y_true == y_pred).sum()),
            "macro_f1": round(M.macro_f1(per_class), 6),
            "per_class": per_class,
            "largest_confusions": M.top_confusions(matrix),
            "confusion_matrix": matrix.tolist(),
            "confusion_matrix_row_order": list(CLASS_NAMES),
            "confusion_matrix_col_order": list(CLASS_NAMES),
        },
        "efficiency": {
            "batched": batched_timing,
            "single_sample": single_timing,
            "timing_conditions": (
                "Timing used the device reported in each block, the stated batch "
                "size, the stated number of warm-up batches and 3 timed repeats, "
                "with CUDA synchronisation inside the timed call when running on a "
                "GPU. Numbers measured on different devices or batch sizes are not "
                "directly comparable."
            ),
        },
        "error_gallery_count": n_mistakes,
        "environment": environment_report(device),
        "figures": {
            "confusion_matrix": str(figures_dir / f"{tag}_confusion_matrix.png"),
            "training_curves": (
                str(figures_dir / f"{tag}_training_curves.png")
                if history_available else None
            ),
            "errors": (
                str(figures_dir / f"{tag}_test_errors.png") if n_mistakes else None
            ),
        },
        "predictions_csv": str(predictions_path),
        "leakage_statement": (
            "Evaluation used only rows marked 'test' in the shared split. Figure 1 "
            "/ Task 6 crops were not read by this script."
        ),
    }

    write_json(experiment_path, result)

    print(f"\nresult record    : {experiment_path.resolve()}")
    print(f"predictions      : {predictions_path.resolve()}")
    print(f"figures          : {figures_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
