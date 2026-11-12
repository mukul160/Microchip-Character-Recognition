"""Command-line training entry point for the Task 7-2 MLP.

Responsibilities
  * read the shared Task 7-1 ``split.csv`` (and refuse to run if it fails
    verification, so a broken split cannot silently produce results);
  * build the selected preprocessing pipeline;
  * optionally carve a validation subset out of the TRAINING side only;
  * train, record the history, the configuration, the timings and the parameter
    count;
  * write a checkpoint that contains everything inference needs, including the
    exact preprocessing configuration.

Figure 1 / Task 6 crops are never read by this script.  Training data comes only
from ``dataset_2026`` rows marked ``train`` in the shared split.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from dataclasses import dataclass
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
import torch.nn as nn
from torch.utils.data import DataLoader

import dataset as ds
from dirs import ensure_project_dirs
from labels import CLASS_NAMES, NUM_CLASSES
from model import (
    MLPConfig,
    assert_no_convolution,
    build_model,
    describe_architecture,
    parse_hidden_sizes,
)


# ---------------------------------------------------------------------------
# Experiment record
# ---------------------------------------------------------------------------


@dataclass
class TrainSettings:
    exp_name: str
    stage: str
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    val_fraction: float
    seed: int
    device: str
    num_workers: int
    selection_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "exp_name": self.exp_name,
            "stage": self.stage,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "val_fraction": self.val_fraction,
            "seed": self.seed,
            "device": self.device,
            "num_workers": self.num_workers,
            "selection_source": self.selection_source,
            "optimizer": "Adam",
            "loss": "CrossEntropyLoss",
        }


def json_ready(value: Any) -> Any:
    """Make a value JSON-serialisable (tuples, numpy scalars, Paths)."""
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, indent=2)
        handle.write("\n")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_seeds(seed: int) -> None:
    """Seed every generator that affects this run.

    Reproducibility limitation, stated honestly: on CUDA some kernels are not
    bit-exact deterministic even with fixed seeds.  The run records the device
    and the flags below so the limitation is visible in the report rather than
    hidden.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            f"--device {requested} was requested but torch.cuda.is_available() is False. "
            "Use --device cpu, or install a CUDA-enabled PyTorch build."
        )
    return device


def environment_report(device: torch.device) -> dict[str, Any]:
    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "torch_cuda_version": torch.version.cuda,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
    }
    if device.type == "cuda":
        report["gpu_name"] = torch.cuda.get_device_name(device)
        report["gpu_count"] = torch.cuda.device_count()
    return report


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------


def resolve_preprocessing(args: argparse.Namespace) -> tuple[ds.PreprocessConfig, dict[str, Any]]:
    """Turn CLI flags into a concrete, fully recorded preprocessing config."""
    notes: dict[str, Any] = {"threshold_derivation": None}

    threshold = args.threshold
    threshold_source = "none"
    if args.representation == "binary":
        if args.threshold_from_train:
            # Derived from TRAINING images only, so the test set and Figure 1
            # introduce no leakage and no post-hoc tuning.
            threshold = ds.dataset_train_otsu_threshold(
                args.split_file, args.dataset_root, seed=args.seed
            )
            threshold_source = "dataset_train_otsu"
            notes["threshold_derivation"] = (
                "Otsu on a pooled histogram of training-split images only "
                f"({args.seed=})"
            )
        elif threshold is not None:
            threshold_source = "provided"
        else:
            raise SystemExit(
                "representation='binary' needs a threshold: pass --threshold 0.5 "
                "or --threshold-from-train"
            )

    config = ds.PreprocessConfig(
        input_size=args.input_size,
        resize=args.resize,
        representation=args.representation,
        threshold=threshold,
        threshold_source=threshold_source,
        polarity=args.polarity,
        normalization=args.normalization,
    )
    notes["n_features"] = config.n_features
    return config, notes


# ---------------------------------------------------------------------------
# Train / validate loops
# ---------------------------------------------------------------------------


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """One pass over ``loader``.  Trains when ``optimizer`` is given."""
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_items = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for features, targets in loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()

            batch = targets.size(0)
            total_loss += float(loss.item()) * batch
            total_correct += int((logits.argmax(dim=1) == targets).sum().item())
            total_items += batch

    if total_items == 0:
        return float("nan"), float("nan")
    return total_loss / total_items, total_correct / total_items


def make_loader(
    character_dataset: ds.CharacterDataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        character_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        generator=generator if shuffle else None,
        persistent_workers=num_workers > 0,
    )


# ---------------------------------------------------------------------------
# Two-stage protocol helpers
# ---------------------------------------------------------------------------


def load_selection_record(path: str | Path) -> dict[str, Any]:
    """Read a selection-stage experiment record produced by this script.

    Used by the final-retrain stage to take the epoch count E* from the run that
    did the selection, instead of retyping it by hand (a hand-typed value that
    disagrees with the record would silently break the protocol).
    """
    record_path = Path(path).expanduser().resolve()
    if not record_path.is_file():
        raise SystemExit(
            f"selection record not found: {record_path}\n"
            "Run the selection stage first (train.py without --stage final), then "
            "pass its results/experiments/<name>.json here."
        )
    with open(record_path, encoding="utf-8") as handle:
        record = json.load(handle)
    if record.get("stage") not in (None, "selection"):
        raise SystemExit(
            f"{record_path} is a {record.get('stage')!r}-stage record, not a "
            "selection-stage record; E* must come from the selection stage"
        )
    best_epoch = record.get("best_epoch")
    if not best_epoch or int(best_epoch) <= 0:
        raise SystemExit(
            f"{record_path} has no usable best_epoch ({best_epoch!r}); it cannot "
            "supply E*"
        )
    return record


def record_material_hashes(materials_dir: str | Path, max_files: int = 40) -> dict[str, Any]:
    """SHA-256 hashes of the supplied materials, optional provenance for the record.

    Bounded on purpose: the dataset has 7112 files and hashing all of them is
    slow, so a deterministic subset is hashed and the sample size is recorded.
    This is provenance evidence, not an integrity guarantee for every file.
    """
    root = Path(materials_dir).expanduser().resolve()
    payload: dict[str, Any] = {"materials_dir": str(root), "files": {}}
    if not root.is_dir():
        payload["note"] = "materials dir not found"
        return payload

    candidates = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".csv", ".json", ".bmp"}
    )
    step = max(1, len(candidates) // max_files) if candidates else 1
    chosen = candidates[::step][:max_files]
    for path in chosen:
        try:
            payload["files"][str(path.relative_to(root))] = ds.sha256_file(path)
        except OSError as exc:  # pragma: no cover - unreadable file
            payload["files"][str(path.relative_to(root))] = f"unreadable: {exc}"
    payload["n_candidates"] = len(candidates)
    payload["n_hashed"] = len(chosen)
    payload["note"] = (
        f"deterministic subset (every {step}th candidate) hashed; "
        "not an integrity guarantee for all files"
    )
    return payload


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train the Task 7-2 non-CNN MLP on the shared Task 7 train split.\n"
            "\n"
            "Two stages, and they must not be confused:\n"
            "  selection (default) - trains on a fit/validation split carved out\n"
            "      of the official 75% training portion.  Used to choose\n"
            "      preprocessing, architecture and hyperparameters, and to find\n"
            "      the epoch count E*.  Reports validation metrics, never test.\n"
            "  final (--stage final --retrain-from <selection record>) - "
            "re-initialises\n"
            "      the model and trains on ALL of the official 75% for exactly E*\n"
            "      epochs, with no validation split and no early stopping.  This\n"
            "      is the checkpoint that may be evaluated once on the official\n"
            "      25% test set.\n"
            "\n"
            "Implementation defaults are marked as such in README.md; none of "
            "them is an official project requirement."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    data = parser.add_argument_group("data (required)")
    data.add_argument("--split-file", required=True,
                      help="shared Task 7-1 split.csv (this script never creates a split)")
    data.add_argument("--dataset-root", required=True,
                      help="directory containing the seven class folders")

    run = parser.add_argument_group("experiment identity and stage")
    run.add_argument("--exp-name", required=True,
                     help="experiment id, e.g. baseline_gray32; the final-stage "
                          "record gets the _final suffix automatically")
    run.add_argument("--stage", choices=["selection", "final"], default="selection",
                     help="selection = fit/validation selection stage (default); "
                          "final = retrain on the full official 75%% for E* epochs")
    run.add_argument("--retrain-from", default=None,
                     help="selection record JSON supplying E*; required when "
                          "--stage final, ignored otherwise")
    run.add_argument("--models-dir", default="models")
    run.add_argument("--results-dir", default="results")

    pre = parser.add_argument_group("preprocessing (experimental variables)")
    pre.add_argument("--input-size", type=int, default=32,
                     help="input resolution; the dataset is 128x128, this is a "
                          "deliberate experimental reduction, not a requirement")
    pre.add_argument("--resize", choices=ds.RESIZE_MODES, default="direct")
    pre.add_argument("--representation", choices=ds.REPRESENTATIONS, default="gray")
    pre.add_argument("--threshold", type=float, default=None,
                     help="binarisation threshold in [0,1) after polarity alignment")
    pre.add_argument("--threshold-from-train", action="store_true",
                     help="derive the threshold with Otsu on training images only")
    pre.add_argument("--polarity", choices=ds.POLARITY_MODES, default="auto_dark_bg",
                     help="as_is | invert | auto_dark_bg. All modes target the single "
                          "project convention: background = 0, character = 1. "
                          "auto_dark_bg inverts whichever source has a light border, "
                          "which is the dataset (dark-on-light) but not the Task 6 "
                          "crops (bright-on-black)")
    pre.add_argument("--normalization", choices=ds.NORMALIZATIONS, default="unit")

    arch = parser.add_argument_group("MLP architecture (experimental variables)")
    arch.add_argument("--hidden-sizes", default="256",
                      help="comma separated widths, e.g. '256' or '512,256'; "
                           "an empty string means no hidden layer")
    arch.add_argument("--activation", default="relu",
                      choices=["relu", "tanh", "sigmoid", "gelu"])
    arch.add_argument("--dropout", type=float, default=0.0)

    opt = parser.add_argument_group("optimisation (experimental variables)")
    opt.add_argument("--epochs", type=int, default=20,
                     help="selection stage: the epoch budget to search within. "
                          "final stage: ignored, E* comes from --retrain-from")
    opt.add_argument("--batch-size", type=int, default=128)
    opt.add_argument("--learning-rate", type=float, default=1e-3)
    opt.add_argument("--weight-decay", type=float, default=0.0)
    opt.add_argument("--val-fraction", type=float, default=0.1,
                     help="selection stage: fraction of the official 75%% training "
                          "portion held out as the validation subset, used for ALL "
                          "configuration selection. 0 disables it, which is only "
                          "sensible for a smoke test. final stage: forced to 0.")
    opt.add_argument("--seed", type=int, default=42)
    opt.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0")
    opt.add_argument("--num-workers", type=int, default=0)
    opt.add_argument("--no-cache", action="store_true",
                     help="do not keep preprocessed images in memory")
    opt.add_argument("--materials-dir", default="data")
    opt.add_argument("--record-materials", action="store_true",
                     help="SHA-256 the supplied dataset/split/Task 6 materials into "
                          "the record (slow; off by default)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # -- stage resolution -------------------------------------------------
    # The stage decides three things and nothing else: whether a validation
    # subset exists, how many epochs are trained, and what E* is.  Keeping it in
    # one place means the two stages cannot be silently mixed.
    stage = args.stage
    selection_record: dict[str, Any] | None = None
    selection_source: str | None = None

    if stage == "final":
        if not args.retrain_from:
            raise SystemExit(
                "--stage final needs --retrain-from <selection record JSON>, so that "
                "the epoch count E* comes from the run that did the selection "
                "instead of being retyped by hand.\n"
                "Example:\n"
                "  python src/train.py ... --exp-name baseline_gray32 "
                "--stage selection\n"
                "  python src/train.py ... --exp-name baseline_gray32 "
                "--stage final --retrain-from "
                "results/experiments/baseline_gray32.json"
            )
        selection_record = load_selection_record(args.retrain_from)
        selection_source = str(Path(args.retrain_from).expanduser().resolve())
        effective_epochs = int(selection_record["best_epoch"])
        # The final stage deliberately has no validation subset: E* is already
        # fixed, so there is nothing left to select and every training sample
        # should be used.
        if args.val_fraction:
            print(
                f"NOTE: --val-fraction {args.val_fraction} ignored in the final "
                "stage; the final retrain uses the whole official training portion."
            )
        args.val_fraction = 0.0
    else:
        if args.retrain_from:
            print("NOTE: --retrain-from is only used with --stage final; ignoring it.")
        effective_epochs = args.epochs

    set_seeds(args.seed)
    device = resolve_device(args.device)
    env = environment_report(device)
    ensure_project_dirs(args.models_dir, args.results_dir)

    pp_config, pp_notes = resolve_preprocessing(args)
    hidden_sizes = parse_hidden_sizes(args.hidden_sizes)
    mlp_config = MLPConfig(
        n_features=pp_config.n_features,
        hidden_sizes=hidden_sizes,
        activation=args.activation,
        dropout=args.dropout,
        n_classes=NUM_CLASSES,
    )

    print("=" * 72)
    print(f"Task 7-2 MLP training: {args.exp_name}  [stage: {stage}]")
    print("=" * 72)
    print(f"device           : {device}")
    print(f"preprocessing    : {pp_config.to_dict()}")
    print(f"architecture     : {describe_architecture(mlp_config)}")
    print(f"epochs           : {effective_epochs}"
          + (f"  (E* taken from {args.retrain_from})" if stage == "final" else
             "  (search budget; select the best epoch on validation)"))
    if stage == "selection" and args.val_fraction == 0:
        print("WARNING: --val-fraction 0 means the selection stage has no validation "
              "subset. Configuration selection would then have no legitimate "
              "signal. Only use this for a smoke test.")

    # -- data -------------------------------------------------------------
    bundles = ds.make_datasets(
        split_file=args.split_file,
        dataset_root=args.dataset_root,
        config=pp_config,
        val_fraction=args.val_fraction,
        seed=args.seed,
        cache=not args.no_cache,
        # train.py must not even materialise the official test set.
        load_test=False,
    )
    fit_set: ds.CharacterDataset = bundles["fit"]
    val_set: ds.CharacterDataset | None = bundles.get("val")

    print(f"dataset root     : {bundles['dataset_root']}")
    print(f"split root       : {bundles['split_root']}")
    print(f"train rows       : {len(bundles['train_rows'])} "
          f"(fitting on {len(fit_set)}"
          + (f", validating on {len(val_set)}" if val_set else "") + ")")
    # Note deliberately reports the split size WITHOUT loading the official test
    # images: train.py must not even read them.  Only evaluate.py does.
    print(f"test rows        : {len(bundles['test_rows'])} in the shared split "
          f"(not loaded here; only src/evaluate.py reads the test set)")

    loader_kwargs = dict(
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
        device=device,
    )
    train_loader = make_loader(fit_set, shuffle=True, **loader_kwargs)
    val_loader = (
        make_loader(val_set, shuffle=False, **loader_kwargs) if val_set else None
    )

    # -- model ------------------------------------------------------------
    # Freshly constructed for both stages: the final stage must NOT continue from
    # the selection-stage weights, it re-initialises and retrains on all 5334.
    model = build_model(mlp_config)
    assert_no_convolution(model)  # non-CNN guard rail
    model.to(device)
    parameter_count = model.count_parameters()
    print(f"parameters       : {parameter_count:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    settings = TrainSettings(
        exp_name=args.exp_name,
        stage=stage,
        epochs=effective_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        val_fraction=args.val_fraction,
        seed=args.seed,
        device=str(device),
        num_workers=args.num_workers,
        selection_source=selection_source,
    )

    # -- training loop ----------------------------------------------------
    history: list[dict[str, Any]] = []
    best_state: dict[str, Any] | None = None
    best_epoch = -1
    best_metric = -1.0
    epoch_seconds: list[float] = []
    selection_metric_name = "val_accuracy" if val_loader is not None else "train_accuracy"
    training_start = time.perf_counter()

    for epoch in range(1, effective_epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        epoch_time = time.perf_counter() - epoch_start
        epoch_seconds.append(epoch_time)

        record: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_acc, 6),
            "epoch_seconds": round(epoch_time, 3),
        }

        # Model selection uses the TRAINING-side validation subset only.  The
        # official test split is never consulted here, and in the final stage
        # there is no validation subset at all because nothing is being selected.
        if val_loader is not None:
            val_loss, val_acc = run_epoch(model, val_loader, criterion, device, None)
            record["val_loss"] = round(val_loss, 6)
            record["val_accuracy"] = round(val_acc, 6)
            metric = val_acc
        else:
            metric = train_acc

        record["selection_metric"] = selection_metric_name
        history.append(record)
        print(
            f"epoch {epoch:>3}/{effective_epochs}  "
            f"train loss {train_loss:.4f} acc {train_acc:.4f}  "
            + (f"val loss {record['val_loss']:.4f} acc {record['val_accuracy']:.4f}  "
               if val_loader else "")
            + f"{epoch_time:.1f}s"
        )

        if metric > best_metric:
            best_metric = metric
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    total_training_seconds = time.perf_counter() - training_start
    final_epoch_seconds = epoch_seconds[-1] if epoch_seconds else float("nan")
    # Two honest timing numbers:
    #   total       - the whole training command including the first, cold epoch
    #   per-epoch   - steady state, excluding one-off startup costs
    steady_state_per_epoch = (
        float(np.median(epoch_seconds[1:])) if len(epoch_seconds) > 1
        else final_epoch_seconds
    )
    print(
        f"\ntraining finished: {total_training_seconds:.1f}s total, "
        f"best epoch {best_epoch} ({selection_metric_name}={best_metric:.4f})"
    )

    if stage == "selection":
        if best_state is not None:
            model.load_state_dict(best_state)
        print(
            f"selection stage: checkpoint holds the best-validation epoch "
            f"(E* = {best_epoch}). Selection used validation only; the official "
            "test set was not read."
        )
    else:
        # The final model is the one that just trained for E* epochs on all 5334
        # samples.  There is no validation subset, so there is nothing to restore.
        print(
            f"final stage: trained for exactly E* = {effective_epochs} epochs on all "
            f"{len(fit_set)} official training samples, no validation, no early "
            "stopping. This is the checkpoint to evaluate on the test set, once."
        )

    # -- save -------------------------------------------------------------
    models_dir = Path(args.models_dir)
    results_dir = Path(args.results_dir)
    record_name = args.exp_name if stage == "selection" else f"{args.exp_name}_final"
    checkpoint_path = models_dir / f"{record_name}.pt"
    experiment_path = results_dir / "experiments" / f"{record_name}.json"
    history_path = results_dir / "experiments" / f"{record_name}_history.json"

    models_dir.mkdir(parents=True, exist_ok=True)

    materials: dict[str, Any] | None = None
    if args.record_materials:
        materials = record_material_hashes(args.materials_dir)

    checkpoint = {
        "exp_name": args.exp_name,
        "record_name": record_name,
        "stage": stage,
        "model_state_dict": model.state_dict(),
        "mlp_config": mlp_config.to_dict(),
        "preprocess_config": pp_config.to_dict(),
        "class_names": list(CLASS_NAMES),
        "label_order_note": (
            "output index i corresponds to class_names[i]; the order is fixed in "
            "src/labels.py and matches the Task 7-1 split generator"
        ),
        "training": settings.to_dict(),
        "data": {
            "split_file": str(Path(args.split_file).resolve()),
            "dataset_root": str(bundles["dataset_root"]),
            "n_train": len(fit_set),
            "n_val": len(val_set) if val_set else 0,
            "n_test_in_split": len(bundles["test_rows"]),
            "split_report": bundles["split_report"],
        },
        "parameter_count": parameter_count,
        "best_epoch": best_epoch,
        "best_selection_metric": best_metric,
        "epochs_trained": effective_epochs,
        "selection_source": selection_source,
        "environment": env,
        "architecture_summary": model.layer_summary(),
        "checkpoint_role": (
            "SELECTION-STAGE checkpoint: chosen by validation, may be used for "
            "further selection work. Not the final model."
            if stage == "selection" else
            "FINAL checkpoint: retrained on the whole official 75% for E* epochs. "
            "Evaluate this one on the official test set, once."
        ),
        "materials": materials,
    }
    torch.save(checkpoint, checkpoint_path)

    experiment = {
        "exp_name": args.exp_name,
        "record_name": record_name,
        "kind": "mlp",
        "stage": stage,
        "is_final_candidate": stage == "final",
        "preprocess_config": pp_config.to_dict(),
        "preprocess_notes": pp_notes,
        "mlp_config": mlp_config.to_dict(),
        "architecture": describe_architecture(mlp_config),
        "architecture_summary": model.layer_summary(),
        "training": settings.to_dict(),
        "history": history,
        "best_epoch": best_epoch,
        "best_selection_metric": best_metric,
        "selection_metric": selection_metric_name,
        "epochs_trained": effective_epochs,
        "max_val_accuracy": max(
            (h["val_accuracy"] for h in history if "val_accuracy" in h), default=None
        ),
        "max_val_loss": max(
            (h["val_loss"] for h in history if "val_loss" in h), default=None
        ),
        "final_epoch_val_loss": (
            history[-1].get("val_loss") if history else None
        ),
        "parameter_count": parameter_count,
        "timings": {
            "training_total_seconds": round(total_training_seconds, 3),
            "last_epoch_seconds": round(final_epoch_seconds, 3),
            "steady_state_seconds_per_epoch": round(steady_state_per_epoch, 3),
            "timing_note": (
                "wall clock around the epoch loop; the first epoch is cold "
                "(interpreter, data cache, cuDNN autotune) so the median of "
                "epochs 2..N is reported as the steady-state figure"
            ),
        },
        "data": checkpoint["data"],
        "environment": env,
        "checkpoint": str(checkpoint_path),
        "has_validation_subset": val_set is not None,
        "selection_protocol": {
            "primary_metric": "val_accuracy on a validation subset carved out of "
                              "the official 75% training portion",
            "secondary_metric": "val_loss, recorded for convergence and overfitting "
                                "diagnosis (not the primary ordering key)",
            "official_test_used_for_selection": False,
            "figure1_used_for_selection": False,
            "note": (
                "Every configuration comparison for Task 7-2 is made on this "
                "validation signal. The official 25% test set is read only by "
                "src/evaluate.py, after the final configuration is frozen."
            ),
        },
        "leakage_statement": (
            "Training read dataset_2026 rows marked 'train' in the shared split only. "
            "The official test rows were not loaded by this script. Figure 1 / Task 6 "
            "crops were not read and did not influence selection."
        ),
        "materials": materials,
    }
    write_json(experiment_path, experiment)
    write_json(history_path, {"exp_name": args.exp_name, "history": history})

    print(f"checkpoint       : {checkpoint_path.resolve()}")
    print(f"experiment record: {experiment_path.resolve()}")
    print(f"history record   : {history_path.resolve()}")

    if stage == "selection":
        print(
            "\nThis is a SELECTION-stage checkpoint. Compare configurations by "
            "val_accuracy (and val_loss) in the records, for example:\n"
            f"  python src/collect_results.py --results-dir {results_dir.as_posix()} "
            "--stage selection\n"
            "Do NOT run evaluate.py on every configuration: that would turn the "
            "official test set into a selection set.\n"
            "Once the configuration is frozen, retrain it for exactly E* epochs on "
            "the full official training portion:\n"
            f"  python src/train.py --split-file {Path(args.split_file).as_posix()} "
            f"--dataset-root {Path(args.dataset_root).as_posix()} "
            f"--exp-name {args.exp_name} --stage final "
            f"--retrain-from {experiment_path.as_posix()} "
            "<the same preprocessing and architecture flags as this run>"
        )
    else:
        print(
            "\nThis is the FINAL checkpoint. Evaluate it on the official test set "
            "exactly once:\n"
            f"  python src/evaluate.py --checkpoint {checkpoint_path.as_posix()} "
            f"--split-file {Path(args.split_file).as_posix()} "
            f"--dataset-root {Path(args.dataset_root).as_posix()}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
