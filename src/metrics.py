"""Shared metrics, timing procedures and figures.

Both the mandatory MLP pipeline and the optional SVM baseline import this
module, so the two methods are scored with identical metric definitions -- which
is what Task 7-3 needs for a fair comparison.

The timing helpers take a plain ``predict_fn(batch) -> labels`` callable rather
than a model object, so the same documented procedure is applied to a PyTorch
MLP and to a scikit-learn estimator.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from labels import CLASS_NAMES, NUM_CLASSES

PredictFn = Callable[[np.ndarray], Sequence[int]]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = NUM_CLASSES
) -> np.ndarray:
    """Row = true class, column = predicted class."""
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for truth, prediction in zip(y_true, y_pred):
        matrix[int(truth), int(prediction)] += 1
    return matrix


def per_class_metrics(matrix: np.ndarray) -> dict[str, dict[str, float]]:
    """Precision, recall, F1 and support per class, derived from the matrix.

    Reported because the interesting question for this task is *which*
    characters get confused; precision and recall separate "never predicted"
    from "predicted too often", which accuracy alone hides.
    """
    metrics: dict[str, dict[str, float]] = {}
    for i, name in enumerate(CLASS_NAMES):
        tp = float(matrix[i, i])
        support = float(matrix[i, :].sum())
        predicted = float(matrix[:, i].sum())
        precision = tp / predicted if predicted > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )
        metrics[name] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": int(support),
            "predicted": int(predicted),
            "correct": int(tp),
        }
    return metrics


def macro_f1(metrics: dict[str, dict[str, float]]) -> float:
    return float(np.mean([m["f1"] for m in metrics.values()]))


def top_confusions(matrix: np.ndarray, k: int = 5) -> list[dict[str, Any]]:
    """The k largest off-diagonal cells: the confusions worth reporting."""
    pairs: list[dict[str, Any]] = []
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if i != j and matrix[i, j] > 0:
                pairs.append({
                    "true": CLASS_NAMES[i],
                    "predicted": CLASS_NAMES[j],
                    "count": int(matrix[i, j]),
                    "share_of_true_class": round(
                        float(matrix[i, j]) / float(matrix[i, :].sum()), 6
                    ),
                })
    pairs.sort(key=lambda p: p["count"], reverse=True)
    return pairs[:k]


def print_report(
    label: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    matrix: np.ndarray,
    per_class: dict[str, dict[str, float]],
) -> float:
    """Print the standard Task 7-2 report and return the accuracy.

    ``label`` names the experiment in the header so a pasted console log can be
    traced back to a record file without guessing.
    """
    accuracy = float((y_true == y_pred).mean())
    if label:
        print(f"\nexperiment       : {label}")
    print(f"overall accuracy : {accuracy:.4f}  "
          f"({int((y_true == y_pred).sum())}/{len(y_true)})")
    print(f"\n{'class':>6} {'support':>8} {'precision':>10} {'recall':>8} {'f1':>8}")
    for name, m in per_class.items():
        print(f"{name:>6} {m['support']:>8} {m['precision']:>10.4f} "
              f"{m['recall']:>8.4f} {m['f1']:>8.4f}")
    print(f"{'macro':>6} {'':>8} {'':>10} {'':>8} {macro_f1(per_class):>8.4f}")

    print("\nconfusion matrix (rows true, columns predicted)")
    print(" " * 8 + "".join(f"{name:>8}" for name in CLASS_NAMES))
    for i, name in enumerate(CLASS_NAMES):
        print(f"{name:>8}" + "".join(f"{int(v):>8}" for v in matrix[i]))

    confusions = top_confusions(matrix)
    if confusions:
        print("\nlargest confusions")
        for pair in confusions:
            print(f"  true {pair['true']} -> predicted {pair['predicted']}: "
                  f"{pair['count']} ({pair['share_of_true_class'] * 100:.2f}% of the "
                  f"true {pair['true']} samples)")
    else:
        print("\nno misclassifications")
    return accuracy


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def time_batched_inference(
    predict_fn: PredictFn,
    features: np.ndarray,
    device: str,
    batch_size: int,
    warmup_batches: int = 5,
    repeats: int = 3,
) -> dict[str, Any]:
    """Time batched prediction with the procedure stated in the output.

    Procedure: the whole feature matrix is predicted ``repeats`` times with a
    fixed batch size, after ``warmup_batches`` untimed batches.  Callers are
    responsible for any device synchronisation, which is why the MLP passes a
    wrapper that synchronises CUDA around the call.
    """
    n_samples = int(features.shape[0])
    batches = [
        features[start:start + batch_size]
        for start in range(0, n_samples, batch_size)
    ]
    n_batches = len(batches)
    warmup = min(warmup_batches, n_batches)
    for i in range(warmup):
        predict_fn(batches[i])

    start = time.perf_counter()
    for _ in range(repeats):
        for batch in batches:
            predict_fn(batch)
    elapsed = time.perf_counter() - start

    per_repeat = elapsed / repeats
    return {
        "mode": "batched",
        "batch_size": batch_size,
        "samples_timed": n_samples,
        "repeats": repeats,
        "warmup_batches": warmup,
        "device": device,
        "seconds_per_repeat": round(per_repeat, 6),
        "ms_per_sample": round(per_repeat / max(1, n_samples) * 1e3, 6),
        "samples_per_second": round(n_samples / per_repeat, 3) if per_repeat else None,
    }


def time_single_sample(
    predict_fn: PredictFn,
    features: np.ndarray,
    device: str,
    n_samples: int,
    warmup: int = 5,
) -> dict[str, Any]:
    """Time batch-size-1 prediction, which is what chip inference does.

    Reported next to the batched figure because deployment on ten separate
    characters is not the same workload as scoring a whole test split.
    """
    n = min(n_samples, int(features.shape[0]))
    rows = [features[i:i + 1] for i in range(n)]
    for i in range(min(warmup, n)):
        predict_fn(rows[i])

    start = time.perf_counter()
    for row in rows:
        predict_fn(row)
    elapsed = time.perf_counter() - start

    return {
        "mode": "single_sample",
        "batch_size": 1,
        "samples_timed": n,
        "warmup_samples": min(warmup, n),
        "device": device,
        "total_seconds": round(elapsed, 6),
        "ms_per_sample": round(elapsed / max(1, n) * 1e3, 6),
        "samples_per_second": round(n / elapsed, 3) if elapsed else None,
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_confusion_matrix(matrix: np.ndarray, out_path: Path, title: str) -> None:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES), labels=list(CLASS_NAMES))
    ax.set_yticks(range(NUM_CLASSES), labels=list(CLASS_NAMES))
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)

    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix, row_totals, out=np.zeros_like(matrix, dtype=np.float64),
        where=row_totals > 0,
    )
    threshold = matrix.max() / 2 if matrix.max() > 0 else 0.5
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            value = matrix[i, j]
            ax.text(j, i, f"{value}\n{normalized[i, j] * 100:.1f}%",
                    ha="center", va="center", fontsize=8,
                    color="white" if value > threshold else "black")
    fig.colorbar(im, ax=ax, label="count (row-normalised % below)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_training_history(history: list[dict[str, Any]], out_path: Path, title: str) -> None:
    if not history:
        return
    plt = _pyplot()
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="train")
    if "val_loss" in history[0]:
        axes[0].plot(epochs, [h["val_loss"] for h in history], marker="s", label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].set_title("loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["train_accuracy"] for h in history], marker="o", label="train")
    if "val_accuracy" in history[0]:
        axes[1].plot(epochs, [h["val_accuracy"] for h in history], marker="s", label="val")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("accuracy")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def save_error_gallery(
    out_path: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    index_to_image: Callable[[int], np.ndarray],
    max_items: int = 24,
) -> int:
    """Show misclassified samples exactly as the model saw them."""
    mistakes = np.where(np.asarray(y_true) != np.asarray(y_pred))[0]
    if mistakes.size == 0:
        return 0
    plt = _pyplot()
    shown = mistakes[:max_items]
    cols = min(8, int(shown.size))
    rows = int(np.ceil(shown.size / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(1.5 * cols, 1.9 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, index in zip(axes, shown):
        ax.imshow(index_to_image(int(index)), cmap="gray", vmin=0, vmax=1)
        ax.set_title(
            f"true {CLASS_NAMES[int(y_true[index])]}\n"
            f"pred {CLASS_NAMES[int(y_pred[index])]}",
            fontsize=8,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[shown.size:]:
        ax.axis("off")
    fig.suptitle(
        f"misclassified official test samples (first {shown.size} of {mistakes.size})",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return int(mistakes.size)


def write_predictions_csv(
    path: Path,
    test_rows: Sequence[Any],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("row_index,split_path,true,predicted,correct\n")
        for index, row in enumerate(test_rows):
            handle.write(
                f"{index},{row.path},{CLASS_NAMES[int(y_true[index])]},"
                f"{CLASS_NAMES[int(y_pred[index])]},"
                f"{int(y_true[index] == y_pred[index])}\n"
            )
