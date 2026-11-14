"""Redraw the two Subtask 7-2 confusion matrices for the report, with print-size fonts.

The matrices are read from the stored official-test records; nothing is recomputed:
    results/experiments/pre_pad32_test.json     (MLP)
    results/experiments/svm_hog32_tuned.json    (SVM on HOG)

Writes report_figs/T7_2_03_mlp_confusion_matrix.png and
report_figs/T7_2_SVM_02_confusion_matrix.png.

    python src/plot_report_confusions.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["0", "4", "7", "8", "A", "D", "H"]
FIGURES = [
    ("results/experiments/pre_pad32_test.json", "MLP", "T7_2_03_mlp_confusion_matrix.png"),
    ("results/experiments/svm_hog32_tuned.json", "SVM on HOG", "T7_2_SVM_02_confusion_matrix.png"),
]


def plot(matrix: np.ndarray, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.9))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            value = int(matrix[i, j])
            ax.text(j, i, str(value), ha="center", va="center", fontsize=12,
                    color="white" if value > matrix.max() / 2 else ("black" if value else "#bbbbbb"))
    ax.set_xticks(range(len(CLASSES)), CLASSES, fontsize=12)
    ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=12)
    ax.set_xlabel("predicted", fontsize=12)
    ax.set_ylabel("true", fontsize=12)
    ax.set_title(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    for record, name, png in FIGURES:
        effectiveness = json.loads((ROOT / record).read_text())["effectiveness"]
        matrix = np.asarray(effectiveness["confusion_matrix"])
        order = effectiveness.get("confusion_matrix_row_order") or CLASSES
        if [str(c) for c in order] != CLASSES:
            raise SystemExit(f"{record}: unexpected class order {order}")
        errors = int(matrix.sum() - np.trace(matrix))
        accuracy = np.trace(matrix) / matrix.sum()
        out = ROOT / "report_figs" / png
        plot(matrix, f"{name}: {accuracy * 100:.2f} %, {errors} errors", out)
        print(f"{name:10s} accuracy {accuracy:.6f}, errors {errors} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
