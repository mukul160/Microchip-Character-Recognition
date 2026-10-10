"""Reading the Task 6 character segmentation output.

Task 6 (Member B) writes one PNG per character plus ``index.csv`` and
``metadata.json``.  Both inference scripts (MLP and SVM) read those artefacts
through this module, so the reading order and the preprocessing contract are
defined once.

These files are Figure 1 derived data: INFERENCE ONLY.  Nothing in this module
may be used to build training sets or to select model settings.

Expected files (see MEMBER_B_RUN_GUIDE.md in the Tasks 5-6 branch):
    index.csv        one row per character, in left-to-right reading order
    char_XX_binary.png          white character on black, 8 px padding
    char_XX_gray_foreground.png masked grayscale foreground
    metadata.json    optional: reference string, ROI geometry, input hashes
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

import dataset as ds

CROP_KINDS = ("binary", "gray_foreground")


def read_task6_index(task6_dir: Path) -> list[dict[str, Any]]:
    """Read index.csv and return the rows in reading order.

    Order comes from the ``index`` column, not from directory listing order, so
    the assembled string keeps the left-to-right order of the chip line.
    """
    task6_dir = Path(task6_dir)
    index_file = task6_dir / "index.csv"
    if not index_file.is_file():
        raise SystemExit(
            f"Task 6 index not found: {index_file}\n"
            "Task 7-2 does not segment the chip image itself. Run Tasks 1-6 first "
            "and point --task6-dir at the directory holding index.csv plus "
            "char_01_binary.png ... In the supplied repository that is\n"
            "  ME5411_Project-member-b-tasks-5-6/ME5411_Project-member-b-tasks-5-6/"
            "data/processed/task6\n"
        )
    rows: list[dict[str, Any]] = []
    with open(index_file, newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            rows.append(dict(raw))
    if not rows:
        raise SystemExit(f"{index_file} contains no rows")
    if "index" not in rows[0]:
        raise SystemExit(f"{index_file} has no 'index' column; cannot recover the order")
    rows.sort(key=lambda r: int(r["index"]))
    return rows


def read_task6_metadata(task6_dir: Path) -> dict[str, Any]:
    meta_file = Path(task6_dir) / "metadata.json"
    if not meta_file.is_file():
        return {}
    with open(meta_file, encoding="utf-8") as handle:
        return json.load(handle)


def resolve_crop_path(task6_dir: Path, row: dict[str, Any], kind: str) -> Path:
    """Find one Task 6 crop.

    ``kind`` is ``"binary"`` or ``"gray_foreground"``.  index.csv stores paths
    relative to the Tasks 5-6 branch root, which is not necessarily where
    --task6-dir points, so the file *name* is the primary key and the stored
    path is only a fallback.
    """
    if kind not in CROP_KINDS:
        raise ValueError(f"kind must be one of {CROP_KINDS}, got {kind!r}")
    task6_dir = Path(task6_dir)
    index = int(row["index"])
    column = "binary_path" if kind == "binary" else "gray_foreground_path"
    candidates: list[Path] = []
    stored = row.get(column)
    if stored:
        candidates.append(task6_dir / Path(stored).name)
        candidates.append(Path(stored))
    candidates.append(task6_dir / f"char_{index:02d}_{kind}.png")
    candidates.append(task6_dir / f"char_{index}_{kind}.png")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit(
        f"missing Task 6 crop for character {index} ({kind}); looked for "
        f"{[str(c) for c in candidates]}"
    )


def load_task6_crops(
    task6_dir: Path,
    preprocessor,
    crop_kind: str = "binary",
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """Load every Task 6 crop in order and apply the model's preprocessing.

    Returns ``(records, images)``.  Each record carries the bookkeeping fields
    (index, file names, the reference character for manual checking, whether the
    crop touched the ROI border) and both crop paths so a figure can display the
    original crops next to the prediction.
    """
    rows = read_task6_index(task6_dir)
    records: list[dict[str, Any]] = []
    images: list[np.ndarray] = []
    for row in rows:
        binary_path = resolve_crop_path(task6_dir, row, "binary")
        gray_path = resolve_crop_path(task6_dir, row, "gray_foreground")
        source = binary_path if crop_kind == "binary" else gray_path
        images.append(preprocessor(ds.load_gray(source)))
        records.append({
            "index": int(row["index"]),
            "source_file": source.name,
            "reference_character": row.get("reference_character"),
            "touches_roi_border": row.get("touches_roi_border"),
            "_binary_path": str(binary_path),
            "_gray_path": str(gray_path),
        })
    return records, images


def reference_comparison(
    predicted_string: str, reference: str | None
) -> dict[str, Any] | None:
    """Compare a predicted string with the known Figure 1 text.

    Reporting only.  This comparison must never influence training, model
    selection or hyperparameter choice.
    """
    if not reference:
        return None
    if len(reference) != len(predicted_string):
        return {
            "reference": reference,
            "predicted": predicted_string,
            "comparable": False,
            "note": "reference and prediction have different lengths",
        }
    matches = [
        predicted == expected
        for predicted, expected in zip(predicted_string, reference)
    ]
    return {
        "reference": reference,
        "predicted": predicted_string,
        "comparable": True,
        "n_characters": len(reference),
        "n_correct": int(sum(matches)),
        "character_accuracy": round(sum(matches) / len(reference), 6),
        "per_position_match": [bool(m) for m in matches],
    }


def plot_predictions(
    records: list[dict[str, Any]],
    out_path: Path,
    predicted_string: str,
    title_prefix: str,
) -> None:
    """Two-row figure: source crops on top, predictions underneath."""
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
        axes[1, i].set_title(
            f"pred {record['predicted_character']}\n"
            f"p={record['confidence']:.2f}",
            fontsize=8,
        )
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"{title_prefix}\nFigure 1 inference on Task 6 crops "
        f"(INFERENCE ONLY - not training data)\npredicted string: {predicted_string}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
