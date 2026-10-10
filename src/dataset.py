"""Dataset, split verification, data audit and configurable preprocessing.

This module is the only place that knows
  * where ``dataset_2026`` lives,
  * how the shared Task 7 ``split.csv`` is read and validated,
  * how a character image is turned into something an MLP can consume.

Nothing here depends on the CNN branch.  The MLP pipeline imports this module;
the optional SVM baseline imports it too, so both see identical features.

Two data sources are involved and they must not be confused:

``dataset_2026`` (``<dataset-root>/<class>/<image>``)
    The seven class folders of the official dataset.  Training and the official
    test evaluation use this, and only the rows of ``split.csv``.

Task 6 outputs (``<task6-dir>/char_XX_*.png``)
    The ten characters segmented from Figure 1.  These are INFERENCE ONLY.
    They are never selected for training, never added to the split, and never
    used to choose hyperparameters.

Single input convention
-----------------------
Every image that reaches a classifier passes through :class:`Preprocessor`,
which normalizes all sources to ONE convention:

    background = 0   (dark)
    character / foreground = 1   (bright)

This is the single source of truth for four things that used to be able to drift
apart, and now cannot:

1. **polarity** - ``auto_dark_bg`` inverts whatever has a light border, so both
   the dataset images (dark character on light background) and the Task 6 crops
   (white character on black background) come out dark-background/bright-glyph;
2. **foreground/background numerics** - background is 0 and foreground is 1;
3. **binary representation** - after the polarity step the glyph is the bright
   part, so binarisation is ``pixel > threshold`` and yields foreground = 1,
   background = 0;
4. **padding** - ``aspect_pad`` fills with the background value, which is 0 *by
   construction*.  There is deliberately no ``pad_value`` setting: a second
   independent convention is exactly what allowed padding to disagree with
   polarity in the first place.

Normalization (``unit`` / ``zero_mean``) is applied AFTER padding, so the padding
value always refers to the [0, 1] intensity scale, never to a normalized scale.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:  # Pillow is a mandatory dependency, but give a clear message if absent.
    from PIL import Image
except ImportError as exc:  # pragma: no cover - environment problem
    raise SystemExit(
        "Pillow is required (pip install -r requirements.txt)"
    ) from exc

from labels import CLASS_NAMES, NUM_CLASSES, class_to_index

IMAGE_SUFFIXES = {".png", ".bmp", ".jpg", ".jpeg"}

# ---------------------------------------------------------------------------
# Preprocessing configuration
# ---------------------------------------------------------------------------

RESIZE_MODES = ("direct", "aspect_pad")
REPRESENTATIONS = ("gray", "binary")
POLARITY_MODES = ("as_is", "invert", "auto_dark_bg")
NORMALIZATIONS = ("unit", "zero_mean")

# The single input convention.  See the module docstring; these constants exist so
# the convention is stated once instead of being re-typed (and re-guessed) in
# several places.
BACKGROUND_VALUE = 0.0
FOREGROUND_VALUE = 1.0

# Candidate input resolutions.  These are EXPERIMENTAL choices of this
# implementation, NOT official project requirements.  Task 7 explicitly asks for
# a preprocessing investigation, so the resolution is a variable, not a constant.
CANDIDATE_INPUT_SIZES: tuple[int, ...] = (32, 64)


@dataclass
class PreprocessConfig:
    """A fully explicit description of one preprocessing pipeline.

    Every value is recorded in the experiment JSON and stored inside the model
    checkpoint, so training, evaluation and Figure 1 inference cannot silently
    disagree about preprocessing.

    Defaults are *implementation defaults* chosen to be cheap and simple, not
    official requirements.

    There is no padding setting on purpose.  Padding is not an experimental
    variable: it is the background, which this pipeline fixes at 0.  Keeping it
    out of the configuration removes the possibility of a padding value that
    disagrees with the polarity convention.
    """

    input_size: int = 32
    resize: str = "direct"           # "direct" | "aspect_pad"
    representation: str = "gray"     # "gray" | "binary"
    threshold: float | None = None   # grey level in [0, 1); required if binary
    threshold_source: str = "none"   # "none" | "provided" | "dataset_train_otsu"
    polarity: str = "auto_dark_bg"   # "as_is" | "invert" | "auto_dark_bg"
    normalization: str = "unit"      # "unit" | "zero_mean"

    def __post_init__(self) -> None:
        if self.input_size <= 0:
            raise ValueError(f"input_size must be positive, got {self.input_size}")
        if self.resize not in RESIZE_MODES:
            raise ValueError(f"resize must be one of {RESIZE_MODES}")
        if self.representation not in REPRESENTATIONS:
            raise ValueError(f"representation must be one of {REPRESENTATIONS}")
        if self.polarity not in POLARITY_MODES:
            raise ValueError(
                f"polarity must be one of {POLARITY_MODES}. "
                "The mode formerly named 'auto_white_bg' is now 'auto_dark_bg'; "
                "there is deliberately no deprecated alias, because the two names "
                "describe opposite conventions."
            )
        if self.normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}")
        if self.representation == "binary" and self.threshold is None:
            raise ValueError(
                "representation='binary' needs a threshold; either pass --threshold "
                "or use --threshold-from-train to derive it from the training split"
            )

    @property
    def n_features(self) -> int:
        return self.input_size * self.input_size

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PreprocessConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


# ---------------------------------------------------------------------------
# Small image helpers (numpy only: no OpenCV, no torch)
# ---------------------------------------------------------------------------


def load_gray(path: str | Path) -> np.ndarray:
    """Load an image as a 2-D float64 array in [0, 1]."""
    with Image.open(path) as img:
        arr = np.asarray(img.convert("L"), dtype=np.float64) / 255.0
    if arr.ndim != 2:
        raise ValueError(f"expected a single-channel image, got shape {arr.shape}")
    return arr


def otsu_threshold(values: np.ndarray, n_bins: int = 256) -> float:
    """Otsu's threshold of the grey levels in ``values``.

    Own implementation (no OpenCV): build a histogram, then search the cut that
    maximises the between-class variance.  The between-class term is written in
    the exact integer form

        w0 * w1 * (mu0 - mu1)**2,   mu = intensity sum / weight

    and scaled by ``total**2 / (w0 * w1)``, which is a positive constant for a
    given candidate cut and therefore does not change the arg-max while avoiding
    the numerical drift of accumulating float means over a large image.

    ``values`` is expected in [0, 1]; the returned threshold is in [0, 1).
    """
    flat = np.asarray(values, dtype=np.float64).ravel()
    if flat.size == 0:
        raise ValueError("cannot compute an Otsu threshold of an empty array")
    counts, _ = np.histogram(flat, bins=n_bins, range=(0.0, 1.0))
    counts = counts.astype(np.int64)

    levels = np.arange(n_bins, dtype=np.float64)
    total = counts.sum()
    if total == 0:
        raise ValueError("cannot compute an Otsu threshold of an all-empty histogram")

    weight0 = np.cumsum(counts)                      # pixels in [0, t]
    sum0 = np.cumsum(counts * levels)                # their intensity sum
    weight1 = total - weight0
    sum1 = sum0[-1] - sum0

    valid = (weight0 > 0) & (weight1 > 0)
    score = np.zeros(n_bins, dtype=np.float64)
    # sum0 * weight1 - sum1 * weight0 == weight0 * weight1 * (mu0 - mu1)
    diff = sum0 * weight1 - sum1 * weight0
    with np.errstate(divide="ignore", invalid="ignore"):
        score[valid] = (diff[valid] ** 2) / (weight0[valid] * weight1[valid])

    t_index = int(np.argmax(score))
    # Histogram bin index t_index covers [t_index/n_bins, (t_index+1)/n_bins).
    # Return the upper edge so that a pixel exactly equal to the reported
    # threshold is classified as background, i.e. foreground is "> threshold".
    return (t_index + 1) / n_bins


def _resize_direct(img: np.ndarray, size: int) -> np.ndarray:
    """Plain resize to ``size`` x ``size`` (aspect ratio NOT preserved)."""
    pil = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8))
    pil = pil.resize((size, size), resample=Image.BILINEAR)
    return np.asarray(pil, dtype=np.float64) / 255.0


def _resize_aspect_pad(img: np.ndarray, size: int) -> np.ndarray:
    """Scale by a single factor so the whole image fits, then centre-pad.

    The source aspect ratio is preserved.  The canvas is filled with
    :data:`BACKGROUND_VALUE`, i.e. the background, by construction - not with a
    caller-supplied value that could contradict the polarity convention.
    """
    h, w = img.shape
    scale = min(size / h, size / w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    pil = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8))
    pil = pil.resize((new_w, new_h), resample=Image.BILINEAR)
    resized = np.asarray(pil, dtype=np.float64) / 255.0

    canvas = np.full((size, size), BACKGROUND_VALUE, dtype=np.float64)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


class Preprocessor:
    """Apply one :class:`PreprocessConfig` to a single image.

    Deterministic and stateless apart from the configuration (plus the Otsu
    threshold that may be baked into it), so the identical object can be used
    for training, for the official test set and for Figure 1 inference.

    Output convention, always: ``background = 0``, ``character/foreground = 1``.
    """

    def __init__(self, config: PreprocessConfig) -> None:
        self.config = config

    # -- polarity ---------------------------------------------------------
    @staticmethod
    def border_median(img: np.ndarray) -> float:
        """Median of the 1-pixel border ring.

        The ring is background in both sources (the dataset images and the Task 6
        crops), which is what makes it a usable polarity statistic.  Exposed as a
        method so the audit code and the preprocessor cannot use two different
        definitions of "the border".
        """
        ring = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]])
        return float(np.median(ring))

    def _apply_polarity(self, img: np.ndarray) -> np.ndarray:
        """Return the image as dark background / bright character."""
        mode = self.config.polarity
        if mode == "as_is":
            # The caller asserts the source is already dark background.
            return img
        if mode == "invert":
            return FOREGROUND_VALUE + BACKGROUND_VALUE - img
        if mode == "auto_dark_bg":
            # The dataset images are dark character on a LIGHT background; the
            # Task 6 crops are a bright character on a BLACK background.  Aligning
            # them means inverting exactly the light-background ones.  A light
            # border ring therefore means "invert".
            if self.border_median(img) >= 0.5:
                return FOREGROUND_VALUE + BACKGROUND_VALUE - img
            return img
        raise ValueError(f"unknown polarity mode {mode!r}")

    # -- main entry point -------------------------------------------------
    def __call__(self, img: np.ndarray) -> np.ndarray:
        """Return a float64 array of shape ``(input_size, input_size)``."""
        cfg = self.config
        out = self._apply_polarity(np.asarray(img, dtype=np.float64))

        if cfg.resize == "direct":
            out = _resize_direct(out, cfg.input_size)
        else:
            out = _resize_aspect_pad(out, cfg.input_size)

        if cfg.representation == "binary":
            assert cfg.threshold is not None  # guaranteed by __post_init__
            # The polarity step guarantees the glyph is the bright part, so
            # foreground is "> threshold" and the result is 1 for foreground and
            # 0 for background - the same convention as the grayscale path.
            out = np.where(
                out > cfg.threshold, FOREGROUND_VALUE, BACKGROUND_VALUE
            ).astype(np.float64)

        return self._normalize(out)

    # -- normalization ----------------------------------------------------
    def _normalize(self, img: np.ndarray) -> np.ndarray:
        """Map the padded [0, 1] image to the model's input scale.

        Applied after padding and after binarisation, so the padding value and the
        background value are always stated on the [0, 1] intensity scale.
        """
        if self.config.normalization == "unit":
            return np.clip(img, 0.0, 1.0)
        if self.config.normalization == "zero_mean":
            # Fixed, documented affine map: x -> 2x - 1, i.e. [0, 1] -> [-1, 1].
            # A fixed map is used instead of a per-image mean/std so that
            # per-image statistics cannot leak differences between the dataset
            # and the Figure 1 crops into the features.
            return 2.0 * np.clip(img, 0.0, 1.0) - 1.0
        raise ValueError(f"unknown normalization {self.config.normalization!r}")


def build_preprocessor(config: PreprocessConfig) -> Preprocessor:
    return Preprocessor(config)


# ---------------------------------------------------------------------------
# Dataset location resolution and verification
# ---------------------------------------------------------------------------


def resolve_dataset_root(dataset_root: str | Path) -> Path:
    """Accept either the folder holding the class folders, or a repo root.

    ``data/dataset_2026`` is NOT present in the supplied repository: the class
    folders sit directly under ``<repo>/data``.  Both shapes are accepted so the
    command line does not have to change if the dataset is later unzipped into
    the documented ``data/dataset_2026/`` location.
    """
    root = Path(dataset_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root does not exist: {root}")

    if all((root / name).is_dir() for name in CLASS_NAMES):
        return root

    nested = root / "dataset_2026"
    if nested.is_dir() and all((nested / name).is_dir() for name in CLASS_NAMES):
        return nested

    missing = [name for name in CLASS_NAMES if not (root / name).is_dir()]
    raise FileNotFoundError(
        f"{root} does not contain the seven class folders "
        f"{list(CLASS_NAMES)} (missing: {missing}). "
        "Point --dataset-root at the directory that contains 0/ 4/ 7/ 8/ A/ D/ H/, "
        "or at data/dataset_2026/ if that is how the zip was extracted."
    )


def list_class_files(dataset_root: Path, class_name: str) -> list[Path]:
    folder = dataset_root / class_name
    if not folder.is_dir():
        raise FileNotFoundError(f"missing class folder: {folder}")
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    return files


def verify_dataset(
    dataset_root: Path,
    expected_per_class: int | None = None,
    expected_size: tuple[int, int] | None = (128, 128),
    sample_checks: int = 200,
) -> dict[str, Any]:
    """Check class folders, counts, image modes and dimensions.

    Returns a report dictionary.  ``problems`` collects anything that would make
    the dataset unusable or different from what the project documents claim.
    """
    report: dict[str, Any] = {
        "dataset_root": str(dataset_root),
        "classes": list(CLASS_NAMES),
        "counts": {},
        "modes": {},
        "sizes": {},
        "problems": [],
        "warnings": [],
    }
    total = 0
    for name in CLASS_NAMES:
        files = list_class_files(dataset_root, name)
        report["counts"][name] = len(files)
        total += len(files)
    report["total"] = total

    if expected_per_class is not None:
        for name, count in report["counts"].items():
            if count != expected_per_class:
                report["problems"].append(
                    f"class {name}: {count} images, project notes say {expected_per_class}"
                )

    # Per-class counts must agree, otherwise accuracy is not a fair metric.
    distinct = sorted(set(report["counts"].values()))
    if len(distinct) > 1:
        report["problems"].append(f"class counts are not balanced: {report['counts']}")

    # Inspect a bounded sample for mode / size instead of reading all 7112 files.
    checked = 0
    for name in CLASS_NAMES:
        files = list_class_files(dataset_root, name)
        step = max(1, len(files) // max(1, sample_checks // NUM_CLASSES))
        for path in files[::step]:
            try:
                with Image.open(path) as img:
                    mode = img.mode
                    size = img.size  # (width, height)
            except Exception as exc:  # noqa: BLE001 - report, do not crash
                report["problems"].append(f"unreadable image {path}: {exc}")
                continue
            checked += 1
            report["modes"][mode] = report["modes"].get(mode, 0) + 1
            report["sizes"][f"{size[0]}x{size[1]}"] = (
                report["sizes"].get(f"{size[0]}x{size[1]}", 0) + 1
            )
            if expected_size is not None and size != expected_size:
                report["problems"].append(
                    f"{path.name}: size {size} != expected {expected_size}"
                )
    report["images_sampled"] = checked

    if len(report["sizes"]) > 1:
        report["warnings"].append(
            f"more than one image size found: {report['sizes']}"
        )
    if len(report["modes"]) > 1:
        report["warnings"].append(f"more than one image mode found: {report['modes']}")
    return report


# ---------------------------------------------------------------------------
# Shared split
# ---------------------------------------------------------------------------


@dataclass
class SplitRow:
    path: str          # relative to the repository root that owns split.csv
    label: str
    split: str         # "train" | "test"


def find_split_file(explicit: str | Path) -> Path:
    """Return the shared split.csv, failing loudly if it is not there."""
    path = Path(explicit).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"shared split file not found: {path}\n"
            "Task 7-2 must use the SAME split as Task 7-1. The supplied split is\n"
            "  ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/"
            "data/splits/split.csv\n"
            "or regenerate it with that branch's src/make_split.py. "
            "A different split must not be created here."
        )
    return path


def load_split(split_file: str | Path) -> tuple[list[SplitRow], Path]:
    """Read split.csv and return (rows, repository root that owns it).

    The stored paths are relative to the repository root of the branch that
    generated the split, so the root is inferred from the file location
    (``<root>/data/splits/split.csv`` -> ``<root>``).
    """
    path = find_split_file(split_file)
    rows: list[SplitRow] = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "label", "split"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns {sorted(missing)}")
        for raw in reader:
            rows.append(
                SplitRow(
                    path=raw["path"].strip(),
                    label=raw["label"].strip(),
                    split=raw["split"].strip(),
                )
            )
    if not rows:
        raise ValueError(f"{path} contains no rows")

    # <root>/data/splits/split.csv -> <root>; fall back to the file's parent.
    root = path.parent.parent.parent if path.parent.name == "splits" else path.parent
    return rows, root


def verify_split(
    rows: Sequence[SplitRow],
    split_root: Path,
    dataset_root: Path,
) -> dict[str, Any]:
    """Check the split the MLP is about to use.

    Checks performed:
      * only the seven known labels appear;
      * only "train"/"test" appear;
      * no path is listed twice (so no train/test leak by duplication);
      * every listed file exists and is readable from the dataset root;
      * the class in the path matches the label column;
      * per-class counts and the overall ratio.
    """
    report: dict[str, Any] = {
        "split_root": str(split_root),
        "dataset_root": str(dataset_root),
        "rows": len(rows),
        "per_class": {},
        "problems": [],
        "warnings": [],
    }

    unknown_labels = sorted({r.label for r in rows} - set(CLASS_NAMES))
    if unknown_labels:
        report["problems"].append(f"unknown labels in split: {unknown_labels}")
    bad_split = sorted({r.split for r in rows} - {"train", "test"})
    if bad_split:
        report["problems"].append(f"unexpected split values: {bad_split}")

    seen: Counter[str] = Counter()
    duplicates: list[str] = []
    for row in rows:
        seen[row.path] += 1
    duplicates = [p for p, n in seen.items() if n > 1]
    if duplicates:
        report["problems"].append(
            f"{len(duplicates)} duplicate paths (possible train/test leak), "
            f"e.g. {duplicates[:3]}"
        )

    counter: Counter[tuple[str, str]] = Counter((r.label, r.split) for r in rows)
    for name in CLASS_NAMES:
        report["per_class"][name] = {
            "train": counter[(name, "train")],
            "test": counter[(name, "test")],
        }
    n_train = sum(r.split == "train" for r in rows)
    n_test = sum(r.split == "test" for r in rows)
    report["n_train"] = n_train
    report["n_test"] = n_test
    report["train_fraction"] = n_train / len(rows) if rows else 0.0

    if n_test == 0 or n_train == 0:
        report["problems"].append("split has an empty train or test side")

    distinct = sorted(len(v) for v in (
        {n for n in (pc["train"], pc["test"])} for pc in report["per_class"].values()
    ))
    train_counts = {pc["train"] for pc in report["per_class"].values()}
    test_counts = {pc["test"] for pc in report["per_class"].values()}
    if len(train_counts) > 1 or len(test_counts) > 1:
        report["warnings"].append(
            "classes are not equally represented in the split: "
            f"train {sorted(train_counts)}, test {sorted(test_counts)}"
        )
    del distinct

    # Resolve every path.  split.csv paths are relative to the branch that owns
    # the split; the dataset may live elsewhere, so try the dataset root too.
    missing: list[str] = []
    for row in rows:
        candidates = [split_root / row.path, dataset_root / row.path]
        # Also accept "data/<class>/<file>" stored under a dataset root that
        # already ends in ".../data".
        if row.path.startswith("data/"):
            candidates.append(dataset_root / row.path[len("data/"):])
        if not any(c.is_file() for c in candidates):
            missing.append(row.path)
    if missing:
        report["problems"].append(
            f"{len(missing)} split entries could not be resolved, e.g. {missing[:3]}"
        )

    label_mismatch = [
        r.path for r in rows
        if len(r.path.split("/")) >= 2 and r.path.split("/")[1] != r.label
    ]
    if label_mismatch:
        report["problems"].append(
            f"{len(label_mismatch)} split entries have a folder/label mismatch, "
            f"e.g. {label_mismatch[:3]}"
        )

    return report


def resolve_image_path(row: SplitRow, split_root: Path, dataset_root: Path) -> Path:
    """Resolve one split row to a real file on disk."""
    candidates = [split_root / row.path, dataset_root / row.path]
    if row.path.startswith("data/"):
        candidates.append(dataset_root / row.path[len("data/"):])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"cannot resolve split entry {row.path!r}")


# ---------------------------------------------------------------------------
# Selection helpers
# ---------------------------------------------------------------------------

DEFAULT_TEST_SEED = 12345


def select_rows(
    rows: Sequence[SplitRow],
    split_name: str,
    limit: int | None = None,
    shuffle_seed: int | None = None,
) -> list[SplitRow]:
    """Pick the rows of one side of the split, deterministically.

    ``shuffle_seed`` is only used to take a reproducible *sample* (for example a
    bounded number of images when estimating a threshold); the split membership
    itself is never changed here.
    """
    chosen = [r for r in rows if r.split == split_name]
    if shuffle_seed is not None:
        import random

        chosen = list(chosen)
        random.Random(shuffle_seed).shuffle(chosen)
    if limit is not None:
        chosen = chosen[:limit]
    return chosen


def holdout_train_validation(
    train_rows: Sequence[SplitRow],
    val_fraction: float,
    seed: int = 42,
) -> tuple[list[SplitRow], list[SplitRow]]:
    """Split the TRAINING side into (fit, validation).

    Stratified by class and reproducible.  The official test side is never
    touched here: the validation subset is carved out of the training portion
    only, which is what keeps the official 75/25 division intact while still
    allowing a legitimate model-selection signal.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    import random

    by_class: dict[str, list[SplitRow]] = {name: [] for name in CLASS_NAMES}
    for row in train_rows:
        by_class[row.label].append(row)

    fit: list[SplitRow] = []
    val: list[SplitRow] = []
    for name in CLASS_NAMES:
        group = sorted(by_class[name], key=lambda r: r.path)
        random.Random(f"{seed}-{name}").shuffle(group)
        n_val = int(round(len(group) * val_fraction))
        val.extend(group[:n_val])
        fit.extend(group[n_val:])
    fit.sort(key=lambda r: r.path)
    val.sort(key=lambda r: r.path)
    return fit, val


# ---------------------------------------------------------------------------
# Torch dataset
# ---------------------------------------------------------------------------


class CharacterDataset:
    """A torch ``Dataset`` over an explicit list of split rows.

    ``torch`` is imported lazily so that the audit/verification code in this
    module can run even in an environment where only numpy and Pillow exist.
    """

    def __init__(
        self,
        rows: Sequence[SplitRow],
        dataset_root: Path,
        split_root: Path,
        config: PreprocessConfig,
        cache: bool = True,
        name: str = "dataset",
    ) -> None:
        self.rows = list(rows)
        self.dataset_root = Path(dataset_root)
        self.split_root = Path(split_root)
        self.config = config
        self.name = name
        self._cache: list[np.ndarray] | None = [] if cache else None
        self._paths = [
            resolve_image_path(row, self.split_root, self.dataset_root)
            for row in self.rows
        ]
        if not self._paths:
            raise ValueError(f"{name}: no rows selected")

    def __len__(self) -> int:
        return len(self.rows)

    def label_counts(self) -> dict[str, int]:
        counter = Counter(row.label for row in self.rows)
        return {name: counter.get(name, 0) for name in CLASS_NAMES}

    def raw_image(self, index: int) -> np.ndarray:
        """Preprocessed 2-D array, before flattening (used by the audit plots)."""
        if self._cache is not None and self._cache:
            if len(self._cache) > index and self._cache[index] is not None:
                return self._cache[index]
        img = load_gray(self._paths[index])
        return Preprocessor(self.config)(img)

    def __getitem__(self, index: int):
        import torch

        if self._cache is not None and self._cache:
            if len(self._cache) > index and self._cache[index] is not None:
                features = self._cache[index].reshape(-1)
            else:
                features = self.raw_image(index).reshape(-1)
                self._cache[index] = features.reshape(
                    self.config.input_size, self.config.input_size
                )
        else:
            features = self.raw_image(index).reshape(-1)

        label = class_to_index(self.rows[index].label)
        return (
            torch.from_numpy(np.asarray(features, dtype=np.float32)),
            torch.tensor(label, dtype=torch.long),
        )

    def as_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """Whole split as ``(X, y)`` float32 arrays (used by the SVM baseline).

        ``X`` is flattened: ``(n, input_size * input_size)``.
        """
        n = len(self.rows)
        x = np.empty((n, self.config.n_features), dtype=np.float32)
        y = np.empty(n, dtype=np.int64)
        for i in range(n):
            x[i] = self.raw_image(i).reshape(-1).astype(np.float32)
            y[i] = class_to_index(self.rows[i].label)
        return x, y

    def raw_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """Whole split as ``(images, y)`` with images shaped ``(n, size, size)``.

        Used by feature extractors that need the 2-D image (HOG) rather than a
        flat vector.
        """
        n = len(self.rows)
        size = self.config.input_size
        images = np.empty((n, size, size), dtype=np.float32)
        y = np.empty(n, dtype=np.int64)
        for i in range(n):
            images[i] = self.raw_image(i).astype(np.float32)
            y[i] = class_to_index(self.rows[i].label)
        return images, y

    def class_names(self) -> tuple[str, ...]:
        return CLASS_NAMES


def make_datasets(
    split_file: str | Path,
    dataset_root: str | Path,
    config: PreprocessConfig,
    val_fraction: float = 0.0,
    seed: int = 42,
    cache: bool = True,
    load_test: bool = True,
) -> dict[str, Any]:
    """Convenience constructor used by train/evaluate.

    Returns a dict with the resolved roots, the raw split rows and the
    ``CharacterDataset`` objects that the caller needs.

    ``load_test=False`` skips materialising the official test set entirely.  The
    training script uses it so that training cannot even read the test images:
    only ``evaluate.py`` loads them, and only after the configuration is frozen.
    The test-row *counts* remain available in ``test_rows`` either way.
    """
    rows, split_root = load_split(split_file)
    ds_root = resolve_dataset_root(dataset_root)
    split_report = verify_split(rows, split_root, ds_root)
    if split_report["problems"]:
        raise RuntimeError(
            "the shared split failed verification:\n  - "
            + "\n  - ".join(split_report["problems"])
        )

    train_rows = [r for r in rows if r.split == "train"]
    test_rows = [r for r in rows if r.split == "test"]

    datasets: dict[str, Any] = {
        "split_root": split_root,
        "dataset_root": ds_root,
        "split_report": split_report,
        "rows": rows,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "config": config,
    }

    if val_fraction > 0:
        fit_rows, val_rows = holdout_train_validation(train_rows, val_fraction, seed)
        datasets["fit_rows"] = fit_rows
        datasets["val_rows"] = val_rows
        datasets["fit"] = CharacterDataset(
            fit_rows, ds_root, split_root, config, cache=cache, name="fit"
        )
        datasets["val"] = CharacterDataset(
            val_rows, ds_root, split_root, config, cache=cache, name="val"
        )
    else:
        datasets["fit_rows"] = train_rows
        datasets["fit"] = CharacterDataset(
            train_rows, ds_root, split_root, config, cache=cache, name="train"
        )

    datasets["test"] = (
        CharacterDataset(test_rows, ds_root, split_root, config, cache=cache, name="test")
        if load_test else None
    )
    return datasets


# ---------------------------------------------------------------------------
# Otsu threshold from the training split only
# ---------------------------------------------------------------------------


def dataset_train_otsu_threshold(
    split_file: str | Path,
    dataset_root: str | Path,
    sample_limit: int = 400,
    seed: int = 42,
) -> float:
    """Otsu threshold computed on TRAINING images only.

    Pooling the histogram of a bounded, deterministic sample of training images
    gives one global threshold.  It is derived from the training side only, so
    using it for the test set and for Figure 1 introduces no test leakage.
    """
    rows, split_root = load_split(split_file)
    ds_root = resolve_dataset_root(dataset_root)
    train_rows = select_rows(rows, "train")
    train_rows = select_rows(
        train_rows, "train", limit=sample_limit, shuffle_seed=seed
    )

    pooled: list[np.ndarray] = []
    per_image = max(1, sample_limit // NUM_CLASSES)
    per_class: dict[str, int] = {name: 0 for name in CLASS_NAMES}
    for row in train_rows:
        if per_class[row.label] >= per_image:
            continue
        per_class[row.label] += 1
        path = resolve_image_path(row, split_root, ds_root)
        img = load_gray(path)
        # Pool only images already in the project convention, otherwise the
        # histogram would be smeared by two opposite polarities.  This uses the
        # same border statistic as Preprocessor._apply_polarity.
        if Preprocessor.border_median(img) >= 0.5:
            img = FOREGROUND_VALUE + BACKGROUND_VALUE - img
        pooled.append(img.ravel())

    values = np.concatenate(pooled) if pooled else np.array([], dtype=np.float64)
    return otsu_threshold(values)


# ---------------------------------------------------------------------------
# Data audit
# ---------------------------------------------------------------------------


def audit_dataset(
    split_file: str | Path,
    dataset_root: str | Path,
    output_dir: str | Path,
    task6_dir: str | Path = "",
    samples_per_class: int = 6,
    expected_per_class: int | None = None,
) -> dict[str, Any]:
    """Programmatic audit of the dataset + the Task 6 domain gap.

    Produces
      * ``results/audit_dataset.json``      counts, sizes, modes, intensity stats
      * ``results/figures/audit_classes.png`` one row per class
      * ``results/audit_task6.json``        Task 6 crop geometry/polarity
      * ``results/figures/audit_task6.png`` Task 6 crops for comparison

    The Task 6 part is a domain-gap inspection only.  No Figure 1 sample enters
    the split and no label of Figure 1 is used here.
    """
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # The audit checks the convention on a concrete pipeline.  The defaults are
    # used deliberately: the convention must hold for the default configuration,
    # not only for a hand-tuned one.
    reference_config = PreprocessConfig()

    rows, split_root = load_split(split_file)
    ds_root = resolve_dataset_root(dataset_root)
    split_report = verify_split(rows, split_root, ds_root)
    dataset_report = verify_dataset(
        ds_root, expected_per_class=expected_per_class, expected_size=(128, 128)
    )

    # Per-class intensity statistics from a bounded sample.
    #
    # Two blocks are recorded on purpose:
    #   * "raw_*"  - the source images as stored on disk, so the report can state
    #     what the dataset actually looks like (dark character on light
    #     background);
    #   * "after_preprocessing" - the same images through the project
    #     Preprocessor, which is the only thing the classifier ever sees.  This
    #     block is what proves the convention (background = 0, foreground = 1) is
    #     actually applied, rather than merely asserted in a comment.
    intensity: dict[str, Any] = {}
    for name in CLASS_NAMES:
        files = [r for r in rows if r.label == name and r.split == "train"][:100]
        raw_border, raw_dark, bg_levels, fg_fractions = [], [], [], []
        for row in files:
            img = load_gray(resolve_image_path(row, split_root, ds_root))
            raw_border.append(Preprocessor.border_median(img))
            raw_dark.append(float((img < 0.5).mean()))
            processed = Preprocessor(reference_config)(img)
            fg_fractions.append(float((processed > 0.5).mean()))
            bg_levels.append(Preprocessor.border_median(processed))
        intensity[name] = {
            "n_sampled": len(files),
            "raw_border_median": _round(raw_border),
            "raw_dark_fraction": _round(raw_dark),
            "raw_polarity_note": (
                "raw_border_median well above 0.5 means the stored image has a "
                "light background; raw_dark_fraction is then the character's area "
                "share"
            ),
            "after_preprocessing": {
                "border_median": _round(bg_levels),
                "foreground_fraction": _round(fg_fractions),
                "convention": "background = 0, character/foreground = 1",
            },
        }

    # One explicit pass/fail statement for the whole convention, so a regression
    # cannot hide inside a printed table.
    convention_check = {
        "convention": "background = 0, character/foreground = 1",
        "reference_config": reference_config.to_dict(),
        "expected_background": BACKGROUND_VALUE,
        "expected_foreground": FOREGROUND_VALUE,
        "classes": {},
    }
    for name, stats in intensity.items():
        border = stats["after_preprocessing"]["border_median"]
        ok = border is not None and abs(border["mean"] - BACKGROUND_VALUE) < 0.05
        convention_check["classes"][name] = {
            "preprocessed_border_mean": border["mean"] if border else None,
            "background_is_zero": bool(ok),
        }
    convention_check["passed"] = all(
        c["background_is_zero"] for c in convention_check["classes"].values()
    )

    audit = {
        "dataset": dataset_report,
        "shared_split": split_report,
        "class_intensity": intensity,
        "class_order": list(CLASS_NAMES),
        "convention_check": convention_check,
        "audit_note": (
            "Programmatic audit of dataset_2026 only. Figure 1 / Task 6 crops are "
            "inspected separately for the domain gap and are never trained on."
        ),
    }
    _write_json(output_dir / "audit_dataset.json", audit)
    _plot_class_gallery(
        rows, split_root, ds_root, figures_dir / "audit_classes.png",
        samples_per_class=samples_per_class,
    )

    task6_audit = audit_task6_crops(output_dir=output_dir, figures_dir=figures_dir,task6_dir=task6_dir)
    return {"dataset_audit": audit, "task6_audit": task6_audit}


def audit_task6_crops(
    output_dir: str | Path,
    figures_dir: str | Path,
    task6_dir: str | Path = "",
) -> dict[str, Any]:
    """Inspect the Task 6 crops: geometry, aspect ratio and polarity."""
    output_dir = Path(output_dir)
    figures_dir = Path(figures_dir)
    if not task6_dir:
        return {"skipped": "no --task6-dir given"}
    root = Path(task6_dir).expanduser().resolve()
    index_file = root / "index.csv"
    if not index_file.is_file():
        return {"skipped": f"no index.csv under {root}"}

    entries: list[dict[str, Any]] = []
    with open(index_file, newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            entries.append(raw)
    entries.sort(key=lambda r: int(r["index"]))

    report: dict[str, Any] = {
        "task6_dir": str(root),
        "n_characters": len(entries),
        "crops": [],
        "notes": [],
        "convention": "background = 0, character/foreground = 1",
    }
    reference_config = PreprocessConfig()
    preprocessor = Preprocessor(reference_config)
    for raw in entries:
        name = raw.get("binary_path") or f"char_{int(raw['index']):02d}_binary.png"
        path = root / Path(name).name
        if not path.is_file():
            report["notes"].append(f"missing crop {path}")
            continue
        with Image.open(path) as img:
            w, h = img.size
            mode = img.mode
        arr = load_gray(path)
        border = Preprocessor.border_median(arr)
        processed = preprocessor(arr)
        report["crops"].append({
            "index": int(raw["index"]),
            "reference_character": raw.get("reference_character"),
            "file": path.name,
            "width": w,
            "height": h,
            "aspect": round(w / h, 4),
            "mode": mode,
            "raw_border_median": round(border, 4),
            "raw_foreground_fraction": round(float((arr > 0.5).mean()), 4),
            "raw_inferred_background": (
                "black (bright character)" if border < 0.5
                else "light (dark character)"
            ),
            "after_preprocessing": {
                "border_median": round(Preprocessor.border_median(processed), 4),
                "foreground_fraction": round(float((processed > 0.5).mean()), 4),
            },
            "sample_size_x_y": [processed.shape[1], processed.shape[0]],
        })

    if report["crops"]:
        aspects = [c["aspect"] for c in report["crops"]]
        report["aspect_range"] = [round(min(aspects), 4), round(max(aspects), 4)]
        # Every crop must come out with the same background value after
        # preprocessing, which is the whole point of the included convention check.
        background_ok = all(
            abs(c["after_preprocessing"]["border_median"] - BACKGROUND_VALUE) < 0.05
            for c in report["crops"]
        )
        report["convention_check"] = {
            "expected_background": BACKGROUND_VALUE,
            "expected_foreground": FOREGROUND_VALUE,
            "all_crops_background_is_zero": bool(background_ok),
            "passed": bool(background_ok),
        }
        report["notes"].append(
            "The dataset images are 128x128 with the character filling the frame; "
            "these crops are tight bounding boxes with 8 px of black padding and "
            "are not square. The domain gap in polarity and framing is reported "
            "here, not assumed away."
        )

    _write_json(output_dir / "audit_task6.json", report)
    _plot_task6_gallery(report, root, figures_dir / "audit_task6.png")
    return report


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------


def _round(values: Sequence[float], digits: int = 4) -> Any:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(arr.min()), digits),
        "max": round(float(arr.max()), digits),
        "mean": round(float(arr.mean()), digits),
    }


def _import_pyplot():
    import matplotlib

    matplotlib.use("Agg")  # headless-safe: figures are written to files
    import matplotlib.pyplot as plt

    return plt


def _plot_class_gallery(
    rows: Sequence[SplitRow],
    split_root: Path,
    ds_root: Path,
    out_path: Path,
    samples_per_class: int = 6,
) -> None:
    """Two rows per class: the stored image, and what the classifier sees.

    Showing both is the point: the left half is the dataset as delivered (dark
    character on a light background) and the right half is the same image after
    the project convention has been applied (background = 0, character = 1).  If
    the two halves ever look the same, the polarity step has stopped working.
    """
    plt = _import_pyplot()
    preprocessor = Preprocessor(PreprocessConfig())
    fig, axes = plt.subplots(
        NUM_CLASSES * 2, samples_per_class,
        figsize=(1.5 * samples_per_class, 1.6 * NUM_CLASSES * 2),
    )
    axes = np.atleast_2d(axes)
    for r, name in enumerate(CLASS_NAMES):
        files = [row for row in rows if row.label == name and row.split == "train"]
        files = files[:samples_per_class]
        for c in range(samples_per_class):
            raw_ax = axes[2 * r, c]
            proc_ax = axes[2 * r + 1, c]
            for ax in (raw_ax, proc_ax):
                ax.set_xticks([])
                ax.set_yticks([])
            if c < len(files):
                img = load_gray(resolve_image_path(files[c], split_root, ds_root))
                raw_ax.imshow(img, cmap="gray", vmin=0, vmax=1)
                proc_ax.imshow(preprocessor(img), cmap="gray", vmin=0, vmax=1)
            if c == 0:
                raw_ax.set_ylabel(name, fontsize=12, rotation=0, labelpad=14)
                proc_ax.set_ylabel(f"{name} pre", fontsize=8, rotation=0, labelpad=14)
    fig.suptitle(
        "dataset_2026 training samples - top of each pair: image as stored "
        "(dark character, light background)\n"
        "bottom of each pair: after the project convention "
        "(background = 0, character = 1)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _plot_task6_gallery(report: dict[str, Any], task6_root: Path, out_path: Path) -> None:
    """Two rows: the Task 6 crop as produced, and the convention-aligned result."""
    crops = report.get("crops") or []
    if not crops:
        return
    plt = _import_pyplot()
    preprocessor = Preprocessor(PreprocessConfig())
    n = len(crops)
    fig, axes = plt.subplots(2, n, figsize=(1.5 * n, 4.2))
    axes = np.atleast_2d(axes)
    for i, crop in enumerate(crops):
        img = load_gray(task6_root / crop["file"])
        axes[0, i].imshow(img, cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(
            f"#{crop['index']}\nref {crop['reference_character']}\n"
            f"{crop['width']}x{crop['height']}",
            fontsize=8,
        )
        axes[1, i].imshow(preprocessor(img), cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_title(
            f"bg {crop['after_preprocessing']['border_median']:.2f}", fontsize=8
        )
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "Task 6 crops (Figure 1, INFERENCE ONLY - never trained on)\n"
        "top: crop as produced by Tasks 1-6 (bright character, black background); "
        "bottom: same crop under the project convention (background = 0, character = 1)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# CLI: verify / audit
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify the shared Task 7 split and/or audit the dataset. "
            "Read-only: nothing is written except the audit report when --audit "
            "is used."
        )
    )
    parser.add_argument(
        "--split-file", required=True,
        help="path to the shared Task 7-1 split.csv",
    )
    parser.add_argument(
        "--dataset-root", required=True,
        help="directory containing the seven class folders (or data/dataset_2026)",
    )
    parser.add_argument(
        "--expected-per-class", type=int, default=None,
        help="optional: warn if a class does not have this many images",
    )
    parser.add_argument(
        "--audit", action="store_true",
        help="also write reports and figures to --output-dir",
    )
    parser.add_argument(
        "--task6-dir", default="",
        help="optional: Task 6 output directory, inspected for the domain gap",
    )
    parser.add_argument(
        "--output-dir", default="results",
        help="where audit reports/figures go (default: results)",
    )
    parser.add_argument(
        "--samples-per-class", type=int, default=6,
        help="gallery columns per class in the audit figure",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    result: dict[str, Any] = {}

    if args.audit:
        result = audit_dataset(
            split_file=args.split_file,
            dataset_root=args.dataset_root,
            output_dir=args.output_dir,
            task6_dir=args.task6_dir,
            samples_per_class=args.samples_per_class,
            expected_per_class=args.expected_per_class,
        )
        dataset_report = result["dataset_audit"]["dataset"]
        split_report = result["dataset_audit"]["shared_split"]
        task6_report = result["task6_audit"]
    else:
        rows, split_root = load_split(args.split_file)
        ds_root = resolve_dataset_root(args.dataset_root)
        dataset_report = verify_dataset(
            ds_root, expected_per_class=args.expected_per_class,
            expected_size=(128, 128),
        )
        split_report = verify_split(rows, split_root, ds_root)
        task6_report = {}

    print("=" * 72)
    print("DATASET")
    print("=" * 72)
    print(f"root            : {dataset_report['dataset_root']}")
    print(f"classes         : {', '.join(dataset_report['classes'])}")
    for name, count in dataset_report["counts"].items():
        print(f"  class {name:<2}      : {count} images")
    print(f"total           : {dataset_report['total']} images")
    print(f"modes sampled   : {dataset_report['modes']}")
    print(f"sizes sampled   : {dataset_report['sizes']}")
    print(f"images sampled  : {dataset_report['images_sampled']}")

    print()
    print("=" * 72)
    print("SHARED SPLIT")
    print("=" * 72)
    print(f"file            : {args.split_file}")
    print(f"rows            : {split_report['rows']}")
    print(f"{'class':>6} {'train':>7} {'test':>7}")
    for name, counts in split_report["per_class"].items():
        print(f"{name:>6} {counts['train']:>7} {counts['test']:>7}")
    print(f"{'total':>6} {split_report['n_train']:>7} {split_report['n_test']:>7}")
    print(f"train fraction  : {split_report['train_fraction']:.4f}")

    if task6_report:
        print()
        print("=" * 72)
        print("TASK 6 CROPS (inference only)")
        print("=" * 72)
        if task6_report.get("skipped"):
            print(f"skipped         : {task6_report['skipped']}")
        else:
            print(f"directory       : {task6_report['task6_dir']}")
            print(f"characters      : {task6_report['n_characters']}")
            print(f"aspect range    : {task6_report['aspect_range']}")
            print("  (raw = as produced by Tasks 1-6; pre = after the project "
                  "convention background=0/character=1)")
            for crop in task6_report["crops"]:
                print(
                    f"  #{crop['index']:>2} ref {crop['reference_character']:<2} "
                    f"{crop['width']:>3}x{crop['height']:<3} "
                    f"aspect {crop['aspect']:.3f}  "
                    f"raw {crop['raw_inferred_background']:<26} "
                    f"pre bg {crop['after_preprocessing']['border_median']:.2f}"
                )
            check = task6_report.get("convention_check")
            if check:
                status = "PASS" if check["passed"] else "FAIL"
                print(f"convention check: {status} - every crop has background "
                      f"{check['expected_background']} and character "
                      f"{check['expected_foreground']} after preprocessing")

    # Also report the dataset-side convention check when the audit ran.
    convention = (result.get("dataset_audit", {}).get("convention_check")
                  if args.audit else None)
    if convention:
        status = "PASS" if convention["passed"] else "FAIL"
        print(f"convention check: {status} - preprocessed dataset images have "
              f"background {convention['expected_background']}")

    problems = dataset_report["problems"] + split_report["problems"]
    warnings = dataset_report["warnings"] + split_report["warnings"]
    print()
    for warning in warnings:
        print(f"WARNING: {warning}")
    if problems:
        for problem in problems:
            print(f"PROBLEM: {problem}")
        print("\nRESULT: verification FAILED")
        return 1
    print("RESULT: verification OK - dataset and shared split are usable")
    if args.audit:
        print(f"reports/figures : {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
