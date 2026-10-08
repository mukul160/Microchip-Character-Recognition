"""Create the shared 75% / 25% train/test split for Task 7.

Both the CNN (7-1) and the non-CNN method (7-2) must read the SAME split file,
so that the comparison in Task 7-3 is fair. Do not re-split inside your notebook.

Usage (from the repo root):
    python src/make_split.py                 # writes data/splits/split.csv
    python src/make_split.py --check         # only verifies the existing file

Split method:
    - Stratified per class: within each class folder, files are sorted by name,
      shuffled with a fixed seed, and the first 75% go to train.
    - Seed 42 -> the result is identical on every machine.
    - Paths are stored relative to the repo root with forward slashes, so the
      file works on macOS, Linux and Windows.

Output columns: path, label, split   (split is "train" or "test")
"""

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

CLASSES = ["0", "4", "7", "8", "A", "D", "H"]  # characters in HD44780A00
TRAIN_RATIO = 0.75
SEED = 42
IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg"}

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
OUT_FILE = DATA_DIR / "splits" / "split.csv"


def build_split():
    rows = []
    for label in CLASSES:
        folder = DATA_DIR / label
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not files:
            raise FileNotFoundError(f"No images found in {folder}")
        rng = random.Random(f"{SEED}-{label}")  # independent, reproducible per class
        rng.shuffle(files)
        n_train = round(len(files) * TRAIN_RATIO)
        for i, f in enumerate(files):
            rows.append({
                "path": f.relative_to(REPO_ROOT).as_posix(),
                "label": label,
                "split": "train" if i < n_train else "test",
            })
    rows.sort(key=lambda r: (r["split"] != "train", r["label"], r["path"]))
    return rows


def summarize(rows):
    c = Counter((r["label"], r["split"]) for r in rows)
    print(f"{'class':>5} {'train':>6} {'test':>6}")
    for label in CLASSES:
        print(f"{label:>5} {c[(label, 'train')]:>6} {c[(label, 'test')]:>6}")
    n_tr = sum(r["split"] == "train" for r in rows)
    print(f"total {n_tr:>6} {len(rows) - n_tr:>6}  ({len(rows)} images)")


def check(rows):
    paths = [r["path"] for r in rows]
    assert len(paths) == len(set(paths)), "duplicate paths in split"
    missing = [p for p in paths if not (REPO_ROOT / p).exists()]
    assert not missing, f"{len(missing)} files listed but not found, e.g. {missing[:3]}"
    for r in rows:
        assert r["path"].split("/")[1] == r["label"], f"label mismatch: {r}"
    print("check OK: no duplicates, all files exist, labels match folders")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify existing split.csv only")
    args = ap.parse_args()

    if args.check:
        with open(OUT_FILE, newline="") as f:
            rows = list(csv.DictReader(f))
        fresh = build_split()
        same = rows == fresh
        print("split.csv matches a fresh rebuild:", same)
        if not same:
            raise SystemExit("split.csv differs from a fresh rebuild - do not edit it by hand")
    else:
        rows = build_split()
        OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(OUT_FILE, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["path", "label", "split"], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {OUT_FILE.relative_to(REPO_ROOT)}")

    summarize(rows)
    check(rows)


if __name__ == "__main__":
    main()
