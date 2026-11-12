"""Classify characters with the trained Task 7-1 CNN.

Default: the 10 chip characters from Task 6 (data/processed/task6/index.csv),
in reading order. The CNN's input conversion (polarity, crop, square, resize)
is read from the checkpoint, so it always matches how the model was trained.

Usage (from the repo root, me5411 environment):
    python src/predict_cnn.py                              # Task 6 binary crops
    python src/predict_cnn.py --kind gray                  # Task 6 gray-foreground crops
    python src/predict_cnn.py --task6-dir data/processed/task6_7M2   # the upper line 7M2
    python src/predict_cnn.py --images a.png b.png         # any images, white char on black
    python src/predict_cnn.py --images x.png --dark-on-light   # black char on white
Outputs (Task 6 mode only):
    results/task7_cnn/chip_predictions.csv / .json      (chip_predictions_7M2.* for the 7M2 line)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from char_preprocess import load_gray, normalize_char, to_white_foreground  # noqa: E402
from task7_cnn import (CLASSES, REPO_ROOT, get_device, load_checkpoint, load_chip_chars,  # noqa: E402
                       prep_kwargs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(REPO_ROOT / "models" / "task7_cnn.pt"))
    ap.add_argument("--kind", choices=["binary", "gray"], default="binary", help="which Task 6 crops")
    ap.add_argument("--task6-dir", default="data/processed/task6",
                    help="Task 6 output folder, relative to the repository root "
                         "(data/processed/task6_7M2 for the upper line 7M2)")
    ap.add_argument("--images", nargs="+", help="classify these images instead of the Task 6 crops")
    ap.add_argument("--dark-on-light", action="store_true", help="--images are black text on white")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu") if args.cpu else get_device()
    model, cfg = load_checkpoint(args.model, device)
    prep = prep_kwargs(cfg)

    if args.images:
        names = [Path(p).name for p in args.images]
        X = np.stack([normalize_char(to_white_foreground(load_gray(p), args.dark_on_light), **prep)
                      for p in args.images])
        ref = None
    else:
        X, ref = load_chip_chars(REPO_ROOT, kind=args.kind, task6_dir=args.task6_dir, **prep)
        names = [f"char_{i + 1:02d}" for i in range(len(X))]

    with torch.no_grad():
        x = torch.from_numpy(X).float().div(255.0).unsqueeze(1).to(device)
        probs = torch.softmax(model(x), 1).cpu().numpy()
    pred = [CLASSES[i] for i in probs.argmax(1)]

    rows = []
    for i, (n, p) in enumerate(zip(names, probs)):
        top = np.argsort(p)[::-1][:3]
        rows.append(dict(position=i + 1, name=n, prediction=CLASSES[top[0]], confidence=round(float(p[top[0]]), 4),
                         second=CLASSES[top[1]], second_conf=round(float(p[top[1]]), 4),
                         reference=ref[i] if ref else "", **{f"p_{c}": round(float(v), 4) for c, v in zip(CLASSES, p)}))
    df = pd.DataFrame(rows)
    print(df[["position", "name", "prediction", "confidence", "second", "second_conf", "reference"]].to_string(index=False))
    print(f"\npredicted string: {''.join(pred)}")
    if ref:
        n_ok = sum(a == b for a, b in zip(pred, ref))
        print(f"reference:        {''.join(ref)}   ({n_ok}/{len(ref)} correct)")
        out = REPO_ROOT / "results" / "task7_cnn"
        out.mkdir(parents=True, exist_ok=True)
        suffix = "" if args.kind == "binary" else f"_{args.kind}"
        line = Path(args.task6_dir).name
        if line != "task6":                                  # e.g. task6_7M2 -> _7M2
            suffix += "_" + line.removeprefix("task6_")
        df.to_csv(out / f"chip_predictions{suffix}.csv", index=False)
        (out / f"chip_predictions{suffix}.json").write_text(json.dumps(dict(
            model=str(Path(args.model).resolve().relative_to(REPO_ROOT)) if Path(args.model).resolve().is_relative_to(REPO_ROOT) else args.model,
            crops=f"{args.task6_dir} ({args.kind})", preprocessing=prep, predicted="".join(pred),
            reference="".join(ref), n_correct=n_ok, device=str(device),
            note="The chip image was not used for training; the reference string is only used for scoring."),
            indent=1))


if __name__ == "__main__":
    main()
