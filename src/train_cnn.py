"""Train the final Task 7-1 CNN and save it.

Uses DEFAULT_CONFIG from task7_cnn.py (the configuration selected in the
sensitivity study). Repeating with several seeds measures how much the result
depends on the random initialisation / shuffling.

Usage (from the repo root, me5411 environment):
    python src/train_cnn.py                      # seed 42 -> models/task7_cnn.pt
    python src/train_cnn.py --seeds 42 1 2 3 4   # repeat; saves the first seed's model
    python src/train_cnn.py --cpu                # force CPU
    python src/train_cnn.py --epochs 1           # quick check that everything runs
Outputs:
    models/task7_cnn.pt                          weights + preprocessing/model config
    results/task7_cnn/final/seed_<n>.json        metrics, timings, chip predictions
    results/task7_cnn/final/seed_<n>_test_predictions.csv
    results/task7_cnn/final/summary.json         mean / std over the seeds
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task7_cnn import (CLASSES, DEFAULT_CONFIG, REPO_ROOT, get_device, load_split,  # noqa: E402
                       run_experiment, save_checkpoint, time_inference)

OUT_DIR = REPO_ROOT / "results" / "task7_cnn" / "final"
MODEL_PATH = REPO_ROOT / "models" / "task7_cnn.pt"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[DEFAULT_CONFIG["seed"]])
    ap.add_argument("--cpu", action="store_true", help="force CPU (default: MPS/CUDA if available)")
    ap.add_argument("--model", default=str(MODEL_PATH), help="where to save the first seed's model")
    ap.add_argument("--epochs", type=int, help="override the number of epochs (e.g. 1 for a quick check)")
    args = ap.parse_args()

    device = torch.device("cpu") if args.cpu else get_device()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_paths = load_split().query("role == 'test'").path.tolist()
    records = []
    for k, seed in enumerate(args.seeds):
        print(f"\n=== seed {seed} on {device} ===")
        cfg = {**DEFAULT_CONFIG, "seed": seed, **({"epochs": args.epochs} if args.epochs else {})}
        model, res = run_experiment(cfg, device=device, verbose=True)
        arr = res.pop("_arrays")
        res["inference"] = time_inference(model, arr["X_te"], device)
        if k == 0:
            save_checkpoint(model, cfg, args.model)
            mp = Path(args.model).resolve()
            res["model_file"] = str(mp.relative_to(REPO_ROOT)) if mp.is_relative_to(REPO_ROOT) else str(mp)
        (OUT_DIR / f"seed_{seed}.json").write_text(json.dumps(res, indent=1))
        pd.DataFrame({"path": test_paths, "true": [CLASSES[i] for i in arr["y_te"]],
                      "pred": [CLASSES[i] for i in arr["p_te"].argmax(1)],
                      "confidence": arr["p_te"].max(1).round(4)}
                     ).to_csv(OUT_DIR / f"seed_{seed}_test_predictions.csv", index=False)
        records.append(res)
        print(f"test {res['test_acc']:.4f} | chip {res['chip_pred']} ({res['chip_correct']}/10) | "
              f"train {res['train_time_s']:.0f}s | {res['inference']['batched_ms_per_img']:.4f} ms/img")

    acc = np.array([r["test_acc"] for r in records])
    summary = dict(
        config={**{k: (list(v) if isinstance(v, tuple) else v) for k, v in DEFAULT_CONFIG.items()}, "seed": args.seeds},
        device=str(device), seeds=args.seeds, params=records[0]["params"],
        test_acc_mean=float(acc.mean()), test_acc_std=float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
        test_acc_per_seed=acc.round(4).tolist(),
        chip_pred_per_seed=[r["chip_pred"] for r in records],
        chip_correct_per_seed=[r["chip_correct"] for r in records],
        train_time_s_mean=float(np.mean([r["train_time_s"] for r in records])),
        batched_ms_per_img_mean=float(np.mean([r["inference"]["batched_ms_per_img"] for r in records])),
        single_ms_per_img_mean=float(np.mean([r["inference"]["single_ms_per_img"] for r in records])),
        model_file=records[0].get("model_file"),
    )
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n" + json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    main()
