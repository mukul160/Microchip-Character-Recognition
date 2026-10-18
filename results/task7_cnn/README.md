# `results/task7_cnn/`: Task 7-1 CNN results

Every file here was written by the code in `src/`; no number was typed by hand.
All runs: shared split `data/splits/split.csv`, validation = 10% of train (stratified, seed 42),
CPU (Linux, PyTorch 2.14.1).

| file | produced by | content |
|---|---|---|
| `final/seed_<n>.json` | `src/train_cnn.py --seeds 42 1 2 3 4` | final configuration, one run per seed: config, training curves, test accuracy, chip prediction, timings |
| `final/seed_<n>_test_predictions.csv` | same | per test image: path, true, predicted, confidence |
| `final/summary.json` | same | mean / std over the 5 seeds, **the numbers handed to Task 7-3** |
| `experiments/<name>.json` | `src/run_cnn_experiments.py` | sensitivity study, one factor changed per run (seed 42) |
| `sensitivity_summary.csv` | same | one row per experiment |
| `seed_repeats.csv`, `seed_repeats_summary.csv` | experiment runs with seeds 1 and 2 | repeats of the key settings, to judge random variation |
| `chip_predictions.csv/.json` | `src/predict_cnn.py` | saved model on the Task 6 binary crops |
| `chip_predictions_gray.csv/.json` | `src/predict_cnn.py --kind gray` | saved model on the Task 6 gray-foreground crops |

## Final CNN: effectiveness and efficiency (for Task 7-3)

| metric | value |
|---|---|
| test accuracy, 5 seeds | 0.9954 ± 0.0012 (0.9933 - 0.9961) |
| test accuracy, saved model (seed 42) | 0.9961 (7 errors / 1778) |
| chip characters, saved model | `HD44780A00`, 10/10 (binary and gray crops) |
| chip characters, 5 seeds | 10/10 for every seed |
| trainable parameters | 356,071 (model file 1.4 MB) |
| training time per run | 55.7 s (15 epochs, ~4.1 s/epoch) |
| preprocessing of 5,334 + 1,778 images | ~1.2 s |
| inference, batched (256) | 0.32 ms / image |
| inference, one image at a time | 0.65 ms / image |
| hardware | 2-core CPU (Linux container), PyTorch 2.14.1, no GPU |

Timings depend on the machine. For a fair efficiency comparison with Task 7-2, time both methods on the
same computer (e.g. `python src/train_cnn.py --cpu` and the 7-2 scripts on one laptop).
