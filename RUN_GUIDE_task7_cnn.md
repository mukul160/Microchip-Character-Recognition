# Task 7-1 CNN: run guide

Step-by-step instructions to reproduce the CNN results, from a clean checkout.
All commands are run from the **repository root**.

## 1. Environment

Python 3.12 (tested) or newer. Use a fresh environment, e.g. with conda:

```bash
conda create -n me5411 python=3.12 -y
conda activate me5411
pip install -r requirements_task7_cnn.txt
python -c "import torch; print(torch.__version__)"
```

`requirements_task7_cnn.txt` lists only what the CNN needs. The device is chosen automatically:
Apple-silicon GPU (MPS) if available, otherwise CUDA, otherwise CPU. Add `--cpu` to any script to force the CPU.

## 2. Input files

| file / folder | from | used for |
|---|---|---|
| `data/0, 4, 7, 8, A, D, H/*.png` | dataset_2026 (Canvas) | training and test images |
| `data/splits/split.csv` | `src/make_split.py` (Task 7, shared with 7-2) | the 75% / 25% split |
| `data/processed/task6/` | Task 6 (`notebooks/tasks_5_6.ipynb`) | the 10 microchip characters |
| `models/task7_cnn.pt` | `src/train_cnn.py` | the trained CNN (weights + preprocessing settings) |

Check the split before anything else:

```bash
python src/make_split.py --check
```

Expected: `split.csv matches a fresh rebuild: True`, 762 train / 254 test per class, `check OK`.

## 3. Recognise the microchip characters with the saved model (seconds)

```bash
python src/predict_cnn.py
```

Prints one row per character (prediction, confidence, second choice) and the predicted string,
and writes `results/task7_cnn/chip_predictions.csv` and `.json`.
Expected result: `predicted string: HD44780A00`, `10/10 correct`.

Other inputs:

```bash
python src/predict_cnn.py --kind gray                          # Task 6 gray-foreground crops
python src/predict_cnn.py --images my_char.png                 # white character on black
python src/predict_cnn.py --images my_char.png --dark-on-light # black character on white
```

The input conversion (polarity, bounding-box crop, padding to square, resize to 32×32) is stored in
the model file, so the prediction always uses the same preprocessing as training.

## 4. Re-train the final CNN

```bash
python src/train_cnn.py --epochs 1          # quick check that everything runs (~1 min)
python src/train_cnn.py --seeds 42 1 2 3 4  # final model + 4 repeats  (~1 min per seed on a 2-core CPU)
```

Saves the seed-42 model to `models/task7_cnn.pt` and writes, per seed, `results/task7_cnn/final/seed_<n>.json`
(configuration, training curves, test accuracy, chip predictions, timings) and
`seed_<n>_test_predictions.csv`, plus `results/task7_cnn/final/summary.json` (mean and standard deviation).

## 5. Sensitivity study (optional, long)

```bash
python src/run_cnn_experiments.py --list    # what will run
python src/run_cnn_experiments.py           # all one-factor-at-a-time experiments (~1 h on a 2-core CPU, much less on MPS/CUDA)
python src/run_cnn_experiments.py --only base P_stretch   # a subset
python src/run_cnn_experiments.py --only A_gap P_stretch P_nocrop P_aug P_size16 P_binarize --seed 1
                                            # seed repeats (also --seed 2) -> experiments/<name>_s1.json
python src/summarize_seed_repeats.py        # -> seed_repeats.csv, seed_repeats_summary.csv
```

Writes one JSON per experiment to `results/task7_cnn/experiments/` and the table
`results/task7_cnn/sensitivity_summary.csv`.

## 6. Figures for the report

Open `notebooks/task7_cnn.ipynb`, select the `me5411` kernel, **Restart → Run All** (under a minute;
it loads the saved model and result files, it does not retrain). Figures are saved as `report_figs/T7_1_*.png`,
the flowchart is `report_figs/flowcharts/T7_1_flowchart.png` (source `.dot`; rebuild with
`dot -Tpng -Gdpi=150 report_figs/flowcharts/T7_1_flowchart.dot -o report_figs/flowcharts/T7_1_flowchart.png`).

## 7. Notes

- **Reproducibility.** All randomness is seeded. On the same machine with the same number of CPU threads a run is repeatable; between CPU,
  CUDA and Apple MPS the floating-point results differ slightly, so a re-trained model can differ from the
  committed one by a few test images. The committed results were produced on CPU (Linux, PyTorch 2.14.1).
- **The microchip image is never used for training.** The reference string `HD44780A00` (from Task 6's
  `index.csv`) is only used to score the predictions.
- **Validation set.** 10% of the training split (stratified, seed 42) is held out inside the CNN code to pick
  the best epoch and to compare configurations; `split.csv` itself is not changed.

## Code map

| file | purpose |
|---|---|
| `src/char_preprocess.py` | input conversion shared by dataset and chip images (`normalize_char`) |
| `src/task7_cnn.py` | data loading, `CharCNN` model, training, evaluation, checkpoint I/O, `DEFAULT_CONFIG` |
| `src/train_cnn.py` | trains the final model (command line) |
| `src/predict_cnn.py` | CNN prediction command for the chip characters or any image |
| `src/run_cnn_experiments.py` | preprocessing / hyperparameter sensitivity study |
| `src/make_split.py` | creates / checks the shared 75/25 split |
| `notebooks/task7_cnn.ipynb` | report figures |
