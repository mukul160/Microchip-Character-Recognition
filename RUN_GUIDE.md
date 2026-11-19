# Run guide (Group 22, ME5411)

This is the only run guide. Every command is run from the **repository root** (the folder that
contains this file) with the virtual environment active. All paths are relative to that folder.

Contents: [0. Setup](#0-setup) | [1. Quick check](#1-quick-check-of-the-whole-pipeline-seconds) |
[2. Run one task](#2-run-one-task) | [3. Run everything](#3-run-everything-in-order) |
[4. Troubleshooting](#4-troubleshooting)

Every stage's outputs are already in the folder (including the trained models), so any task can be
run on its own, in any order. The order of dependence is Tasks 1-4, then 5-6, then 7.

> **Commands that retrain or re-run a stage overwrite the committed outputs of that stage** (files in
> `results/`, `models/`, `data/processed/` and `report_figs/`). To keep the submitted files untouched,
> run them in a copy of the folder.

## 0. Setup

Python 3.12 or newer (`quickstart.sh` downloads a private one if the machine only has an older Python), and an internet connection for `pip`.

**Option A: one command (Linux / macOS).**

```bash
bash quickstart.sh
```

It creates `venv/`, installs the exact versions in `requirements.txt` (CPU build of PyTorch), runs the
environment check, the split check and the three chip-reading commands of section 1. It finishes with
`Quick start finished.`

**Option B: manual (Linux / macOS / Windows).**

```bash
python3 -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python src/check_env.py               # prints package versions and loads the test image
```

For CUDA, first install `torch==2.14.0` and `torchvision==0.29.0` with the command from
https://pytorch.org/get-started/locally/ (choose the CUDA build, and add the two version pins), and
then run `pip install -r requirements.txt`; pip keeps the installed CUDA build because it satisfies the pins.
Scripts that train choose the device automatically (Apple MPS, then CUDA, then CPU); add `--cpu`
(or `--device cpu`, where the script has that option) to force the CPU.

**Running a notebook.** In VS Code or Jupyter, select the `venv` interpreter as the kernel and use
**Restart -> Run All**. From the command line (the output copy is written to `nb_out/`, and the
committed notebook is not changed):

```bash
jupyter nbconvert --to notebook --execute notebooks/tasks_1_4.ipynb --output-dir nb_out
```

## 1. Quick check of the whole pipeline (seconds)

Reads the ten segmented chip characters with the three saved models.

```bash
python src/predict_cnn.py --cpu                                     # CNN -> HD44780A00
python src/infer_chip.py --checkpoint models/pre_pad32_final.pt \
    --task6-dir data/processed/task6 --device cpu                  # MLP -> HD44780A00
python src/infer_chip_svm.py --model models/svm_hog32_tuned_svm.joblib \
    --task6-dir data/processed/task6                               # SVM -> HD4A780A00
```

The SVM's `HD4A780A00` is the expected result (its 4 is read as an A).

## 2. Run one task

| Task | What it does | Section |
|---|---|---|
| 1-4 | contrast enhancement, averaging filters, sub-image, binary image | [2.1](#21-tasks-1-4) |
| 5-6 | outlines, segmentation into ten characters | [2.2](#22-tasks-5-6) |
| 7 split | the shared 75/25 train/test split | [2.3](#23-task-7-shared-split) |
| 7-1 | CNN | [2.4](#24-task-7-1-cnn) |
| 7-2 | MLP and SVM (non-CNN) | [2.5](#25-task-7-2-mlp-and-svm) |
| 7-3 | CNN vs MLP vs SVM on one computer | [2.6](#26-task-7-3-comparison) |
| 7M2 | the upper line 7M2: Tasks 3-6 steps, then the three saved classifiers | [2.7](#27-the-upper-line-7m2) |

### 2.1 Tasks 1-4

```bash
jupyter nbconvert --to notebook --execute notebooks/tasks_1_4.ipynb --output-dir nb_out   # or Run All in VS Code
```

About 15 seconds. Reads `data/Test_Image_2026.bmp`. Writes `report_figs/T1_*` to `T4_*` and the three
handoff files in `data/processed/`: `T3_sub_original.png`, `T3_sub_smooth5.png` and
`T4_binary_otsu107.png`. Re-running reproduces the three handoff files byte for byte (SHA-256 hashes
are recorded by Tasks 5-6). Do not change them without re-running Tasks 5-7.

### 2.2 Tasks 5-6

```bash
python src/member_b.py                      # command-line version; prints validation JSON
jupyter nbconvert --to notebook --execute notebooks/tasks_5_6.ipynb --output-dir nb_out   # notebook version
```

Reads `data/processed/T3_sub_smooth5.png` and `data/processed/T4_binary_otsu107.png`. Writes the ten
characters (`char_01_binary.png` to `char_10_binary.png`, `char_XX_gray_foreground.png`), `index.csv`,
`labels.png`, `metadata.json`, `validation.json` and `sensitivity.csv` in `data/processed/task6/`, and
the figures `report_figs/T5_*` and `T6_*`. The expected validation output is 7 input components,
10 output segments, 43,383 foreground pixels conserved, and border contact for characters 2 and 4.

`index.csv` has one row per character in reading order (`x`, `y`, `width`, `height` are zero-based
within the Task 3 region of interest; add (45, 205) for full-image coordinates). Its
`reference_character` column is for checking only and is never used by a classifier.

### 2.3 Task 7 shared split

```bash
python src/make_split.py --check
```

Rebuilds the split and confirms that it is identical to `data/splits/split.csv`, that every listed file
exists and that no file appears twice. Expected: `split.csv matches a fresh rebuild: True`, 762 train and
254 test images per class (5,334 and 1,778 in total) and `check OK`.
**Do not run `make_split.py` without `--check`**: it rewrites the split that Tasks 7-1 and 7-2 share.

### 2.4 Task 7-1 CNN

| Option | Command | Time |
|---|---|---|
| Read the chip with the saved model | `python src/predict_cnn.py` (add `--cpu` to force the CPU) | seconds |
| Same, grey-foreground crops | `python src/predict_cnn.py --kind gray` | seconds |
| Read any single character image | `python src/predict_cnn.py --images my_char.png` (white on black; add `--dark-on-light` for black on white) | seconds |
| Quick check that training runs | `python src/train_cnn.py --epochs 1` | about 1 minute |
| Retrain the final model, five seeds | `python src/train_cnn.py --seeds 42 1 2 3 4` | about 1 minute per seed on 2 CPU cores |
| Sensitivity study (26 variants) | `python src/run_cnn_experiments.py` (`--list` shows them, `--only base P_stretch` runs a subset) | about 1 hour on 2 CPU cores |
| Seed repeats of seven configurations | `python src/run_cnn_experiments.py --only A_gap P_stretch P_nocrop P_aug P_size16 P_binarize --seed 1` (and `--seed 2`), then `python src/summarize_seed_repeats.py` | long |
| Figures | `jupyter nbconvert --to notebook --execute notebooks/task7_cnn.ipynb --output-dir nb_out` (loads saved results; does not retrain) | under a minute |

`train_cnn.py` saves the seed-42 model to `models/task7_cnn.pt` and writes one record per seed to
`results/task7_cnn/final/`. `run_cnn_experiments.py` writes `results/task7_cnn/experiments/` and
`results/task7_cnn/sensitivity_summary.csv`. The input conversion (polarity, bounding-box crop, padding to
a square, resize to 32 x 32) is stored in the model file, so the chip characters are always converted
exactly as the training images were. All randomness is seeded; on the same machine with the same number
of CPU threads a run repeats exactly.

### 2.5 Task 7-2 MLP and SVM

Paths used below: the dataset is `data/`, the shared split is `data/splits/split.csv`, and the segmented
chip characters are `data/processed/task6`.

**Check the data (seconds).**

```bash
python src/dataset.py --dataset-root data --split-file data/splits/split.csv
python src/dataset.py --dataset-root data --split-file data/splits/split.csv \
    --audit --task6-dir data/processed/task6 --output-dir results       # rewrites results/audit_*.json
```

**MLP: evaluate and read the chip with the saved model (seconds).**

```bash
python src/evaluate.py --checkpoint models/pre_pad32_final.pt \
    --split-file data/splits/split.csv --dataset-root data --device cpu  # official test set; expect 0.989876
python src/infer_chip.py --checkpoint models/pre_pad32_final.pt \
    --task6-dir data/processed/task6 --crop-kind binary --device cpu     # expect HD44780A00
```

**MLP: retrain the final model (about 1 minute).** Retrains on all 5,334 training images for the number
of epochs (E* = 20) stored in the selection record, with no validation subset:

```bash
python src/train.py --split-file data/splits/split.csv --dataset-root data \
    --exp-name pre_pad32 --stage final --retrain-from results/experiments/pre_pad32.json \
    --input-size 32 --representation gray --resize aspect_pad --normalization unit \
    --hidden-sizes 256 --activation relu --dropout 0.0 \
    --batch-size 128 --learning-rate 1e-3 --weight-decay 0.0 --seed 42 --device cpu
```

Then run the two evaluation commands above on the new `models/pre_pad32_final.pt`.
`python src/collect_results.py --results-dir results --stage final` prints the final table.

**MLP: re-run the nine selection experiments (validation only; the test set is never read).** Each uses
`--stage selection`, and the common flags are `--split-file data/splits/split.csv --dataset-root data
--input-size 32 --representation gray --resize direct --normalization unit --hidden-sizes 256
--epochs 20 --batch-size 128 --learning-rate 1e-3 --seed 42`. Change only the flags in the table:

| `--exp-name` | Changed flags |
|---|---|
| `baseline_gray32` | none |
| `pre_pad32` | `--resize aspect_pad` |
| `pre_res64` | `--input-size 64` |
| `pre_bin32` | `--representation binary --threshold-from-train` |
| `pre_zm32` | `--normalization zero_mean` |
| `arch_w512` | `--hidden-sizes 512` |
| `arch_512_256` | `--hidden-sizes 512,256` |
| `lr_1e-4` | `--learning-rate 1e-4` |
| `lr_3e-3` | `--learning-rate 3e-3` |

For example: `python src/train.py --split-file data/splits/split.csv --dataset-root data --exp-name
lr_3e-3 --stage selection --input-size 32 --hidden-sizes 256 --epochs 20 --learning-rate 3e-3`.
`python src/collect_results.py --results-dir results --stage selection` prints the comparison table.

**SVM on HOG (about 10 seconds).**

```bash
# tuned SVM: C and gamma chosen by 3-fold cross-validation on the training side only (the committed model)
python src/train_svm.py --split-file data/splits/split.csv --dataset-root data \
    --exp-name svm_hog32_tuned --input-size 32 --feature-source hog \
    --kernel rbf --tune --tune-C 1,10,100 --tune-gamma scale,0.01,0.001 --cv-folds 3
# fixed configuration (C = 10, gamma = scale)
python src/train_svm.py --split-file data/splits/split.csv --dataset-root data \
    --exp-name svm_hog32 --input-size 32 --feature-source hog \
    --hog-cell 8 --hog-block 2 --hog-bins 9 --kernel rbf --C 10 --gamma scale
# read the chip with a saved SVM
python src/infer_chip_svm.py --model models/svm_hog32_tuned_svm.joblib --task6-dir data/processed/task6
```

`train_svm.py` has no selection stage and scores the test split directly, so treat its test number as a
secondary result. Expected: test accuracy 0.997188 for the tuned model and `HD4A780A00` on the chip.

**SVM sensitivity sweep (14 variants, about 10 minutes; a progress bar shows steps, elapsed time and ETA).**

```bash
python src/run_svm_sweep.py                 # add --skip-train to re-summarise existing runs
```

Writes `results/task7_2_svm_sweep/` (records, logs, `sweep_summary.csv`) and `report_figs/T7_2_SVM_01_sweep.png`.
The intermediate SVM bundles go to `results/task7_2_svm_sweep/models/` (not tracked by git).

**Report confusion matrices (seconds).**

```bash
python src/plot_report_confusions.py
```

Redraws `report_figs/T7_2_03_mlp_confusion_matrix.png` and `report_figs/T7_2_SVM_02_confusion_matrix.png`
from the matrices stored in `results/experiments/pre_pad32_test.json` and `svm_hog32_tuned.json`
(no model is run).

**Analysis notebook.**

```bash
jupyter nbconvert --to notebook --execute notebooks/task7_2_analysis.ipynb --output-dir nb_out
```

### 2.6 Task 7-3 comparison

```bash
python src/run_task7_comparison.py                  # about 7 minutes
python src/run_task7_comparison.py --skip-train     # re-time and re-summarise only (seconds)
```

Runs the members' own training scripts, unchanged, for the final CNN, MLP and SVM with the same five
seeds (42, 1, 2, 3, 4), all on the CPU, and then times the three seed-42 models with one shared
procedure. Outputs go to `results/task7_3_comparison/` and to `report_figs/T7_3_01_accuracy_seeds.png` and
`T7_3_02_inference_time.png`. Expected: test accuracy 99.62 +/- 0.05 % (CNN), 98.82 +/- 0.14 % (MLP),
99.72 % (SVM); the chip string is read fully by 4 of 5 CNN seeds, 5 of 5 MLP seeds and 0 of 5 SVM seeds.
Timings depend on the computer.

### 2.7 The upper line 7M2

Task 7 asks for every character in Figure 1, which also contains the short line `7M2` above
`HD44780A00`. The same Task 3-6 steps are applied to it, without changing the `HD44780A00` files.

```bash
jupyter nbconvert --to notebook --execute notebooks/tasks_1_4.ipynb --output-dir nb_out   # last cell: 7M2 crops
python src/member_b.py --line 7M2               # Tasks 5-6 -> data/processed/task6_7M2/
python src/predict_cnn.py --cpu --task6-dir data/processed/task6_7M2
python src/infer_chip.py --checkpoint models/pre_pad32_final.pt \
    --task6-dir data/processed/task6_7M2 --device cpu --tag pre_pad32_7M2
python src/infer_chip_svm.py --model models/svm_hog32_tuned_svm.joblib \
    --task6-dir data/processed/task6_7M2 --tag svm_hog32_tuned_7M2
```

The notebook's last cell writes `data/processed/T3_sub_7M2_original.png`, `T3_sub_7M2_smooth5.png`,
`T4_binary_7M2.png` and `report_figs/T3_03_7M2_roi_and_binary.png` (ROI rows 40-195, columns 280-580,
Otsu t = 110). `member_b.py --line 7M2` writes three characters, `index.csv` and `metadata.json` to
`data/processed/task6_7M2/` and the figure `report_figs/T6_05_7M2_segmentation.png`. Expected output of
all three classifiers: `7H7`. The dataset has no `M` or `2` class, so only the `7` can be correct; the
`M` is read as `H` and the `2` as `7`. Always pass `--tag` (and, for the CNN, `--task6-dir`) as shown,
so that the `HD44780A00` results are not overwritten: the CNN writes
`results/task7_cnn/chip_predictions_7M2.*`, the MLP and SVM `results/chip_inference/*_7M2_*`.

## 3. Run everything, in order

```bash
bash quickstart.sh                                    # setup + section 1
source venv/bin/activate                              # Windows: venv\Scripts\activate
jupyter nbconvert --to notebook --execute notebooks/tasks_1_4.ipynb --output-dir nb_out
python src/member_b.py
python src/member_b.py --line 7M2                     # upper line, see 2.7 for its three classifier commands
python src/make_split.py --check
python src/run_task7_comparison.py                    # retrains CNN, MLP and SVM, five seeds each
python src/run_svm_sweep.py
```

Training of the single final models (2.4 to 2.5) and the CNN sensitivity study are separate options.

## 4. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError` | The virtual environment is not active: `source venv/bin/activate`, then `python src/check_env.py`. |
| `jupyter: command not found` | The environment is not active, or it was created before `nbconvert` was added to `requirements.txt`: `pip install -r requirements.txt`. |
| Training is slow | No GPU was found and the CPU is used. Task 7-1 and 7-2 models are small and train on the CPU in about a minute. |
| A retrained CNN differs slightly from the saved one | CPU training of the CNN is not bit-identical across machines or thread counts; a few test images can change. The MLP and the SVM reproduce exactly. |
| `refusing to evaluate a stage='selection' checkpoint` | `evaluate.py` only scores final-stage checkpoints (`*_final.pt`), so that the test set is never used for selection. |
| `quickstart.sh` says `No Python 3.12+ found ... Downloading a private Python 3.12` | Expected on a machine with an older Python (the pinned libraries need 3.12 or newer). The script downloads a private Python 3.12 once (about 1 minute, into `.uv_bootstrap/` and `venv/`) and carries on; nothing to type. It only stops if there is no `python3` with `pip` at all or no internet; then install Python 3.12 (for example `sudo apt install python3.12 python3.12-venv`) and run it again. |
| `pip` prints `ERROR: pip's dependency resolver ...` about packages that are not in `requirements.txt` (for example ROS packages) | Another Python installation is on `PYTHONPATH`. It does not affect this project; `quickstart.sh` clears `PYTHONPATH`, and by hand you can run `unset PYTHONPATH` before activating the environment. |
