# ME5411 Group Project: Microchip Character Recognition

**Group 22**

| Member | Name | Student number | Tasks |
|--------|------|----------------|-------|
| 1 | Mukul Yadav | A0352660H | 1-4 |
| 2 | Yueyao Si | A0356949E | 5-6 |
| 3 | Yan Wang | A0353639U | 7-1 |
| 4 | Yitian You | A0352535E | 7-2 |

Some file names and notes refer to the members as A-D (for example `MEMBER_B_RUN_GUIDE.md`,
`src/member_b.py`): A = Mukul Yadav, B = Yueyao Si, C = Yan Wang, D = Yitian You.

Image processing (Tasks 1-6) and CNN vs. non-CNN character classification (Task 7)
on the microchip label image `Test_Image_2026.bmp`. Report due 2026-11-20, 23:59 SGT.

## Folder layout

```
data/
  Test_Image_2026.bmp       microchip image (Figure 1 of the brief), inference only
  0/ 4/ 7/ 8/ A/ D/ H/      Task 7 dataset, 1016 images per class (7112 in total)
  splits/split.csv          shared 75/25 train/test split (Task 7-1 and 7-2 use the same file)
  processed/                outputs of Tasks 3-4 (inputs of Tasks 5-6)
  processed/task6/          the 10 segmented chip characters (inputs of Task 7 inference)
notebooks/                  one notebook per task group
models/                     trained Task 7 models (tracked, so results reproduce without retraining)
results/                    Task 7 result records (task7_cnn/, experiments/ for 7-2, task7_2_svm_sweep/,
                            task7_3_comparison/)
report_figs/                figures used in the report (T<task>_...); flowcharts/ has one per task (T1-T7_2)
src/                        scripts (see the table below)
observations*.md            each member's notes for the report
requirements.txt            shared Python packages for ALL tasks
quickstart.sh               one command: venv + install + environment check + the three quick-check commands
```

## Quick start (Linux / macOS)

```bash
bash quickstart.sh          # creates venv/, installs requirements.txt, runs the checks below
```

It needs Python 3.10 or newer and an internet connection for `pip`. It installs the CPU build of
PyTorch where one is available, and finishes by printing the three recognised strings
(`HD44780A00`, `HD44780A00`, `HD4A780A00`). On Windows, follow the manual steps below.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/check_env.py           # prints package versions and loads the test image
```

Python 3.10 or newer. On a machine without a GPU the default PyTorch build works on the CPU;
for a smaller CPU-only install, run
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` first.
For CUDA, install PyTorch first with the command from https://pytorch.org/get-started/locally/.

`requirements.txt` covers every task. `requirements_member_b.txt` and `requirements_task7_cnn.txt`
are the members' original per-task files, kept because their run guides refer to them.

## Data

Everything is already in the repository: the microchip image, the Task 7 dataset
(unzipped from `dataset_2026_updated.zip` on Canvas) in `data/<class>/`, and the shared split.
The microchip image is never used as training data.

## How to run

All commands are run from the repository root. Notebooks: select the venv as the kernel and use
**Restart -> Run All**.

| Tasks | Code | Run guide | Owner |
|-------|------|-----------|-------|
| 1-4 | `notebooks/tasks_1_4.ipynb` | this README | Mukul Yadav |
| 5-6 | `python src/member_b.py`, `notebooks/tasks_5_6.ipynb` | `MEMBER_B_RUN_GUIDE.md` | Yueyao Si |
| 7 split | `python src/make_split.py --check` | `RUN_GUIDE_task7_cnn.md` | Yan Wang |
| 7-1 CNN | `python src/predict_cnn.py`, `src/train_cnn.py`, `notebooks/task7_cnn.ipynb` | `RUN_GUIDE_task7_cnn.md` | Yan Wang |
| 7-2 MLP, SVM | `src/train.py`, `src/evaluate.py`, `src/infer_chip.py`, `src/train_svm.py`, `src/infer_chip_svm.py` | `RUN_GUIDE.md` | Yitian You |
| 7-2 SVM sensitivity | `python src/run_svm_sweep.py` | `results/task7_2_svm_sweep/README.md` | Mukul Yadav |
| 7-3 comparison | `python src/run_task7_comparison.py` | below | Mukul Yadav |

Order of dependence: Tasks 1-4 -> 5-6 -> 7. Every stage's outputs are committed, so any stage can
be run on its own. `tasks_1_4.ipynb` takes under 30 seconds.

Quick check of the whole pipeline with the saved models (seconds):

```bash
python src/predict_cnn.py --cpu                                     # CNN  -> HD44780A00
python src/infer_chip.py --checkpoint models/pre_pad32_final.pt \
    --task6-dir data/processed/task6 --device cpu                  # MLP  -> HD44780A00
python src/infer_chip_svm.py --model models/svm_hog32_tuned_svm.joblib \
    --task6-dir data/processed/task6                               # SVM  -> HD4A780A00
```

## Handoff files (Tasks 3-4 -> Tasks 5-6)

| File | Content |
|------|---------|
| `data/processed/T3_sub_original.png` | sub-image with `HD44780A00` from the grayscale image, rows 205-340, cols 45-955 (135 x 910) |
| `data/processed/T3_sub_smooth5.png` | same region, cropped from the 5x5 box-filtered full image |
| `data/processed/T4_binary_otsu107.png` | final binary: smoothed crop, Otsu t=107, white specks < 500 px removed; white = character |

Tasks 5-6 read `T3_sub_smooth5.png` and `T4_binary_otsu107.png` by name and record their SHA-256
hashes. Re-running `tasks_1_4.ipynb` reproduces them byte for byte. Do not change them without
telling the owners of Tasks 5-7, because all later results depend on them.

## Task 7-3: comparison on one computer

`python src/run_task7_comparison.py` (about 7 minutes) runs the members' own training scripts,
unchanged, for the final CNN, MLP and SVM with the same five seeds (42, 1, 2, 3, 4), all on the CPU.
It then times the three seed-42 models with one shared procedure. Outputs go to
`results/task7_3_comparison/` (the members' own results are not modified) and to
`report_figs/T7_3_01_accuracy_seeds.png` and `T7_3_02_inference_time.png`.
`--skip-train` re-times and re-summarises without retraining.

Results on an AMD Ryzen 9 8940HX laptop (16 PyTorch threads) with an RTX 5070 Ti Laptop GPU:

| | CNN (7-1) | MLP (7-2) | SVM on HOG (7-2) |
|---|---|---|---|
| Test accuracy, 5 seeds | 99.62 ± 0.05 % | 98.82 ± 0.14 % | 99.72 ± 0.00 % |
| Chip `HD44780A00` 10/10 | 4 of 5 seeds (seed 4: D -> 0) | 5 of 5 seeds | 0 of 5 seeds (always 4 -> A) |
| Size | 356,071 parameters | 264,199 parameters | 623-666 support vectors |
| Training time (CPU, mean) | 17.6 s (15 epochs) | 22.6 s (20 epochs) | 8.9 s (incl. 9 x 3-fold CV grid) |
| Inference, ms/image, batch 256, CPU | 0.091 | 0.0007 | 0.142 (0.076 HOG + 0.067 SVM) |
| Inference, ms/image, batch 256, GPU | 0.0035 | 0.0002 | - |

Inference times exclude image loading and resizing (0.09-0.18 ms/image, see `timing.csv`).
Seed 42 reproduces Yitian You's committed MLP and SVM results exactly; CPU training of the CNN is
not bit-identical across machines, so its per-seed numbers differ slightly from Yan Wang's.

## Development Environment

All tasks were run together with:

```
Python        3.14.4
numpy         2.5.3
opencv        5.0.0
matplotlib    3.11.2
pandas        3.0.6
scikit-learn  1.9.1
torch         2.14.0+cu130 | torchvision 0.29.0+cu130 | CUDA available: True
```

`requirements.txt` was also checked in a fresh environment with CPU-only PyTorch 2.14.1:
`src/member_b.py`, `src/make_split.py --check` and the three chip-inference commands above run
there and reproduce the committed outputs.
