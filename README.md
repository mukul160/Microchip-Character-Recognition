# ME5411 Group Project: Microchip Character Recognition

Group <XX>: <names and student numbers>

Image processing (Tasks 1-6) and CNN vs. non-CNN character classification (Task 7)
on the microchip label image `Test_Image_2026.bmp`. Report due 2026-11-20, 23:59 SGT.

## Folder layout

```
data/
  Test_Image_2026.bmp       microchip image (Figure 1 of the brief), inference only
  0/ 4/ 7/ 8/ A/ D/ H/      Task 7 dataset, 1016 images per class (7112 in total)
  processed/                outputs of Tasks 3-4, the inputs of Tasks 5-6 (see Handoff files)
notebooks/                  one notebook per task group
report_figs/                figures saved by the notebooks, used in the report
  flowcharts/               algorithm flowcharts (Graphviz .dot sources + rendered .png)
src/                        helper scripts (check_env.py)
observations.md             running notes for the report (Tasks 1-4)
requirements.txt            shared Python packages for all tasks
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/check_env.py           # prints package versions and loads the test image
```

Python 3.10 or newer. On a machine without a GPU the default (CPU) PyTorch build is enough.
For CUDA, install PyTorch first with the command from https://pytorch.org/get-started/locally/,
then run `pip install -r requirements.txt`.

## Data

Everything is already in the repository: the microchip image `data/Test_Image_2026.bmp` and
the Task 7 dataset (unzipped from `dataset_2026.zip` on Canvas) in `data/<class>/`.
The microchip image is never used as training data.

## How to run

Open a notebook in VS Code or Jupyter, select the venv as the kernel, and use
**Restart -> Run All**. Each notebook saves its figures to `report_figs/`.

| Code | Tasks | Owner | Status |
|------|-------|-------|--------|
| `notebooks/tasks_1_6.ipynb` | 1-4 (filename kept because the Tasks 5-6 code refers to it) | Member A | Done |
| `notebooks/tasks_5_6.ipynb`, `src/member_b.py` | 5-6 | Member B | Done, on branch `member-b/tasks-5-6` |
| `src/make_split.py` -> `data/splits/split.csv` | 7: shared 75/25 split | Member C | Done, on branch `member-c/task7-cnn` |
| <CNN code> | 7-1 | Member C | In progress |
| `src/train.py`, `src/train_svm.py`, ... | 7-2 | Member D | Done, on branch `member-d/task7-2` |

`tasks_1_6.ipynb` takes under 30 seconds and needs no other notebook first.

## Handoff files (Tasks 3-4 -> Tasks 5-6)

| File | Content |
|------|---------|
| `data/processed/T3_sub_original.png` | sub-image with `HD44780A00` from the grayscale image, rows 205-340, cols 45-955 (135 x 910) |
| `data/processed/T3_sub_smooth5.png` | same region, cropped from the 5x5 box-filtered full image |
| `data/processed/T4_binary_otsu107.png` | final binary: smoothed crop, Otsu t=107, white specks < 500 px removed; white = character |

Tasks 5-6 read `T3_sub_smooth5.png` and `T4_binary_otsu107.png` by name and record their SHA-256
hashes. Re-running `tasks_1_6.ipynb` reproduces them byte for byte. Do not change them without
telling the owners of Tasks 5-7, because all later results depend on them.

## Development Environment

Tasks 1-4 were developed and tested with:

```
Python      3.14.4
numpy       2.5.3
matplotlib  3.11.2
opencv      5.0.0
sklearn     1.9.1
torch       2.14.0+cu130 | CUDA available: True
image       (367, 990), dtype uint8
```
