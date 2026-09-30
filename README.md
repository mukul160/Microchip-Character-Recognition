# ME5411 Group Project: Microchip Character Recognition

Group <XX>: <names and student numbers>

Image processing (Tasks 1-6) and CNN vs. non-CNN character classification (Task 7)
on the microchip label image `Test_Image_2026.bmp`. Report due 2026-11-20, 23:59 SGT.

## Folder layout

```
data/           Test_Image_2026.bmp (tracked), dataset_2026/ (not tracked, see Data)
notebooks/      one notebook per task group
report_figs/    figures saved by the notebooks, used in the report
src/            helper scripts (check_env.py)
observations.md running notes for the report
requirements.txt
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Use the Python version listed under Development Environment below. On a machine without a GPU,
install the CPU build of PyTorch instead of the CUDA one.

## Data

1. Download `dataset_2026.zip` from Canvas.
2. Unzip it so the folders are at `data/dataset_2026/`.
3. `data/Test_Image_2026.bmp` is already in the repo.

## How to run

Open each notebook in VSCode or Jupyter, select the venv as the kernel, and use
**Restart -> Run All**. Each notebook saves its figures to `report_figs/`.

| Notebook | Tasks | Owner |
|----------|-------|-------|
| `notebooks/tasks_1_6.ipynb` | 1-6 (in progress: Task 1 done) | <name> |
| <planned: Task 7 CNN> | 7-1 | <name> |
| <planned: Task 7 non-CNN> | 7-2 | <name> |


## Development Environment

```
Python      3.14.4
numpy       2.5.3
matplotlib  3.11.2
opencv      5.0.0 | from: /home/mukul/venvs/me5411/lib/python3.14/site-packages/cv2/__init__.py
sklearn     1.9.1
torch       2.14.0+cu130 | CUDA available: True
image       (367, 990), dtype uint8
```
---