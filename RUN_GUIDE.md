# Task 7-2 run guide: exact commands and expected output

Everything you need to execute Task 7-2 by hand in a conda environment, in order.
Each step gives the command, what it writes, and what a **correct** run looks
like.

Two ground rules used throughout:

* **Numbers in the "expected output" blocks are either structural facts I verified
  by inspecting the supplied files (counts, sizes, class names) or things the
  program prints about itself.** No accuracy, loss or timing value is quoted here
  as an expectation, because those depend on your machine and on the run. Where a
  value cannot be known in advance it is written as `<...>`.
* **Figure 1 is inference only.** Nothing in sections 1-8 trains on the microchip
  image or uses its known text to choose anything.

### What was actually executed, and what is only an example

The reported experiments were run and their results are in `results/`. The worked
example threaded through sections 4, 5 and 8-9 is **`pre_pad32`**, which is also
the configuration that was actually frozen and reported:

```text
frozen final MLP : models/pre_pad32_final.pt
official test    : 98.99% (1760/1778), macro F1 0.9899
Figure 1         : 10/10
```

So when this guide writes `pre_pad32_final.pt`, that file is real and is the final
model. A different `--exp-name` in the same commands is a fresh run of the same
workflow with your own name.

Section 7 marks three experiment groups that the code supports but that were
**not** executed in the reported experiments. They are kept as optional examples
and are labelled as such - do not read them as completed results.

---

## 0. Before you start

### 0.1 Which shell, and where to run from

All commands below are run **from this folder**, i.e. the one containing this
file and `src/`:

```text
.../ME5411_Project-member-d-task7-2/ME5411_Project-task7-2/
```

Paths are written relative to that folder. On Windows an activated conda
environment works in both PowerShell and `cmd`; on macOS/Linux any shell is fine.
Line continuations are shown with `\` (bash/macOS/Linux). **In PowerShell replace
`\` at the end of a line with a backtick `` ` ``, or simply put the whole command
on one line.** The `"..."` quoting is the same in both.

### 0.2 The three external inputs

Set these once and reuse them. They point at the other two branches in this
checkout.

```bash
DATA=../ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data
SPLIT=../ME5411_Project-member-c-task7-cnn/ME5411_Project-member-c-task7-cnn/data/splits/split.csv
TASK6=../ME5411_Project-member-b-tasks-5-6/ME5411_Project-member-b-tasks-5-6/data/processed/task6
```

| variable | what must be in it |
|---|---|
| `DATA` | the seven class folders `0/ 4/ 7/ 8/ A/ D/ H/` |
| `SPLIT` | the shared Task 7-1 `split.csv` (**do not create your own**) |
| `TASK6` | Task 6 output: `index.csv` + `char_01_binary.png` ... `char_10_binary.png` |

Verify by eye before continuing:

```bash
ls "$DATA"        # expect: 0  4  7  8  A  D  H   (and possibly other files)
ls "$SPLIT"       # expect the file to exist
ls "$TASK6"       # expect index.csv and char_01..char_10 files
```

If `ls` is not available (bare `cmd`), use `dir "$DATA"` etc.

### 0.3 What I verified about the supplied data (so you can trust the screens)

| fact | value | how it was checked |
|---|---|---|
| images per class | 1016 | counted the file listing |
| total images | 7112 | same listing |
| `split.csv` data rows | 7112 | line count (7113 including the header) |
| train / test per class | 762 / 254 | `round(1016 * 0.75)` in `make_split.py`, plus the header row count in `split.csv` |
| image size | 128x128 | opened representative images from several classes |
| dataset images as stored | **light** background, **dark** character | viewed `data/0/img001-00002.png` |
| Task 6 crops as produced | **black** background, **white** character | viewed `data/processed/task6/char_01_binary.png` |
| Task 6 crop sizes | non-square, tightly cropped, 8 px padding | read `task6/index.csv` and `metadata.json`, e.g. H is 104x134 |

Two consequences you will see in the output, and which the code handles
explicitly rather than hiding:

1. The dataset is **not** in a `data/dataset_2026/` subfolder. It is directly
   under `data/`. `--dataset-root "$DATA"` is therefore correct as written.
2. The two sources have **opposite** polarity as stored. The pipeline resolves
   this to one convention - see the next section - rather than leaving it as an
   implicit assumption.

### 0.4 The one input convention (background = 0, foreground = 1)

Every image that reaches the model ends up as **dark background, bright
character**:

```text
background = 0            character / foreground = 1
```

| item | rule in this project |
|---|---|
| polarity | `--polarity auto_dark_bg` (default) inverts whichever source has a light border ring. That is the dataset images (dark-on-light) but **not** the Task 6 crops (bright-on-black). |
| padding | `--resize aspect_pad` fills with the background value `0`. There is no padding setting to get wrong. |
| binary | `--representation binary` with a threshold gives foreground `1`, background `0`, i.e. the same convention as the grayscale path. |
| normalization | applied after padding, so `0` always means the [0, 1] scale |

The audit in step 3 **measures** this instead of asserting it, and prints a
`convention check: PASS/FAIL` line. If that line ever says FAIL, stop and report
it - it means the pipeline is no longer producing the convention this guide
describes.

---

## 1. Create the environment

```bash
conda create -n me5411_task72 python=3.10
conda activate me5411_task72
pip install -r requirements.txt
```

**Expected:** conda resolves and creates the environment; pip installs
`numpy Pillow matplotlib pandas torch jupyter ipykernel scikit-learn`.
`scikit-learn` is only for the optional SVM baseline in section 12 - if it fails to
install, remove that one line from `requirements.txt` and every mandatory step
still works.

### 1.1 Check the environment

```bash
python src/check_env.py
```

**Expected output shape:**

```text
========================================================================
Task 7-2 environment check
========================================================================
python           : 3.10.x
executable       : <...>/envs/me5411_task72/bin/python
platform         : ...
project root     : <...>/ME5411_Project-task7-2

mandatory packages
  numpy         : 1.2x.x
  PIL           : 1x.x.x
  matplotlib    : 3.x.x
  pandas        : 1.x.x / 2.x.x
  torch         : 2.x.x

optional packages (only the SVM baseline / notebook need these)
  sklearn       : 1.x.x
  joblib        : 1.x.x
  IPython       : ...
  nbformat      : ...

torch / CUDA     : torch 2.x.x, CUDA available: True/False ...
project modules
  dataset, features, labels, metrics, model, task6 : OK
  class order                                     : ['0', '4', '7', '8', 'A', 'D', 'H']

RESULT: OK - the mandatory environment is ready.
```

`RESULT: OK` means every mandatory import works, including this project's own
modules. If it says `FAILED`, fix that before continuing - do not skip ahead.

---

## 2. Verify the dataset and the shared split

```bash
python src/dataset.py --dataset-root "$DATA" --split-file "$SPLIT"
```

**Expected output shape:**

```text
========================================================================
DATASET
========================================================================
root            : <...>/data
classes         : 0, 4, 7, 8, A, D, H
  class 0       : 1016 images
  class 4       : 1016 images
  class 7       : 1016 images
  class 8       : 1016 images
  class A       : 1016 images
  class D       : 1016 images
  class H       : 1016 images
total           : 7112 images
modes sampled   : {'L': <n>}          <- grayscale
sizes sampled   : {'128x128': <n>}
images sampled  : <n, about 200>

========================================================================
SHARED SPLIT
========================================================================
file            : <...>/split.csv
rows            : 7112
 class   train    test
     0     762     254
     4     762     254
     7     762     254
     8     762     254
     A     762     254
     D     762     254
     H     762     254
 total    5334    1778
train fraction  : 0.7500

RESULT: verification OK - dataset and shared split are usable
```

**How to read this.** `verification OK` means: seven classes present, every class
present in the split, no duplicated path (so no train/test leak by duplication),
every listed file resolvable on disk, and every path's folder name matching its
`label` column. Any of those failing prints `PROBLEM: ...` and
`RESULT: verification FAILED` with a non-zero exit code.

**If `modes sampled` shows anything other than a single grayscale mode**, or
`sizes sampled` shows more than one size, the run still continues but prints a
`WARNING`. In that case tell me: it would change the preprocessing discussion.

## 3. Data audit and domain-gap inspection

```bash
python src/dataset.py --dataset-root "$DATA" --split-file "$SPLIT" \
  --audit --task6-dir "$TASK6" --output-dir results
```

**Writes:**

```text
results/audit_dataset.json             counts, sizes, modes, per-class intensity stats
results/audit_task6.json               Task 6 crop geometry and polarity
results/figures/audit_classes.png      6 training samples per class
results/figures/audit_task6.png        the 10 Task 6 crops, normal and inverted
```

**Expected extra output:** the same dataset/split blocks as step 2, plus a Task 6
block:

```text
========================================================================
TASK 6 CROPS (inference only)
========================================================================
directory       : <...>/task6
characters      : 10
aspect range    : [<min>, <max>]        <- values below 1.0 mean wider than tall
  # 1 ref H  104x134 aspect 0.776  black (white foreground)
  # 2 ref D  ...
  ...
  #10 ref 0  ...
```

The ten `ref` characters should read `H D 4 4 7 8 0 A 0 0` in order. Those come
from Task 6 and are **human reference labels, not predictions**.

**Open the two PNGs and look at them.** `audit_task6.png` shows the polarity
difference directly: top row is the Task 6 crop (white character on black),
bottom row is the same crop inverted (dark character on light), which is what the
dataset looks like.

**A worked example of how to check preprocessing quickly, before training
anything.** Confirm that the default polarity handling really does align the two
domains, using the two figures plus this one-liner from the project folder:

```bash
python -c "import sys; sys.path.insert(0,'src'); import dataset as ds; from pathlib import Path; cfg=ds.PreprocessConfig(input_size=32,resize='direct',representation='gray'); p=ds.build_preprocessor(cfg); d=ds.load_gray(Path('$DATA')/'0/img001-00002.png'); c=ds.load_gray(Path('$TASK6')/'char_01_binary.png'); print('dataset raw border', round(ds.Preprocessor.border_median(d),3), '-> preprocessed border', round(ds.Preprocessor.border_median(p(d)),3)); print('task6  raw border', round(ds.Preprocessor.border_median(c),3), '-> preprocessed border', round(ds.Preprocessor.border_median(p(c)),3))"
```

**Expected:** for the dataset image the raw border median is close to **1** (light
background as stored), so the polarity step inverts it and the preprocessed border
comes out close to **0**. For the Task 6 crop the raw border median is close to
**0** (black background as produced), so it is left alone and its preprocessed
border also comes out close to **0**. Both sources therefore end up in the single
convention - dark background, bright character - which is exactly what
`convention check: PASS` in step 3 asserts. If an after-preprocessing border comes
out near 1 instead, stop and report it: the convention is not being applied.

---

## 4. Selection stage: baseline training

This is stage 1 of 2. It trains on a fit/validation split carved out of the
official 75% training portion. **Nothing here reads the official test set**, and
that is enforced: `train.py` does not even materialise the test images.

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pre_pad32 \
  --stage selection \
  --input-size 32 --representation gray --resize direct --normalization unit \
  --hidden-sizes 256 --activation relu --dropout 0.0 \
  --epochs 20 --batch-size 128 --learning-rate 1e-3 --weight-decay 0.0 \
  --val-fraction 0.1 --seed 42 --device auto
```

**Every flag here is an implementation default, not a project requirement.**
Sections 6-7 vary them on purpose.

**A note on the names used as this guide's worked example.** `--exp-name` is a
free label; it does not have to match the flags. In the reported experiments the
`direct`-resize run at 32x32 was called `baseline_gray32` and the `aspect_pad`
run was called `pre_pad32`, which is why section 6 A3 compares those two names.
The command above keeps `pre_pad32` for continuity with sections 5 and 8, so if
you follow it literally your selection-stage checkpoint will be a `direct`-resize
run stored under that name. To reproduce the reported checkpoints exactly, use
`--exp-name baseline_gray32 --resize direct` and
`--exp-name pre_pad32 --resize aspect_pad`.

**Writes:**

| path | content |
|---|---|
| `models/pre_pad32.pt` | SELECTION-stage checkpoint (best-validation epoch) |
| `results/experiments/pre_pad32.json` | configuration, history, validation metrics, timings |
| `results/experiments/pre_pad32_history.json` | per-epoch history |

**Expected output shape:**

```text
========================================================================
Task 7-2 MLP training: pre_pad32  [stage: selection]
========================================================================
device           : cuda / cpu
preprocessing    : {'input_size': 32, 'resize': 'direct', 'representation': 'gray',
                    'threshold': None, 'threshold_source': 'none',
                    'polarity': 'auto_dark_bg', 'normalization': 'unit'}
architecture     : 1024 -> 256 -> 7 (relu)
epochs           : 20  (search budget; select the best epoch on validation)
dataset root     : <...>/data
split root       : <...>/ME5411_Project-member-c-task7-cnn
train rows       : 5334 (fitting on 4800, validating on 534)
test rows        : 1778 in the shared split (not loaded here; only src/evaluate.py reads the test set)
parameters       : 264,199
epoch   1/20  train loss <...> acc <...>  val loss <...> acc <...>  <t>s
...
epoch  20/20  train loss <...> acc <...>  val loss <...> acc <...>  <t>s

training finished: <t>s total, best epoch <n> (val_accuracy=<v>)
selection stage: checkpoint holds the best-validation epoch (E* = <n>). Selection used validation only; the official test set was not read.
checkpoint       : <...>/models/pre_pad32.pt
experiment record: <...>/results/experiments/pre_pad32.json
history record   : <...>/results/experiments/pre_pad32_history.json

This is a SELECTION-stage checkpoint. Compare configurations by val_accuracy ...
```

**Checks to make before trusting anything downstream:**

1. `test rows : 1778 in the shared split (not loaded here ...)`. Note the wording:
   the script reports the count from the split but does **not** load the images.
   `train rows : 5334` minus the validation hold-out equals the "fitting on"
   number (4800 + 534 = 5334).
2. `parameters : 264199` for the baseline architecture, and you can check the
   arithmetic yourself: hidden layer `1024*256 + 256 = 262,400`, output layer
   `256*7 + 7 = 1,799`, total **264,199**. If your printed count differs, look at
   the `architecture : ...` line in the banner - that line states the real shape,
   and the printed parameter count is always the authority for what was actually
   built. Only a mismatch between the banner shape and the count would indicate a
   problem.
3. Loss should **decrease** over the 20 epochs and validation accuracy should not
   collapse. If training accuracy goes up while validation accuracy goes down,
   that is overfitting - a legitimate finding for section 7, not a bug.
4. The printed `preprocessing` block must show `'polarity': 'auto_dark_bg'` and
   must **not** contain a `pad_value` key. Their presence or absence is how you
   confirm the convention cleanup is in effect.

**Timing note.** Total training time is dominated by your hardware. On a modern
GPU this baseline takes well under a minute; on CPU expect a few minutes. I have
not measured either, so treat your own number as the measurement.

**Recorded for selection.** Each record carries `val_accuracy`,
`best_selection_metric`, `final_epoch_val_loss`, `best_epoch`, `parameter_count`,
`timings.training_total_seconds` and `timings.steady_state_seconds_per_epoch`.
The primary ordering key is `val_accuracy`; `val_loss` is for convergence and
overfitting diagnosis; the parameter count and the timings are for the
accuracy-versus-efficiency discussion. None of them is the official test set.

## 5. Compare configurations (validation only - do NOT use the test set)

After running the experiments in sections 6 and 7, collect them:

```bash
python src/collect_results.py --results-dir results --stage selection
```

**Writes** `results/selection_summary.csv` and
`results/figures/selection_summary.png`, and prints:

```text
====================================================================================================
SELECTION STAGE - compare configurations by validation metrics only
====================================================================================================
experiment               res repr    hidden      val_acc   E*  val_loss    params  train_s
<best first>             ...  ...     ...          0.<...>  ...  0.<...>    <...>     <...>
...
```

The right-hand panel of the figure plots `val_accuracy` against the parameter
count, which is the accuracy/efficiency evidence the report needs when comparing
e.g. 32x32 against 128x128.

**This table contains no test accuracy on purpose.** Ranking configurations by
their test accuracy is precisely what would make the final test number no longer
an independent estimate. If you want a test number for a configuration, that
configuration has to become the frozen final one (section 8).

**How to choose.** Pick the configuration with the best `val_accuracy`. Read
`val_loss` next to it to check the run converged rather than oscillating. Then
consider the parameter count and training time - a resolution that buys a
negligible validation gain for a large parameter increase is a discussable
trade-off, not an automatic win. Record `E*`, the best epoch of the chosen
configuration.

## 6. Experiment set A - preprocessing (required by the task)

These are **controlled**: one factor changes at a time relative to the baseline.
Each command is the baseline command with one edit.

**Do not run `evaluate.py` on these.** Run each variant in the selection stage,
then compare them with `collect_results.py --stage selection` (section 5). Running
`evaluate.py` on every variant would make the official test set part of
selection, and `evaluate.py` will refuse a selection-stage checkpoint anyway
unless you explicitly override it.

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pre_res64 --stage selection \
  --input-size 64 --representation gray --resize direct \
  --hidden-sizes 256 --epochs 20 --batch-size 128 --learning-rate 1e-3
```

### A1. Input resolution: 64 instead of 32

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pre_res64 --stage selection \
  --input-size 64 --representation gray --resize direct \
  --hidden-sizes 256 --epochs 20 --batch-size 128 --learning-rate 1e-3
```

Why it matters: 64x64 means 4096 input features instead of 1024, so the first
layer alone has 4x the parameters. Resolution is the clearest
effectiveness-versus-efficiency knob for an MLP, which is exactly why the
assignment names resizing/padding as a preprocessing topic. Compare
`val_accuracy` **and** `parameters` in the selection table.

### A2. Grayscale vs binary

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pre_bin32 --stage selection \
  --input-size 32 --representation binary --threshold-from-train --resize direct \
  --hidden-sizes 256 --epochs 20 --batch-size 128 --learning-rate 1e-3
```

`--threshold-from-train` derives the threshold with Otsu's method on **training
images only**, and the printed `preprocessing` block will show
`'threshold_source': 'dataset_train_otsu'` with the numeric value. Nothing is
assumed: if you want to see the sensitivity to that threshold, run a second
binary experiment with an explicitly different value, e.g. `--threshold 0.5`
(which then reports `'threshold_source': 'provided'`). Both variants are honest
experiments; the difference is only whether the value was derived or chosen.

Note the convention: after binarisation the glyph is `1` and the background is
`0`, the same as the grayscale path, so the two representations differ only in
how much intensity information they keep.

### A3. Direct resize vs aspect-preserving resize + padding

On the **dataset** this factor is identical to the baseline by construction: the
dataset images are already square, so `aspect_pad` adds no padding there. Its
effect appears only on the non-square Task 6 crops.

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pre_pad32 --stage selection \
  --input-size 32 --representation gray --resize aspect_pad \
  --hidden-sizes 256 --epochs 20 --batch-size 128 --learning-rate 1e-3
```

**Expected:** `pre_pad32` (`aspect_pad`) and `baseline_gray32` (`direct`) should
show the same `val_accuracy` (or differ only in the last digits), because the
padding path is never exercised on square inputs. In the reported experiments both
came out at 0.992481 validation accuracy with the same validation loss, which is
why the choice between them had to be argued from the geometry of the Task 6 crops
rather than from a dataset-side accuracy difference. If your two runs differ a lot,
something other than the resize mode changed - re-check the commands.

Choose between `direct` and `aspect_pad` from the dataset-side validation evidence
(they will be equal on this dataset), plus the reasoning that padding preserves the
aspect ratio of the non-square chip crops. The Figure 1 difference is measured
later, as post-hoc analysis (section 9), and cannot feed back into the choice.

### A4. Normalization

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pre_zm32 --stage selection \
  --input-size 32 --representation gray --resize direct \
  --normalization zero_mean \
  --hidden-sizes 256 --epochs 20 --batch-size 128 --learning-rate 1e-3
```

`zero_mean` is the fixed documented map `x -> 2x - 1` (range [0,1] -> [-1,1]). It
is deliberately **not** a per-image mean/std standardization, because per-image
statistics would differ between the dataset and the chip crops and would leak
that difference into the features.

---

## 7. Experiment set B - architecture and hyperparameters

Again one factor at a time, all on the same split, all in the **selection** stage.
Every command carries `--stage selection`.

**Which of these were actually executed in the reported experiments:**

| group | executed? |
|---|---|
| B1 width/depth `arch_w512`, `arch_512_256` | **yes** - in `results/selection_summary.csv` |
| B1 `arch_linear` (no hidden layer) | **no** - not executed. Passing an empty `--hidden-sizes ""` is awkward from Windows PowerShell, so this one was never completed |
| B3 learning rate `lr_1e-4`, `lr_3e-3` | **yes** - in `results/selection_summary.csv` |
| B2 dropout / weight decay | **no** - not executed |
| B4 batch size | **no** - not executed |

The three unexecuted groups are kept below as **optional examples** so the
commands are available if someone wants to continue the investigation. They are
not completed results and must not be presented as such.

### B1. Depth and width

`arch_w512` and `arch_512_256` below are the two that were run; `arch_linear` is an
optional example that was not completed.

```bash
# OPTIONAL EXAMPLE - NOT EXECUTED: no hidden layer at all (pure linear model).
# The empty --hidden-sizes "" argument is awkward to pass from Windows PowerShell.
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name arch_linear --stage selection --input-size 32 --hidden-sizes "" --epochs 20

# baseline depth/width for reference: 256 (the run in section 4)

# wider - EXECUTED
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name arch_w512 --stage selection --input-size 32 --hidden-sizes 512 --epochs 20

# two hidden layers - EXECUTED
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name arch_512_256 --stage selection \
  --input-size 32 --hidden-sizes 512,256 --epochs 20
```

Then compare them with the selection table (section 5) - **not** with
`evaluate.py`:

```bash
python src/collect_results.py --results-dir results --stage selection
```

Reported outcome: `arch_w512` reached a lower validation accuracy than the 256-wide
baseline despite ~2x the parameters, and `arch_512_256` matched the best accuracy
with ~2.5x the parameters. That is why the 256-wide single hidden layer was
retained.

### B2. Regularization: dropout and weight decay

**OPTIONAL EXAMPLES - NOT EXECUTED in the reported experiments.** No
`reg_dropout` or `reg_wd` record exists, so nothing here should be cited as a
regularization result.

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name reg_dropout --stage selection --input-size 32 --hidden-sizes 512 \
  --dropout 0.3 --epochs 20

python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name reg_wd --stage selection --input-size 32 --hidden-sizes 512 \
  --weight-decay 1e-4 --epochs 20
```

If you do run them, compare against `arch_w512` in the selection table: if
`arch_w512` overfits (train accuracy much higher than `val_accuracy` in the history
JSON) and the regularized runs do not, that is the evidence that would justify the
regularization - and if they do not overfit, say that too. Regularization is not
automatically an improvement.

### B3. Learning rate

`lr_1e-4` and `lr_3e-3` below were executed; the `1e-3` baseline is the run from
section 4.

```bash
for lr in 1e-4 3e-4 1e-3 3e-3; do
  python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
    --exp-name lr_${lr} --stage selection --input-size 32 --hidden-sizes 256 \
    --epochs 20 --learning-rate ${lr}
done
```

A learning rate that is too high usually shows up as a flat or oscillating loss
in the printed per-epoch line; too low shows as steady but slow improvement
within 20 epochs.

Reported outcome: `1e-4` converged too slowly within the fixed 20-epoch budget
(much lower validation accuracy), while `3e-3` tied the `1e-3` best accuracy but
with a noisier trajectory, so `1e-3` was retained.

### B4. Batch size

**OPTIONAL EXAMPLE - NOT EXECUTED in the reported experiments.** No `bs_*` record
exists.

```bash
for bs in 32 128 512; do
  python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
    --exp-name bs_${bs} --stage selection --input-size 32 --hidden-sizes 256 \
    --epochs 20 --batch-size ${bs}
done
```

---

## 8. Freeze the configuration, then retrain on the full official 75%

This is stage 2 of 2, and it is the only place where the whole training portion is
used. Selection is over by this point.

**Selection rule.** Take the configuration with the best `val_accuracy` in the
selection table, check its `val_loss` for convergence, and consider its parameter
count and training time. Its `best_epoch` is `E*`. The official test set has not
been involved in any of this.

### 8.1 Retrain for exactly E* epochs on all 5334 training samples

```bash
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pre_pad32 \
  --stage final --retrain-from results/experiments/pre_pad32.json \
  --input-size 32 --representation gray --resize aspect_pad --normalization unit \
  --hidden-sizes 256 --activation relu --dropout 0.0 \
  --batch-size 128 --learning-rate 1e-3 --weight-decay 0.0 \
  --seed 42 --device auto
```

This is the command whose output is reported: `pre_pad32` uses `aspect_pad`, and
`--retrain-from results/experiments/pre_pad32.json` takes `E* = 20` from that
selection record.

Note what is **not** passed: `--epochs` and `--val-fraction`. `E*` comes from the
selection record, and the final stage has no validation subset by design - it
trains on everything for a fixed number of epochs with no early stopping. The
model is re-initialised, so this is not a continuation of the selection run.

**Writes:**

| path | content |
|---|---|
| `models/pre_pad32_final.pt` | FINAL checkpoint - the only one to evaluate |
| `results/experiments/pre_pad32_final.json` | final-stage record |
| `results/experiments/pre_pad32_final_history.json` | per-epoch history |

**Expected output shape:**

```text
========================================================================
Task 7-2 MLP training: pre_pad32  [stage: final]
========================================================================
device           : cuda / cpu
preprocessing    : {'input_size': 32, 'resize': 'aspect_pad', 'representation': 'gray',
                    'threshold': None, 'threshold_source': 'none',
                    'polarity': 'auto_dark_bg', 'normalization': 'unit'}
architecture     : 1024 -> 256 -> 7 (relu)
epochs           : <E*>  (E* taken from results/experiments/pre_pad32.json)
dataset root     : <...>/data
split root       : <...>/ME5411_Project-member-c-task7-cnn
train rows       : 5334 (fitting on 5334)
test rows        : 1778 in the shared split (not loaded here; only src/evaluate.py reads the test set)
parameters       : 264,199
epoch   1/<E*>  train loss <...> acc <...>  <t>s
...
epoch <E*>/<E*>  train loss <...> acc <...>  <t>s

training finished: <t>s total, best epoch <n> (train_accuracy=<v>)
final stage: trained for exactly E* = <E*> epochs on all 5334 official training
samples, no validation, no early stopping. This is the checkpoint to evaluate on
the test set, once.
checkpoint       : <...>/models/pre_pad32_final.pt
```

**Checks:**

1. `fitting on 5334` with **no** `validating on` part. If a validation subset
   appears, the stage flag did not take effect.
2. `epochs : <E*>` matches the `best_epoch` shown in the selection record for the
   same experiment. If it does not, you pointed `--retrain-from` at the wrong file
   or edited the record.
3. The per-epoch line has **no** `val loss / val acc` columns - there is no
   validation subset in this stage.
4. The checkpoint filename ends in `_final`, and `--stage` is reported as `final`
   in the banner.

### 8.2 Evaluate once on the official test split

```bash
python src/evaluate.py --checkpoint models/pre_pad32_final.pt \
  --split-file "$SPLIT" --dataset-root "$DATA" \
  --batch-size 256 --timing-batch-size 256 --timing-warmup-batches 5 \
  --timing-single-samples 256 --device auto
```

If you accidentally point this at a selection-stage checkpoint it refuses:

```text
refusing to evaluate a stage='selection' checkpoint on the official test set.
The protocol is:
  1. run selection-stage training for candidate configurations;
  2. choose the configuration and E* from validation metrics only;
  3. retrain for E* epochs on the full official 75% with
     train.py --stage final --retrain-from <selection record>;
  4. evaluate THAT checkpoint here, once.
```

That refusal is the guard that keeps the test set out of selection. Do not use
`--allow-selection-stage` for anything you intend to report.

**Writes:**

```text
results/experiments/pre_pad32_final_test.json
results/experiments/pre_pad32_final_test_predictions.csv
results/figures/pre_pad32_final_confusion_matrix.png
results/figures/pre_pad32_final_training_curves.png
results/figures/pre_pad32_final_test_errors.png     (only if there are errors)
```

**Expected output shape:**

```text
========================================================================
Task 7-2 evaluation: pre_pad32
========================================================================
checkpoint       : <...>/models/pre_pad32_final.pt
checkpoint stage : final
epochs trained   : <E*> (E*)
trained on       : 5334 samples (full official 75%)
device           : cuda / cpu
preprocessing    : {...same as training...}
parameter count  : 264,199
test samples     : 1778 (official 25% side of the shared split)

overall accuracy : 0.<...>  (<n>/1778)

 class  support  precision   recall       f1
     0      254     0.<...>  0.<...>  0.<...>
     ...
  macro                  ...       ...  0.<...>

confusion matrix (rows true, columns predicted)
            0       4       7       8       A       D       H
       0   <..>
...

largest confusions
  true <X> -> predicted <Y>: <count> (<p>% of the true <X> samples)

batched inference: <v> ms/sample (<v> samples/s, batch 256, device cuda/cpu)
single-sample    : <v> ms/sample (<v> samples/s, batch 1, device cuda/cpu)
```

**How to read this:**

* `checkpoint stage : final` is the line that makes this number reportable. If it
  says `selection`, stop - the test number is not a valid final estimate.
* `preprocessing` must match what you trained with. Inference rebuilds it from
  the checkpoint, so a mismatch here would mean a broken checkpoint.
* Row sums of the confusion matrix must each equal the per-class support (254).
  This is a quick sanity check that the matrix is not mis-labelled.
* The confusion matrix is where the interesting Task 7 content lives. For this
  character set, watch `0` vs `D` and `8` vs `0` / `4` vs `A`: those are the
  shapes that share strokes. Whatever you actually see is the finding.
* `single-sample` is usually much slower per sample than the batched figure. That
  is expected: at batch 1 each call pays the full Python/dispatch overhead. This
  is the honest latency for the 10-character chip case.

### 8.3 Collect the final table

```bash
python src/collect_results.py --results-dir results --stage final
```

Writes `results/final_summary.csv` and `results/figures/final_summary.png`. Only
frozen final models should appear here.

---

## 9. Figure 1 inference, then optional post-hoc analysis

Prerequisite: the Task 6 outputs must exist, and the final configuration and the
official test evaluation must already be complete. This step is **after** all
selection.

```bash
python src/infer_chip.py --checkpoint models/pre_pad32_final.pt \
  --task6-dir "$TASK6" --crop-kind binary
```

**Expected output shape:**

```text
========================================================================
Figure 1 inference (Task 7-2 MLP): pre_pad32
========================================================================
checkpoint       : <...>/models/pre_pad32_final.pt
task6 dir        : <...>/task6
crop kind        : binary
preprocessing    : {...}
Task 6 reference : HD44780A00 (stored by Tasks 1-6; manual check only)
characters       : 10

  # file                          pred       p  reference
  1 char_01_binary.png               H   0.<...>  H
  2 char_02_binary.png               D   0.<...>  D
  ...
 10 char_10_binary.png               0   0.<...>  0

predicted string : <10 characters>
inference time   : <ms> ms for 10 characters (<ms> ms/character, batch 1, device cuda/cpu)
reference string : HD44780A00
character match  : <n>/10 (<p>%)
NOTE: this comparison is for reporting only. The reference text was not used to
select the model or its preprocessing.
```

**Writes:**

```text
results/chip_inference/pre_pad32_chip_predictions.json
results/chip_inference/pre_pad32_chip_predictions.csv
results/figures/pre_pad32_chip_predictions.png
```

**How to read this.** The `reference` column comes from Task 6 and is only a human
check. A predicted string that differs from `HD44780A00` is a normal outcome, and
it is one of the most useful results in the whole task: it quantifies the domain
gap that Task 7-3 needs to discuss. Do not go back and change the model because
of it.

If the Task 6 files are missing, this step stops with:

```text
Task 6 index not found: <...>/index.csv
Task 7-2 does not segment the chip image itself. Run Tasks 1-6 first and point
--task6-dir at the directory holding index.csv plus char_01_binary.png ...
```

That message is the intended behaviour: this module never re-segments the chip
with a different algorithm.

### 9.1 Optional post-hoc comparison: direct resize vs padding on Figure 1

Only if you want this for the report, and only now. To compare, you need a second
frozen final model that differs *only* in the resize mode, which means running the
full stage-2 retrain again for that variant before this step:

```bash
# a second frozen final model, identical except resize=aspect_pad
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pad_variant --stage selection \
  --input-size 32 --representation gray --resize aspect_pad \
  --hidden-sizes 256 --epochs 20 --batch-size 128 --learning-rate 1e-3

python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name pad_variant --stage final \
  --retrain-from results/experiments/pad_variant.json \
  --input-size 32 --representation gray --resize aspect_pad \
  --hidden-sizes 256 --batch-size 128 --learning-rate 1e-3

# post-hoc: compare the two frozen models on the chip only
python src/infer_chip.py --checkpoint models/pre_pad32_final.pt \
  --task6-dir "$TASK6" --tag chip_direct
python src/infer_chip.py --checkpoint models/pad_variant_final.pt \
  --task6-dir "$TASK6" --tag chip_pad
```

**This post-hoc Figure 1 comparison is for analysis only and was not used for
preprocessing, model, or hyperparameter selection.** The frozen final model is
not changed, whatever this comparison shows. Report it as a domain-gap
observation at the end of the analysis, not as a justification for the choice.

---

## 10. Notebook

```bash
jupyter notebook
```

Open `notebooks/task7_2_analysis.ipynb`, edit the three paths in the first cell
so they match `$SPLIT`, `$DATA` and `$TASK6`, then **Restart & Run All**.

**Expected:** section A lists the class table and the split table; section B shows
the domain-gap crops and the preprocessing comparison grid; section C builds the
**selection** table from `results/experiments/*.json` and plots validation
accuracy; section D groups validation accuracy by the factor you varied; section E
shows the frozen final model's official test result; section F shows the chip
predictions and the post-hoc comparison; section G reports the SVM only if you ran
section 12.

If a step has not been run yet the notebook prints a sentence telling you which
command is missing. It never shows placeholder numbers.

---

## 11. Optional - SVM baseline (independent of the MLP)

Skip this entirely if you are short of time. Task 7-2 is complete without it, and
the MLP is the primary route. **Do this only after the MLP pipeline is finished**;
it must not be allowed to complicate the main experiments.
Nothing in sections 1-10 imports scikit-learn.

Note that `train_svm.py` has no `--stage` flag: it evaluates on the test split
directly, so treat its test number as a secondary baseline result and say so,
rather than mixing it into the selection protocol that the MLP pipeline follows.

```bash
python src/train_svm.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name svm_hog32 --input-size 32 --feature-source hog \
  --hog-cell 8 --hog-block 2 --hog-bins 9 \
  --kernel rbf --C 10 --gamma scale
```

**Expected output shape:**

```text
feature source   : hog
HOG              : cells 8, blocks 2x2, bins 9 -> 324 features
feature vector   : 324 values per image
train samples    : 5334
test samples     : 1778 (official 25% side of the shared split)
feature matrix   : train (5334, 324), test (1778, 324) (<t>s to extract)

overall accuracy : 0.<...> ...
...
support vectors  : <n>
training time    : <t>s
batched inference: <v> ms/sample (batch 256, cpu)
single-sample    : <v> ms/sample (batch 1, cpu)
```

**Writes** `models/svm_hog32_svm.joblib`,
`results/experiments/svm_hog32.json`, plus a confusion-matrix figure, an error
gallery and a predictions CSV - the same artefact set and the same metric
definitions as the MLP.

**Checks:**

* `feature vector : 324` follows from the geometry: a 32x32 image with 8x8 cells
  gives a 4x4 cell grid, a 2x2 block with stride 1 gives 3x3 = 9 blocks, and each
  block holds `2*2*9 = 36` values, so `9 * 36 = 324`.
* `support vectors : <n>` is the SVM's size measure. **Do not compare it directly
  with the MLP's parameter count** - they are different units. The JSON records
  `estimated_stored_floats` as the comparable figure.
* The SVM trains on the CPU with scikit-learn. Its timing is therefore **not**
  comparable with a GPU MLP timing; each record states its device.

Two more honest variants, if you want a wider comparison:

```bash
# pixels instead of HOG
python src/train_svm.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name svm_pixels32 --input-size 32 --feature-source pixels --kernel rbf --C 10

# cross-validated tuning on the TRAINING side only
python src/train_svm.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name svm_hog32_tuned --input-size 32 --feature-source hog \
  --kernel rbf --tune --tune-C 1,10,100 --tune-gamma scale,0.01,0.001 --cv-folds 3
```

`--tune` never touches the official test split; the record shows the search space,
the winning values and the cross-validation accuracy that justified them.

Optional chip inference for the SVM:

```bash
python src/infer_chip_svm.py --model models/svm_hog32_svm.joblib --task6-dir "$TASK6"
```

---

## 12. What "done" looks like

| # | artefact | produced by |
|---|---|---|
| 1 | `models/<exp>_final.pt` | section 8.1 |
| 2 | one selection record per configuration | sections 4, 6, 7 |
| 3 | `results/selection_summary.csv` + `selection_summary.png` | section 5 |
| 4 | `results/experiments/<exp>_final.json` + `_final_history.json` | section 8.1 |
| 5 | `results/experiments/<exp>_final_test.json` + predictions CSV | section 8.2 |
| 6 | `results/figures/<exp>_final_confusion_matrix.png` etc. | section 8.2 |
| 7 | `results/final_summary.csv` + `final_summary.png` | section 8.3 |
| 8 | `results/chip_inference/<exp>_chip_predictions.{json,csv,png}` | section 9 |
| 9 | `results/audit_dataset.json`, `audit_task6.json`, audit figures | section 3 |
| 10 | *(optional)* `results/experiments/svm_*.json` | section 11 |
| 11 | executed notebook with the report tables and figures | section 10 |

## 13. Quick smoke test of the whole chain

If you want to confirm the code runs before committing to the full experiments,
use a small slice. **These flags produce results that must not be reported as
official numbers**, and the records say so themselves
(`"limited_smoke_test": true`):

```bash
# selection stage, 2 epochs, tiny budget
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name smoke --stage selection --input-size 32 --epochs 2

# final stage for the smoke configuration
python src/train.py --split-file "$SPLIT" --dataset-root "$DATA" \
  --exp-name smoke --stage final --retrain-from results/experiments/smoke.json \
  --input-size 32

# a deliberately limited test pass, for wiring only
python src/evaluate.py --checkpoint models/smoke_final.pt \
  --split-file "$SPLIT" --dataset-root "$DATA" --limit-test 200
```

`evaluate.py` prints `WARNING: --limit-test 200 - this is a smoke test, not the
official evaluation` and stores `"limited_smoke_test": true` in the JSON, so a
smoke result can never be mistaken for a real one later.

## 14. Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'torch'` | wrong interpreter | `conda activate me5411_task72`, then `python src/check_env.py` |
| `shared split file not found` | `$SPLIT` wrong | it lives in the Task 7-1 branch under `data/splits/split.csv` |
| `does not contain the seven class folders` | `$DATA` points at the repo root instead of `data` | append `/data`, or point at `data/dataset_2026` |
| `RESULT: verification FAILED` with duplicate paths | a hand-edited `split.csv` | restore it from the Task 7-1 branch; do not re-split by hand |
| `convention check: FAIL` in the audit | the preprocessing convention regressed | stop and report it; the pipeline is no longer producing background=0/foreground=1 |
| `--stage final needs --retrain-from` | final stage without E* | pass `--retrain-from results/experiments/<exp>.json` from the selection run |
| `is a 'final'-stage record, not a selection-stage record` | pointed `--retrain-from` at the wrong file | use the selection record (no `_final` suffix) |
| `refusing to evaluate a stage='selection' checkpoint` | tried to test a non-final model | retrain with `--stage final`, or use `--allow-selection-stage` for a smoke test only |
| `Task 6 index not found` | Tasks 1-6 have not been run / `$TASK6` wrong | run the Tasks 5-6 branch first |
| `representation='binary' needs a threshold` | forgot the threshold | add `--threshold-from-train` or `--threshold 0.5` |
| `polarity must be one of (...)` | an old `auto_white_bg` value | use `--polarity auto_dark_bg`; there is no deprecated alias |
| `--device cuda was requested but ... is False` | no usable GPU | use `--device auto` or `--device cpu` |
| a CUDA out-of-memory error during training | batch size too large for the GPU | lower `--batch-size` (the MLP is small; 128 usually fits) |
| `input size N is not a multiple of the HOG cell size` | SVM feature geometry | use `--input-size 32` or `64` with `--hog-cell 8` |
| SVM step: `needs scikit-learn and joblib` | optional dependency absent | `pip install scikit-learn joblib`, or skip section 11 |
| notebook: `Set CHOSEN to one of: [...]` | the final-evaluation cell needs a selection | set `CHOSEN = "<final experiment name>"` in that cell |

## 15. Honesty rules this implementation follows

Worth restating, because they are part of the deliverable:

1. No accuracy, timing or confusion-matrix number is written by hand anywhere.
   `results/` and `models/` ship empty of results; the files appear only when you
   run the code.
2. Training reads only `dataset_2026` rows marked `train`, and in fact does not
   load the test images at all. The official test rows are read only by
   `evaluate.py`, and it refuses a checkpoint that is not the frozen final model.
   The Task 6 crops are read only by the two inference scripts.
3. All configuration selection (preprocessing, architecture, hyperparameters, and
   the epoch count E*) uses a validation subset carved out of the **training**
   side. The official test set and Figure 1 are never used to choose anything.
4. The chip reference text is compared only after predictions exist, and only for
   the report. A post-hoc Figure 1 comparison, if you do one, is labelled as such
   and does not change the frozen configuration.
5. Every default is labelled an implementation default in the code, in the
   README and here. None of them is presented as a project requirement.
6. The padding value is not configurable, because padding *is* the background and
   the background is fixed at 0. A second independent convention is exactly what
   allowed padding to contradict polarity before, so the option was removed
   rather than defaulted correctly.
