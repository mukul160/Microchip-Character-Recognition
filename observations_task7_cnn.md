# Task 7-1 CNN: experiment record

Measured facts from `results/task7_cnn/` for writing the Task 7-1 section and the 7-3 comparison.
Interpretation and conclusions belong in the report section; this file only records what was run and observed.

## Setup
- Data: shared split (5,334 train / 1,778 test); 10% of train held out as validation (532 images,
  stratified, seed 42). One validation error = 0.19%, one test error = 0.056%.
- Input conversion (`src/char_preprocess.py`, same for dataset and chip): white character on black →
  crop to bounding box → pad to square → 12% margin → 32×32.
- Final model: 3 × [Conv3×3-BN-ReLU-MaxPool] (32-64-128) → flatten 4×4×128 → Dropout 0.3 → FC 128 → ReLU →
  Dropout 0.3 → FC 7; 356,071 parameters. Adam (lr 1e-3, weight decay 1e-4), batch 64, cosine schedule,
  15 epochs, cross-entropy; weights of the best-validation epoch are kept.
- Selection rule: compare configurations on validation accuracy; test and chip results are recorded but
  not used for selection.

## Development history
| version | change | test | chip |
|---|---|---|---|
| v1 (9 Oct) | 64×64, global average pooling head, 15-25 epochs | 0.936 - 0.969 | 7/10 - 8/10 |
| v2 | 32×32, same GAP head | 0.9871 | `A044780A00` 8/10 |
| final | 32×32, flatten head | 0.9961 | `HD44780A00` 10/10 |

The five v1 runs (pad vs stretch, with/without augmentation) are in `results/task7_cnn/v1_runs.csv`.
The v1 explanation "aspect-ratio shortcut" was not confirmed with the flatten head: pad and stretch both give
10/10 on the chip (see seed repeats).

## Sensitivity study (seed 42; baseline + 26 variants: 24 single-setting, 2 combined: no-crop+stretch, affine+stroke; no crop also means margin 0): `sensitivity_summary.csv`, figure `T7_1_09` (repo only; the report uses tables)
- Test accuracy range over all 27 runs: 0.9871 (GAP head) to 0.9978 (stretch).
- Validation accuracy 1.0000 for 10 settings: baseline, channels 64-128-256, 4 conv blocks, input 64,
  stretch, margin 0.25, lr 3e-4, lr 3e-3, dropout 0.0, dropout 0.5. No setting exceeds the baseline on
  validation; the baseline (smallest/fastest of the tied settings) is kept.
- Lowest validation: GAP head 0.9868, affine+stroke augmentation 0.9925, lr 1e-4 0.9944.
- Training time (CPU, 1 thread): input 16 → 35 s, 32 → 114 s, 48 → 323 s, 64 → 547 s;
  channels 16-32-64 → 42 s, 64-128-256 → 277 s; 5 epochs → 37 s, 30 epochs → 220 s.
- Train accuracy below 0.99 only with: GAP head (0.987), affine augmentation (0.988), affine+stroke
  augmentation (0.942), lr 1e-2 (0.971).
- Chip: 10/10 in 17 of 27 runs. All 10 runs with a chip error misread position 2, `D` → `0`;
  the GAP-head run additionally misreads position 1, `H` → `A`.
  The Task 6 crop of this D touches the ROI border (`touches_roi_border = True` in Task 6 `index.csv`).
  In the saved model, D is still the least confident chip character (0.80; second choice 0 with 0.20).

## Seed repeats (seeds 42, 1, 2): `seed_repeats.csv`, figure `T7_1_10`
| config | val (mean) | test mean ± std | chip correct |
|---|---|---|---|
| baseline | 1.0000 | 0.9959 ± 0.0003 | 10, 10, 10 |
| GAP head | 0.9906 | 0.9861 ± 0.0037 | 8, 10, 10 |
| stretch | 1.0000 | 0.9979 ± 0.0014 | 10, 10, 10 |
| no crop | 0.9987 | 0.9959 ± 0.0014 | 10, 10, 10 |
| affine augmentation | 0.9968 | 0.9962 ± 0.0012 | 10, 10, 10 |
| input 16 | 0.9968 | 0.9953 ± 0.0038 | 9, 10, 10 |
| binarize | 0.9981 | 0.9951 ± 0.0009 | 10, 10, 10 |

- Stretch and baseline tie on validation (1.0000 for all three seeds); the higher stretch test mean
  (+0.20%, ~3.6 test images) is only visible on the test set.
- With seed 42 the GAP head gives 8/10 on the chip; seeds 1 and 2 give 10/10.

## Final model (5 seeds): `final/summary.json`
- Test accuracy 0.9954 ± 0.0012 (per seed 0.9961, 0.9955, 0.9961, 0.9933, 0.9961); chip 10/10 for all seeds.
- Saved model (seed 42): 7 test errors, all A or H written in calligraphic script fonts
  (A→H ×2, A→8 ×2, H→A ×2, H→D ×1; figure `T7_1_06`). Classes 0, 4, 7 have no errors.
- Best validation epoch (first epoch with the highest validation accuracy) 13, 10, 7, 4, 7 for seeds 42, 1, 2, 3, 4;
  training loss falls from 0.3-0.4 to 0.001-0.002 (figure `T7_1_04`).
- Gray-foreground chip crops (`--kind gray`) also give `HD44780A00`.

## Efficiency (2-core CPU, no GPU)
Parameters 356,071 (1.4 MB); training 55.7 s per run (3.7 s/epoch); inference 0.32 ms/image batched,
0.65 ms/image single. Task 7-2 timings were measured on a different computer.
