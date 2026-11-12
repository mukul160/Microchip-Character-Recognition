# `results/task7_2_svm_sweep/`: SVM preprocessing and feature sensitivity

Every file here was written by `src/run_svm_sweep.py`, which runs `src/train_svm.py` and
`src/infer_chip_svm.py` once per variant. Interpretation belongs in the report; this file only
records what was run and measured.

## Protocol
- Starting point: the final SVM (`svm_hog32_tuned`): 32 x 32, direct resize (stretch), grayscale,
  HOG with 8 px cells, 2 x 2 blocks, 9 bins (324 features), standardised, RBF kernel.
- One factor changed per variant. Each variant gets its own C (1, 10, 100) and gamma
  (scale, 0.01, 0.001) by 3-fold stratified CV on the 5,334 training images (seed 42).
- Comparison metric: CV accuracy. Test accuracy (1,778 images) and the chip prediction are
  recorded for information and were not used to choose anything.
- The baseline row reproduces `results/experiments/svm_hog32_tuned.json` exactly
  (CV 0.9949, test 0.9972, C = 100, gamma = 0.001, 623 support vectors).

## Files
| file | content |
|---|---|
| `sweep_summary.csv` | one row per variant: features, chosen C / gamma, CV and test accuracy, chip prediction, `chip_kernel_min`, support vectors, training time, inference time |
| `experiments/svm_<variant>.json` | full record written by `train_svm.py` |
| `chip_inference/svm_<variant>_chip_predictions.csv` | per-character chip prediction |
| `figures/` | confusion matrices and error galleries written by the scripts |
| `logs/` | console output of every run |
| `models/` | the SVM bundles (not tracked by git; rebuilt by the script) |
| `../../report_figs/T7_2_SVM_01_sweep.png` | CV / test accuracy and chip prediction per variant (written when `run_svm_sweep.py` is run; not shipped, because the report uses the redrawn `T7_2_SVM_01_sweep_v2.png`) |

## Measured results
| variant | CV acc | test acc | chip | `chip_kernel_min` |
|---|---|---|---|---|
| baseline | 0.9949 | 0.9972 | `HD4A780A00` 9/10 | 0.19 |
| aspect-preserving pad | 0.9949 | 0.9972 | `HD44780A00` 10/10 | 0.36 |
| input 16 | 0.9895 | 0.9933 | `HD44780A00` 10/10 | 0.42 |
| input 48 | 0.9904 | 0.9966 | `HHHHHHHHHH` 1/10 | 1.9e-15 |
| input 64 | 0.9814 | 0.9921 | `HHHHHHHHHH` 1/10 | 0 |
| binary input | 0.9792 | 0.9809 | `HD4A780A00` 9/10 | 0.058 |
| raw pixels | 0.9807 | 0.9888 | `AAAAAAAAAA` 1/10 | 0 |
| pixels + HOG | 0.9884 | 0.9927 | `DDDDDDDDDD` 1/10 | 0 |
| HOG cell 4 | 0.9798 | 0.9882 | `AAAAAAAAAA` 1/10 | 0 |
| HOG cell 16 | 0.9914 | 0.9949 | `AD44780A00` 9/10 | 0.45 |
| HOG bins 6 | **0.9959** | 0.9978 | `HD4A780A00` 9/10 | 0.38 |
| HOG bins 12 | 0.9934 | 0.9961 | `HDAA780A00` 8/10 | 0.063 |
| HOG block 1 x 1 | 0.9918 | 0.9955 | `HD44780A00` 10/10 | 0.74 |
| HOG block 3 x 3 | 0.9949 | 0.9966 | `HD4A780A00` 9/10 | 0.16 |

- Padding instead of stretching gives the same CV and test accuracy as the baseline and the same
  C, gamma and support vectors (the dataset images are square, so both modes produce the same
  dataset inputs); only the chip crops, which are about 0.72 wide-to-tall, are converted
  differently. The chip result changes from 9/10 to 10/10.
- Highest CV accuracy: HOG with 6 bins (0.9959), chip 9/10 (4 -> A).
- Five variants predict one class for all 10 chip characters. For exactly these five,
  `chip_kernel_min` (over the chip characters, the largest RBF kernel value to any support vector,
  then the smallest of those) is at most 2e-15; for all other variants it is 0.058 or more.
  For comparison, for 200 random test images the median of the largest kernel value is 0.64-0.93
  (one-off check of 10 variants: baseline, pad, input 16 / 48 / 64, pixels, pixels + HOG,
  HOG cell 4 / 16, block 1 x 1; not part of the script).
- `src/features.py`: the raw-pixel branch did not flatten the images and failed for
  `--feature-source pixels / both` (that experiment had not been run before). Fixed by flattening
  each image; the HOG path is unchanged.
