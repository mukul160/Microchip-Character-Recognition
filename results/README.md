# `results/` - measured results, and how they are separated

Everything here was produced by running the code in `src/`. No value in this
folder was typed by hand.

## The three result groups, kept deliberately apart

| file / folder | produced by | what it is |
|---|---|---|
| `selection_summary.csv` + `figures/selection_summary.png` | `src/collect_results.py --stage selection` | The **9 completed selection experiments**, compared by validation metrics only. This table contains no test accuracy on purpose. |
| `final_summary.csv` + `figures/final_summary.png` | `src/collect_results.py --stage final` | The **frozen final MLP** scored on the official test set. Exactly one row. |
| `experiments/` | `src/train*.py`, `src/evaluate.py` | All raw records: per-run configuration, per-epoch history, per-sample predictions. |
| `experiments/svm_*.json` | `src/train_svm.py` | The **optional SVM baseline**, a supplementary result. It is not written into either summary CSV, because `train_svm.py` has no two-stage protocol. `collect_results.py` prints it in its own console block instead. |

The separation matters: `final_summary.csv` means "the frozen MLP evaluated once
on the official test set", and the optional SVM is not allowed to change that
meaning. A selection-stage record carries validation metrics and no test metrics;
a final-test record carries test metrics. Keeping them in separate files is what
prevents the test set from quietly becoming a selection set. `collect_results.py`
classifies a record from its **content** (presence of an `effectiveness` block,
and the `kind` field), not from its filename.

## The 9 selection runs, and what was not run

`selection_summary.csv` contains exactly these, matching the reported experiments:

```text
baseline_gray32   pre_res64     pre_bin32    pre_pad32     pre_zm32
arch_w512         arch_512_256  lr_1e-4      lr_3e-3
```

No record exists for a hidden-layer-free model (`arch_linear`), for dropout, for
weight decay, or for batch-size sweeps. Those are supported by the code but were
**not executed**, so they are not results and `RUN_GUIDE.md` marks them as optional
examples.

## Key narrative files

| path | content |
|---|---|
| `audit_dataset.json` | Dataset counts, sampled sizes/modes, per-class intensity, and the `convention_check` block proving `background = 0` / `foreground = 1` after preprocessing. |
| `audit_task6.json` | Task 6 crop geometry and polarity, with each crop's `after_preprocessing.border_median` (= 0.0 for all ten) and its own `convention_check`. Figure 1 derived: inspection only. |
| `experiments/pre_pad32_test.json` | The reported official test result: 98.99% (1760/1778), macro F1 0.9899, confusion matrix, largest confusions, per-class metrics, parameter count, timing conditions. |
| `experiments/pre_pad32_final.json` | Final-stage training record: 5334 training samples, `n_val = 0`, `epochs_trained = 20`. |
| `chip_inference/pre_pad32_chip_predictions.json` | Figure 1: predicted `HD44780A00`, 10/10. |
| `chip_inference/svm_hog32_tuned_chip_predictions.json` | Figure 1 for the tuned SVM: predicted `HD4A780A00`, 9/10. |
| `figures/pre_pad32_confusion_matrix.png`, `..._training_curves.png`, `..._test_errors.png` | Report figures for the frozen final MLP. |

`audit_dataset.json` and `audit_task6.json` are measurement records. Do not
regenerate or hand-edit them; they are the evidence that the preprocessing
convention held in the real run.
