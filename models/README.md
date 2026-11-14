# `models/` - trained model artefacts

These are real, trained artefacts, not placeholders. Every file was produced by
running the code in `src/`.

## Which file is which

| file | role |
|---|---|
| **`pre_pad32_final.pt`** | **The frozen final MLP.** This is the model whose official test accuracy (98.99%) and Figure 1 result (10/10) are reported. Retrained from the selected configuration on all 5334 official training samples for exactly E* = 20 epochs, with no validation subset and no early stopping. This is the only MLP checkpoint that may be scored on the official test set. |
| `baseline_gray32.pt`, `pre_res64.pt`, `pre_bin32.pt`, `pre_pad32.pt`, `pre_zm32.pt`, `arch_w512.pt`, `arch_512_256.pt`, `lr_1e-4.pt`, `lr_3e-3.pt` | The nine **selection-stage** checkpoints, one per completed selection experiment. Each holds its best-validation epoch. Their purpose is to document the experiments; they are not final models and `src/evaluate.py` refuses to score them on the test set unless explicitly overridden. |
| `svm_hog32_svm.joblib` | Fitted scikit-learn pipeline for the **fixed** optional SVM baseline (HOG + RBF, C=10, gamma=scale). Official test 99.61%. Figure 1 was not run for this model. |
| `svm_hog32_tuned_svm.joblib` | Fitted pipeline for the **tuned** optional SVM (HOG + RBF, C=100, gamma=0.001 chosen by 3-fold training-side CV). Official test 99.72%, Figure 1 9/10. |

The two SVM bundles were trained with scikit-learn 1.7.2 and re-saved, without retraining, with the pinned
scikit-learn 1.9.1 on 2026-11-14, so that they load without an `InconsistentVersionWarning`. The re-saved
pipelines have identical support vectors, coefficients and intercepts, and give identical predictions and
decision values on all 1778 test images.

Two traps worth knowing when reading the SVM records:

1. `svm_config` in `svm_hog32_tuned.json` still holds the **initial** values
   (`C=10`, `gamma=scale`). The values that actually produced the saved bundle are
   in `tuning.best_params` (`svc__C="100.0"`, `svc__gamma="0.001"`). Report the
   tuned ones; `src/collect_results.py` prints both side by side so they cannot be
   confused.
2. An SVM stores support vectors, not a parameter matrix, so its
   `n_support_vectors` is **not** the same unit as the MLP's `parameter_count`.
   The record's `estimated_stored_floats` is the comparable size figure.

## Loading and reproducing inference

Both formats deliberately carry their preprocessing configuration, so reproducing
inference does not depend on remembering which command was used:

* MLP `.pt` - includes `preprocess_config`, `class_names`, `stage`,
  `checkpoint_role`, `epochs_trained` and the split report.
  `src/evaluate.py` / `src/infer_chip.py` rebuild the pipeline from it.
* SVM `.joblib` - includes `preprocess_config`, `hog_config`, `feature_source`,
  `input_size`, `class_names` and the tuning record.
  `src/infer_chip_svm.py` rebuilds from it.

`src/evaluate.py` and `src/infer_chip.py` both validate the stored class order
against `src/labels.py` and reject a checkpoint whose order differs, rather than
silently relabelling predictions.

Do not load checkpoints produced by other projects: `src/evaluate.py` explains why
it needs `weights_only=False` (the non-tensor metadata above) and only checkpoints
written by `src/train.py` should be opened that way.
