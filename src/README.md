# `src/` module map

Read `../README.md` for the environment and the run order, and `../RUN_GUIDE.md`
(the single run guide) for the exact commands. This file explains which module is responsible for what,
so nothing has to be inferred from filenames.

| module | responsibility | imported by |
|---|---|---|
| `labels.py` | the seven class names and the single class<->index mapping | everything |
| `dataset.py` | dataset/split resolution and verification, `PreprocessConfig`, `Preprocessor`, the torch `CharacterDataset`, the data audit | train, evaluate, both SVM scripts |
| `model.py` | the fully connected MLP, its config, the non-CNN guard rail | train, evaluate |
| `metrics.py` | confusion matrix, per-class metrics, timing procedures, shared figures | evaluate, train_svm |
| `features.py` | own-implementation HOG descriptor | train_svm, infer_chip_svm |
| `task6.py` | reading the Task 6 crops (order, paths, reference comparison, prediction figure) | both inference scripts |
| `train.py` | training CLI; also the shared seed/device/JSON/environment helpers | evaluate, both inference scripts |
| `evaluate.py` | official test evaluation CLI for the MLP; also checkpoint loading and rebuilding | infer_chip |
| `infer_chip.py` | Figure 1 inference with the MLP | - |
| `train_svm.py` | optional SVM baseline training CLI | - |
| `infer_chip_svm.py` | optional Figure 1 inference with the SVM | - |
| `collect_results.py` | gathers every experiment record into one table and figure | - |
| `check_env.py` | environment verification | - |
| `dirs.py` | creates the output folders on demand | train, evaluate, inference scripts, train_svm |

Design rules this layout follows:

* **No circular dependencies at import time.** `train.py` and `evaluate.py` carry
  the shared helpers; scripts that need them import them *inside* `main()` where
  a cycle would otherwise form.
* **The SVM path never imports the MLP model.** `train_svm.py` and
  `infer_chip_svm.py` import `dataset`, `metrics`, `features`, `labels`, `dirs`
  and `task6` only. Removing the SVM files, or failing to install scikit-learn,
  cannot affect the mandatory MLP pipeline.
* **One class order, one preprocessing definition, one metric definition.**
  `labels.py`, `dataset.PreprocessConfig` and `metrics.py` are each the single
  source of truth, which is what makes the MLP-vs-SVM and MLP-vs-CNN comparisons
  meaningful.
* **Label order is validated, not assumed.** Every consumer of a checkpoint or
  bundle compares the stored class order against `labels.py` and refuses to
  continue on a mismatch, rather than silently relabelling predictions.
