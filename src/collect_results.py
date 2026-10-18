"""Collect experiment records into three deliberately separate groups.

Every record under ``results/experiments/`` is classified as exactly one of:

``selection`` (9 records)
    The MLP selection runs written by ``src/train.py`` with
    ``stage == "selection"``.  Each carries ``val_accuracy`` / ``val_loss`` from a
    validation subset carved out of the official 75% training portion, and
    deliberately carries **no test metrics**.  Configuration selection uses these.

``final-test`` (1 record)
    ``pre_pad32_test.json``, written by ``src/evaluate.py``: the one frozen MLP
    scored on the official 25% test set.  It carries test accuracy, the confusion
    matrix, per-class metrics and test-set inference timing.

``svm`` (2 records)
    The optional HOG-SVM baseline written by ``src/train_svm.py``.  Reported on
    the console only, in its own block, and never written into either CSV:
    ``train_svm.py`` has no two-stage protocol, so its official-test number is a
    supplementary baseline rather than a result produced under the frozen-model
    protocol.

Anything that matches none of the three is reported as ``other`` instead of being
folded into a group, so the counts can never be made to add up by mislabelling.

Classification order (``kind`` wins over the ``stage`` field)::

    kind == "svm"              -> svm
    stage == "final-test"      -> final-test
    stage == "selection"       -> selection
    otherwise                  -> other

Two traps this order exists to avoid:

* An SVM record also has an ``effectiveness`` block, because it is scored on the
  test set.  Inferring the group from "has test metrics" would wrongly pull it
  into the MLP final-test table.
* ``src/train.py`` writes ``stage == "final"`` (not ``"final-test"``) for the
  final-stage **training** record, e.g. ``pre_pad32_final.json``.  That is the
  retrain log, not the test evaluation, so it must not be counted as final-test.

Because of that split, this script produces **two** tables and never ranks
selection-stage configurations by test accuracy - the test set cannot influence
selection, so it must not appear in a selection comparison at all.

Usage (from this project folder):

    # what to compare when choosing a configuration: validation only
    python src/collect_results.py --results-dir results --stage selection

    # the frozen configuration scored on the official test set
    python src/collect_results.py --results-dir results --stage final

    # both tables, written to separate files, plus the SVM block on the console
    python src/collect_results.py --results-dir results
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Columns shared by both tables: identity, configuration, and cost.
CONFIG_COLUMNS = [
    "record_name",
    "exp_name",
    "stage",
    "kind",
    "record_file",
    "representation",
    "resolution",
    "resize",
    "polarity",
    "normalization",
    "hidden_sizes",
    "activation",
    "kernel",
    "svm_C",
    "svm_gamma",
    "svm_C_initial",
    "svm_gamma_initial",
    "dropout",
    "learning_rate",
    "batch_size",
    "epochs_trained",
    "weight_decay",
    "parameters",
    "n_features",
]

# selection-stage only: the numbers that may be used to choose a configuration.
SELECTION_COLUMNS = CONFIG_COLUMNS + [
    "val_accuracy",
    "val_accuracy_best_epoch",
    "val_loss_final_epoch",
    "best_epoch",
    "n_fit",
    "n_val",
    "training_seconds",
    "steady_state_seconds_per_epoch",
    "device",
    "smoke_test",
]

# final-stage only: measured once, on the official test split, for the frozen model.
FINAL_COLUMNS = CONFIG_COLUMNS + [
    "test_accuracy",
    "macro_f1",
    "n_test",
    "training_seconds",
    "test_infer_ms_per_sample",
    "smoke_test",
]


def read_records(results_dir: Path) -> list[dict[str, Any]]:
    """Read every experiment record once and classify it by group.

    History files are skipped: they are per-epoch logs, not experiments.  Every
    other ``*.json`` is read and passed to :func:`build_row`, which assigns exactly
    one group, so the counts can never be made to add up by omitting a record.
    """
    records_dir = results_dir / "experiments"
    if not records_dir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(records_dir.glob("*.json")):
        if path.name.endswith("_history.json"):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"skipping unreadable {path.name}")
            continue
        rows.append(build_row(payload, path))
    return rows


def build_row(payload: dict[str, Any], path: Path) -> dict[str, Any]:
    """Turn one record into a flat row, tagged with its stage."""
    pre = payload.get("preprocess_config", {})
    mlp = payload.get("mlp_config", {})
    training = payload.get("training", {})
    timings = payload.get("timings", {}) or {}
    efficiency = payload.get("efficiency", {})
    batched = efficiency.get("batched", {}) if isinstance(efficiency, dict) else {}
    data = payload.get("data", {}) or {}
    test_set = payload.get("test_set", {}) or {}

    # Stage classification.  Order and field choice are deliberate; every field
    # below exists in the records as actually written (verified in the JSON, not
    # assumed), and nothing here depends on the file name.
    #
    #   1. kind == "svm"
    #      The optional baseline. Checked FIRST because an SVM record also has an
    #      "effectiveness" block (it is scored on the test set), so inferring the
    #      group from "has test metrics" would wrongly make it final-test.
    #      SVM records have no "stage" field at all.
    #
    #   2. A reportable final evaluation, i.e. the frozen MLP scored once on the
    #      official test set by src/evaluate.py. Its real schema is:
    #          kind = "mlp"
    #          checkpoint_stage = "final"
    #          is_reportable_final_result = true
    #          effectiveness = {...}
    #      There is NO top-level "stage" field in this record, which is exactly
    #      why an earlier version that tested stage == "final-test" dropped it.
    #
    #   3. stage == "selection"  -> the 9 MLP selection runs, validation only.
    #   4. stage == "final"      -> the final-stage *training* log written by
    #      src/train.py (e.g. pre_pad32_final.json): an auxiliary record that
    #      belongs to the protocol but holds no test metrics.
    #   5. otherwise             -> "other", reported explicitly rather than
    #      silently folded into a group.
    kind = payload.get("kind", "mlp")
    stage_field = payload.get("stage")
    checkpoint_stage = payload.get("checkpoint_stage")
    is_test_result = (
        kind == "mlp"
        and checkpoint_stage == "final"
        and bool(payload.get("is_reportable_final_result"))
        and "effectiveness" in payload
    )

    if kind == "svm":
        stage = "svm"
    elif is_test_result:
        stage = "final-test"
    elif stage_field == "selection":
        stage = "selection"
    elif stage_field == "final":
        stage = "auxiliary"
    else:
        stage = "other"

    if kind == "svm":
        hidden = None
        activation = None
        svm_config = payload.get("svm_config") or {}
        svm_kernel = svm_config.get("kernel")
        svm_multiclass = svm_config.get("multiclass")
        parameters = (payload.get("complexity") or {}).get("n_support_vectors")
        n_features = (payload.get("feature_config") or {}).get("total_features")
    else:
        hidden = "-".join(str(h) for h in mlp.get("hidden_sizes", [])) or "(none)"
        activation = mlp.get("activation")
        svm_kernel = None
        svm_multiclass = None
        parameters = payload.get("parameter_count")
        n_features = mlp.get("n_features")

    # A swept SVM keeps the values that actually produced the saved model in
    # "tuning.best_params"; "svm_config" still holds the initial/default values it
    # started from.  Reporting the default as if it were the tuned value would be
    # a wrong record, so the tuned values win and both are kept side by side.
    tuning = payload.get("tuning") or {}
    best_params = tuning.get("best_params") or {}
    svm_C = best_params.get("svc__C", svm_config.get("C") if kind == "svm" else None)
    svm_gamma = best_params.get(
        "svc__gamma", svm_config.get("gamma") if kind == "svm" else None
    )
    svm_cv_accuracy = tuning.get("best_cv_accuracy")
    # Only meaningful when the initial values differ from the effective ones.
    svm_C_initial = (
        svm_config.get("C")
        if kind == "svm" and best_params.get("svc__C") is not None else None
    )
    svm_gamma_initial = (
        svm_config.get("gamma")
        if kind == "svm" and best_params.get("svc__gamma") is not None else None
    )

    # Training wall-clock, read from whichever block the record actually has:
    #   * MLP selection records  -> "timings.training_total_seconds"
    #   * MLP final evaluatation -> "training.timings.training_total_seconds"
    #   * SVM records            -> "efficiency.training_seconds_total"
    # Written as plain statements rather than one conditional expression so the
    # fallback order cannot be changed by operator precedence.
    training_seconds = timings.get("training_total_seconds")
    if training_seconds is None and isinstance(training, dict):
        training_seconds = (training.get("timings") or {}).get(
            "training_total_seconds"
        )
    if training_seconds is None and isinstance(efficiency, dict):
        training_seconds = efficiency.get("training_seconds_total")

    row: dict[str, Any] = {
        "record_name": payload.get("record_name") or payload.get("exp_name"),
        "exp_name": payload.get("exp_name"),
        "stage": stage,
        "kind": kind,
        "record_file": path.name,
        "representation": pre.get("representation"),
        "resolution": pre.get("input_size"),
        "resize": pre.get("resize"),
        "polarity": pre.get("polarity"),
        "normalization": pre.get("normalization"),
        "hidden_sizes": hidden,
        "activation": activation,
        "kernel": svm_kernel,
        "svm_C": svm_C,
        "svm_gamma": svm_gamma,
        "svm_C_initial": svm_C_initial,
        "svm_gamma_initial": svm_gamma_initial,
        "svm_cv_accuracy": svm_cv_accuracy,
        "svm_multiclass": svm_multiclass,
        "dropout": mlp.get("dropout"),
        "learning_rate": training.get("learning_rate"),
        "batch_size": training.get("batch_size"),
        "epochs_trained": payload.get("epochs_trained") or training.get("epochs"),
        "weight_decay": training.get("weight_decay"),
        "parameters": parameters,
        "n_features": n_features,
        "device": (payload.get("environment") or {}).get("device"),
        "training_seconds": training_seconds,
        "smoke_test": test_set.get("limited_smoke_test"),
    }

    # Test-set metrics. This block must run for the frozen MLP final evaluation AND
    # for the optional SVM baseline: both are scored on the official test split and
    # both keep their numbers at the TOP level of the record
    # ("effectiveness.accuracy", "effectiveness.macro_f1",
    #  "efficiency.batched.ms_per_sample"). Running it only for the MLP is what
    # made the SVM row print "-" for test_acc / macro_f1 / test_ms.
    if is_test_result or stage == "svm":
        eff = payload.get("effectiveness", {}) or {}
        row.update({
            "test_accuracy": eff.get("accuracy"),
            "macro_f1": eff.get("macro_f1"),
            "n_test": test_set.get("n_samples"),
            "test_infer_ms_per_sample": batched.get("ms_per_sample"),
        })
    if stage in ("selection", "auxiliary"):
        row.update({
            "val_accuracy": payload.get("max_val_accuracy"),
            "val_accuracy_best_epoch": payload.get("best_selection_metric"),
            "val_loss_final_epoch": payload.get("final_epoch_val_loss"),
            "best_epoch": payload.get("best_epoch"),
            "n_fit": data.get("n_train"),
            "n_val": data.get("n_val"),
            "steady_state_seconds_per_epoch": timings.get(
                "steady_state_seconds_per_epoch"
            ),
        })
    return row


def write_csv(rows: list[dict[str, Any]], columns: list[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c) for c in columns})


def plot_selection(rows: list[dict[str, Any]], out_path: Path) -> None:
    """Validation accuracy per configuration - the legitimate selection view."""
    scored = [r for r in rows if r.get("val_accuracy") is not None]
    if not scored:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scored.sort(key=lambda r: (r.get("exp_name") or ""))
    counts = [r.get("parameters") or 0 for r in scored]
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(max(9, 0.6 * len(scored) + 5), 4.6)
    )

    bars = ax.bar(
        range(len(scored)), [float(r["val_accuracy"]) for r in scored],
        color="tab:green",
    )
    for bar, is_smoke in zip(bars, [bool(r.get("smoke_test")) for r in scored]):
        if is_smoke:
            bar.set_hatch("///")
            bar.set_edgecolor("black")
    ax.set_xticks(range(len(scored)), [r["exp_name"] for r in scored],
                  rotation=70, ha="right", fontsize=8)
    ax.set_ylabel("validation accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_title("selection stage: validation accuracy\n"
                 "(official test set NOT involved)")
    ax.grid(axis="y", alpha=0.3)

    # The accuracy/efficiency trade-off the selection discussion needs.
    ax2.scatter(counts, [float(r["val_accuracy"]) for r in scored], color="tab:blue")
    for x, r in zip(counts, scored):
        ax2.annotate(r["exp_name"], (x, float(r["val_accuracy"])), fontsize=7,
                     xytext=(3, 3), textcoords="offset points")
    ax2.set_xlabel("parameter count")
    ax2.set_ylabel("validation accuracy")
    ax2.set_title("accuracy vs model size")
    ax2.grid(alpha=0.3)
    if any(counts):
        ax2.set_xscale("log")

    fig.suptitle("Task 7-2 selection summary (validation only)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_final(rows: list[dict[str, Any]], out_path: Path) -> None:
    scored = [r for r in rows if r.get("test_accuracy") is not None]
    if not scored:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scored.sort(key=lambda r: (r.get("exp_name") or ""))
    fig, ax = plt.subplots(figsize=(max(6, 0.8 * len(scored)), 4.4))
    bars = ax.bar(range(len(scored)), [float(r["test_accuracy"]) for r in scored],
                  color="tab:blue")
    for bar, is_smoke in zip(bars, [bool(r.get("smoke_test")) for r in scored]):
        if is_smoke:
            bar.set_hatch("///")
            bar.set_edgecolor("black")
    ax.set_xticks(range(len(scored)), [r["record_name"] for r in scored],
                  rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("official test accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_title("final stage: official test accuracy\n"
                 "(only frozen configurations should appear here)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _fmt(value: Any, spec: str) -> str:
    if value is None:
        return "-"
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return str(value)


def print_selection_table(rows: list[dict[str, Any]]) -> None:
    print("=" * 100)
    print("SELECTION STAGE - compare configurations by validation metrics only")
    print("=" * 100)
    if not rows:
        print("no selection-stage records")
        return
    print(f"{'experiment':<22} {'res':>4} {'repr':<7} {'hidden':<10} "
          f"{'val_acc':>8} {'E*':>4} {'val_loss':>9} {'params':>9} {'train_s':>8}")
    for row in sorted(rows, key=lambda r: -(float(r.get("val_accuracy") or 0))):
        print(
            f"{str(row['exp_name']):<22} "
            f"{str(row.get('resolution')):>4} "
            f"{str(row.get('representation')):<7} "
            f"{str(row.get('hidden_sizes')):<10} "
            f"{_fmt(row.get('val_accuracy'), '.4f'):>8} "
            f"{str(row.get('best_epoch')):>4} "
            f"{_fmt(row.get('val_loss_final_epoch'), '.4f'):>9} "
            f"{_fmt(row.get('parameters'), '.0f'):>9} "
            f"{_fmt(row.get('training_seconds'), '.1f'):>8}"
        )
    print("\nA test-set number is deliberately absent from this table: choosing a "
          "configuration\nby test accuracy would destroy the independence of the "
          "final evaluation.")


def print_svm_table(rows: list[dict[str, Any]]) -> None:
    """The optional SVM baseline, reported separately from the MLP tables.

    It is shown apart on purpose: `train_svm.py` has no two-stage protocol, so its
    official-test number is a supplementary baseline rather than a result produced
    under the frozen-model protocol.  C and gamma are read from `tuning.best_params`
    when the run was swept, so the tuned values cannot be mistaken for the
    initial defaults.
    """
    if not rows:
        return
    print()
    print("=" * 100)
    print("OPTIONAL SVM BASELINE (supplementary; not part of the MLP two-stage protocol)")
    print("=" * 100)
    print(f"{'experiment':<22} {'kernel':<7} {'C':>7} {'gamma':>8} "
          f"{'C_init':>7} {'g_init':>7} {'CV_acc':>8} {'features':>8} {'SV':>5} "
          f"{'test_acc':>9} {'macro_f1':>9} {'test_ms':>8}")
    for row in sorted(rows, key=lambda r: (r.get("exp_name") or "")):
        print(
            f"{str(row.get('exp_name')):<22} "
            f"{str(row.get('kernel')):<7} "
            f"{str(row.get('svm_C')):>7} "
            f"{str(row.get('svm_gamma')):>8} "
            f"{str(row.get('svm_C_initial') or '-'):>7} "
            f"{str(row.get('svm_gamma_initial') or '-'):>7} "
            f"{_fmt(row.get('svm_cv_accuracy'), '.6f'):>8} "
            f"{str(row.get('n_features')):>8} "
            f"{str(row.get('parameters')):>5} "
            f"{_fmt(row.get('test_accuracy'), '.4f'):>9} "
            f"{_fmt(row.get('macro_f1'), '.4f'):>9} "
            f"{_fmt(row.get('test_infer_ms_per_sample'), '.4f'):>8}"
        )
    print("\n'C'/'gamma' are the values that produced the saved model. For a swept "
          "run they come\nfrom tuning.best_params; 'C_init'/'g_init' are the initial "
          "defaults the sweep started\nfrom and are shown only so the two cannot be "
          "confused. 'CV_acc' is the training-side\ncross-validation accuracy that "
          "selected the swept values ('-' when no sweep was run).")


def print_final_table(rows: list[dict[str, Any]]) -> None:
    print()
    print("=" * 100)
    print("FINAL STAGE - official test results (only frozen configurations)")
    print("=" * 100)
    if not rows:
        print("no final-test records yet; run src/evaluate.py on the frozen model")
        return
    print(f"{'record':<24} {'kind':<5} {'test_acc':>9} {'macro_f1':>9} "
          f"{'n_test':>7} {'params':>9} {'test_ms':>9}")
    for row in rows:
        print(
            f"{str(row.get('record_name')):<24} "
            f"{str(row.get('kind')):<5} "
            f"{_fmt(row.get('test_accuracy'), '.4f'):>9} "
            f"{_fmt(row.get('macro_f1'), '.4f'):>9} "
            f"{str(row.get('n_test')):>7} "
            f"{_fmt(row.get('parameters'), '.0f'):>9} "
            f"{_fmt(row.get('test_infer_ms_per_sample'), '.4f'):>9}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--stage", choices=["selection", "final", "both"],
                        default="both",
                        help="which table to build and print")
    parser.add_argument("--out-csv", default=None,
                        help="default: <results-dir>/selection_summary.csv or "
                             "final_summary.csv")
    parser.add_argument("--out-figure", default=None,
                        help="default: <results-dir>/figures/selection_summary.png "
                             "or final_summary.png")
    args = parser.parse_args(argv)

    results_dir = Path(args.results_dir)
    all_rows = read_records(results_dir)
    if not all_rows:
        print(f"no experiment records found under {results_dir / 'experiments'}")
        print("run src/train.py (and then src/evaluate.py on the frozen model) first")
        return 0

    selection_rows = [r for r in all_rows if r["stage"] == "selection"]
    final_rows = [r for r in all_rows if r["stage"] == "final-test"]
    svm_rows = [r for r in all_rows if r["stage"] == "svm"]
    auxiliary_rows = [r for r in all_rows if r["stage"] == "auxiliary"]
    other_rows = [r for r in all_rows if r["stage"] == "other"]

    if other_rows:
        # A recognised-but-unclassified record is reported, never folded into one
        # of the known groups. Silently counting it would make the tallies add up
        # while misrepresenting the protocol.
        print("=" * 100)
        print(f"UNCLASSIFIED RECORDS ({len(other_rows)}) - matched no known group")
        print("=" * 100)
        for row in other_rows:
            print(f"  {row.get('record_file')}: kind={row.get('kind')!r} "
                  f"stage={row.get('stage')!r}")
        print()

    if auxiliary_rows:
        # The final-stage training logs. They belong to the protocol but are not
        # one of the three result groups, because they hold no test metrics.
        print(f"auxiliary        : {len(auxiliary_rows)} final-stage training log(s), "
              "not a result group: "
              + ", ".join(str(r.get("record_file")) for r in auxiliary_rows))

    if args.stage in ("selection", "both"):
        csv_path = (Path(args.out_csv) if args.out_csv
                    else results_dir / "selection_summary.csv")
        figure_path = (Path(args.out_figure) if args.out_figure
                       else results_dir / "figures" / "selection_summary.png")
        write_csv(selection_rows, SELECTION_COLUMNS, csv_path)
        plot_selection(selection_rows, figure_path)
        print_selection_table(selection_rows)
        print(f"\nselection csv    : {csv_path.resolve()}")
        print(f"selection figure : {figure_path.resolve()}")

    if args.stage in ("final", "both"):
        csv_path = (Path(args.out_csv) if args.out_csv
                    else results_dir / "final_summary.csv")
        figure_path = (Path(args.out_figure) if args.out_figure
                       else results_dir / "figures" / "final_summary.png")
        write_csv(final_rows, FINAL_COLUMNS, csv_path)
        plot_final(final_rows, figure_path)
        print_final_table(final_rows)
        print(f"\nfinal csv        : {csv_path.resolve()}")
        print(f"final figure     : {figure_path.resolve()}")
        # Reported on screen only. The optional SVM keeps its own record file and
        # is deliberately NOT written into final_summary.csv, whose meaning stays
        # "the frozen MLP evaluated on the official test set".
        print_svm_table(svm_rows)

    print(f"\nrecords          : {len(all_rows)} total "
          f"({len(selection_rows)} selection, {len(final_rows)} final-test, "
          f"{len(svm_rows)} optional SVM"
          + (f", {len(auxiliary_rows)} auxiliary" if auxiliary_rows else "")
          + (f", {len(other_rows)} unclassified" if other_rows else "") + ")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
