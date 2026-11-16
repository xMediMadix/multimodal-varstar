#!/usr/bin/env python3
"""
Embed new light curves with a trained model, and optionally classify them.

    python scripts/infer.py --run output/demo/001_... --dataset data/processed/demo_inference
    python scripts/infer.py --run output/demo/001_... --dataset data/processed/demo_inference \\
        --classify class

--run is a training run directory. Everything needed comes from it: the model,
the config it was trained with, the normalisation, how its training data was
prepared, and, for --classify, the labelled embeddings to learn from.

--dataset is a directory written by prepare_data.py. Its light curves must
have been prepared the same way as the training data, which is checked, and
a mismatch is reported. It needs no split column.

--classify fits a linear classifier on the run's own latent space, on the
spot, and applies it to the new embeddings. Nothing is stored between runs:
fitting takes seconds, and it avoids pickled models that break when library
versions change. If the new data also carries that column, the predictions
are scored against it; otherwise they are simply added.

Every prediction comes with a margin, the gap between the two most probable
classes. When labels are available, accuracy is also reported per margin
band, which shows how far a given margin can be trusted. That is what makes
the margin useful on unlabelled data: predictions with a high margin can be
taken as they are, and those with a low one are the ones worth checking.

Output goes to output/inference/<experiment>__<dataset>/<NNN_date>/:
    latent_space.csv   embeddings, UMAP coordinates, metadata and, with
                       --classify, <column>_pred, <column>_prob and
                       <column>_margin
    plots/             UMAP colourings, including the predicted classes
    inference.json     what was run, and the classification scores
    infer.log          everything printed to the console

Author: Mate Madarasz
"""

import argparse
import sys
import traceback
import warnings
from copy import deepcopy
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import compare_preprocessing, dataset_paths, load_config
from src.utils.run_manager import TeeLog, new_run_dir, save_json

OUTPUT_ROOT = PROJECT_ROOT / "output" / "inference"

# Margin bands for the reliability table, from torn between two classes to sure.
MARGIN_BANDS = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))


def shown(path):
    """A path as short as possible for printing, so commands can be pasted."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


# =============================================================================
#  CHECKS
# =============================================================================

def check_inputs(run_dir, dataset_dir, classify):
    """Everything that can be verified before loading anything heavy."""
    import pandas as pd

    errors = []
    if not (run_dir / "model_best.pt").exists():
        errors.append(f"{shown(run_dir)} has no model_best.pt. --run should be "
                      f"a training run directory.")

    for name in ("metadata.csv", "data"):
        if not (dataset_dir / name).exists():
            errors.append(f"{shown(dataset_dir)} has no {name}. --dataset should "
                          f"be the output_dir of a preprocessing run.")

    if classify:
        latent = run_dir / "latent_space.csv"
        if not latent.exists():
            errors.append(f"--classify needs {shown(latent)}, the run's labelled "
                          f"embeddings, but it does not exist.")
        else:
            header = pd.read_csv(latent, nrows=0).columns
            if classify not in header:
                errors.append(f"--classify {classify}: no such column in the "
                              f"run's latent_space.csv.")
    return errors


def check_preprocessing(run_dir, dataset_dir, cfg):
    """Warn when the new data was prepared differently from the training data.

    The training config is looked for in the run directory first, where
    train.py copies it, and then in the training data directory.
    """
    candidates = [run_dir / "preprocessing.yaml",
                  dataset_paths(cfg)[1].parent / "preprocessing.yaml"]
    training = next((p for p in candidates if p.exists()), None)
    new = dataset_dir / "preprocessing.yaml"

    if training is None or not new.exists():
        missing = "the training data" if training is None else "this dataset"
        print(f"  Preprocessing: cannot be checked, no preprocessing.yaml for "
              f"{missing}. Make sure both were prepared the same way.")
        return

    differences = compare_preprocessing(load_config(training), load_config(new))
    if not differences:
        print("  Preprocessing: matches the training data")
        return

    print("  WARNING: this dataset was prepared differently from the training "
          "data. The model will see inputs unlike those it learned from, and "
          "the embeddings may not be comparable:")
    for line in differences:
        print(f"    {line}")


# =============================================================================
#  CLASSIFICATION
# =============================================================================

def margin_table(margins, correct=None):
    """Sources per margin band, with the accuracy in each when it is known.

    Returns the rows, for inference.json.
    """
    import numpy as np

    heading = "Accuracy by margin" if correct is not None else "Margins"
    print(f"\n  {heading} (top probability minus the runner-up):")
    print(f"    {'margin':>11s} {'sources':>8s} {'share':>7s}"
          + (f" {'accuracy':>9s}" if correct is not None else ""))

    rows = []
    for low, high in MARGIN_BANDS:
        # The last band includes a margin of exactly 1.
        inside = (margins >= low) & ((margins < high) if high < 1 else (margins <= high))
        n = int(inside.sum())
        line = f"    {low:.2f} - {high:.2f} {n:8,d} {n / max(len(margins), 1):7.1%}"
        row = {"low": low, "high": high, "n": n}
        if correct is not None:
            accuracy = float(correct[inside].mean()) if n else float("nan")
            line += f" {accuracy:9.1%}" if n else f" {'--':>9s}"
            row["accuracy"] = accuracy if n else None
        print(line)
        rows.append(row)

    if correct is None:
        print("  Sort by the margin column to find the least certain predictions.")
    return rows


def classify(run_dir, out_dir, column, fit_on):
    """Fit on the run's latent space, predict for the new one, and score.

    Returns the summary written to inference.json.
    """
    import numpy as np
    import pandas as pd
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
    from sklearn.preprocessing import StandardScaler

    from src.evaluation.metrics import _make_classifier, print_confusion_matrix
    from src.evaluation.plots import save_coloring

    reference = pd.read_csv(run_dir / "latent_space.csv")
    new = pd.read_csv(out_dir / "latent_space.csv")
    emb_cols = sorted((c for c in new.columns if c.startswith("emb_")),
                      key=lambda c: int(c.split("_")[1]))

    reference = reference[reference[column].notna()]
    if fit_on == "train":
        if "split" not in reference.columns:
            raise ValueError("--fit-on train needs a split column in the run's "
                             "latent_space.csv.")
        reference = reference[reference["split"] == "train"]

    labels = reference[column].astype(str)
    if labels.nunique() < 2:
        raise ValueError(f"'{column}' has fewer than two classes among the "
                         f"reference sources, so there is nothing to learn.")

    print(f"\n  Classifier: logistic regression on '{column}', fitted on "
          f"{len(reference):,d} {'training' if fit_on == 'train' else 'labelled'} "
          f"sources of the run, {labels.nunique()} classes")

    scaler = StandardScaler().fit(reference[emb_cols].values)
    clf = _make_classifier().fit(scaler.transform(reference[emb_cols].values),
                                 labels.values)

    proba = clf.predict_proba(scaler.transform(new[emb_cols].values))
    order = np.argsort(proba, axis=1)
    rows = np.arange(len(new))
    best = proba[rows, order[:, -1]]
    second = proba[rows, order[:, -2]] if proba.shape[1] > 1 else 0.0

    new[f"{column}_pred"] = clf.classes_[order[:, -1]]
    new[f"{column}_prob"] = np.round(best, 4)
    # How far ahead the chosen class is of the runner-up. Low values mark the
    # sources the classifier was least sure about, worth inspecting first.
    new[f"{column}_margin"] = np.round(best - second, 4)
    new.to_csv(out_dir / "latent_space.csv", index=False)

    counts = new[f"{column}_pred"].value_counts()
    print(f"\n  Predicted '{column}' for {len(new):,d} sources:")
    for cls, n in counts.items():
        print(f"    {cls:>12s}: {n:6,d}")

    has_truth = column in new.columns and new[column].notna().sum() > 0

    # Colour the projection by the predictions as well.
    if {"umap_1", "umap_2"}.issubset(new.columns):
        xy = new[["umap_1", "umap_2"]].values
        plots = out_dir / "plots"
        save_coloring(xy, new, f"{column}_pred", True, "inference",
                      plots / f"{column}_pred" / "final.png")
        save_coloring(xy, new, f"{column}_prob", False, "inference",
                      plots / f"{column}_prob" / "final_lin.png")

    summary = {"column": column, "fit_on": fit_on,
               "n_reference": int(len(reference)),
               "classes": [str(c) for c in clf.classes_]}

    # --- Score against the truth, when the new data carries it ---
    if not has_truth:
        print(f"\n  The new data has no '{column}' values, so the predictions "
              f"are not scored.")
        summary["margins"] = margin_table(new[f"{column}_margin"].values)
        return summary

    known = new[column].notna()
    y_true = new.loc[known, column].astype(str).values
    y_pred = new.loc[known, f"{column}_pred"].values

    present = sorted(set(y_true))
    unseen = sorted(set(y_true) - set(clf.classes_))
    if unseen:
        print(f"\n  Note: classes absent from the reference, which can never be "
              f"predicted: {', '.join(unseen)}")
    extra = sorted(set(clf.classes_) - set(y_true))
    if extra:
        print(f"\n  The reference knows {len(clf.classes_)} classes and this "
              f"data holds {len(present)}. Sources predicted into the other "
              f"{len(extra)} count as errors, and those classes are scored on "
              f"nothing, so they are left out of the averages: "
              f"{', '.join(extra)}")

    # Averaged over the classes the data actually holds. Including classes
    # with no sources would score each of them zero and drag the average down
    # for no reason.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bacc = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, labels=present, average="macro",
                  zero_division=0)
    print(f"\n  Against the true '{column}' of {int(known.sum()):,d} sources:")
    print(f"    balanced accuracy {bacc:.1%}   macro F1 {f1:.1%}")

    columns = sorted(set(y_true) | set(clf.classes_))
    matrix = confusion_matrix(y_true, y_pred, labels=columns)
    rows = [columns.index(c) for c in present]
    print_confusion_matrix(matrix[rows], present, matrix[rows].sum(axis=1),
                           "rows are true classes, columns predicted",
                           columns=columns)

    summary.update(n_scored=int(known.sum()), balanced_accuracy=float(bacc),
                   f1_macro=float(f1), unseen_classes=unseen)
    summary["accuracy_by_margin"] = margin_table(
        new.loc[known, f"{column}_margin"].values, correct=(y_true == y_pred))
    return summary


# =============================================================================
#  MAIN
# =============================================================================

def run(run_dir, dataset_dir, out_dir, column, fit_on, batch_size):
    """Load the model, embed the new data, and classify it if asked."""
    import torch

    from src.evaluation.latent import run_final_eval
    from src.utils.builders import (
        build_dataset, build_model, seed_everything, select_device,
    )

    device = select_device()
    checkpoint = torch.load(run_dir / "model_best.pt", map_location=device,
                            weights_only=False)
    cfg = checkpoint["config"]
    normalization = checkpoint["normalization"]
    seed_everything(cfg["experiment"]["seed"])

    print("=" * 70)
    print("  Inference")
    print("=" * 70)
    print(f"  Model:   {shown(run_dir)}  (experiment '{cfg['experiment']['name']}', "
          f"epoch {checkpoint['epoch']})")
    print(f"  Data:    {shown(dataset_dir)}")
    print(f"  Output:  {shown(out_dir)}")
    print(f"  Device:  {device}")
    check_preprocessing(run_dir, dataset_dir, cfg)
    print("=" * 70)

    # The model's own config, pointed at the new data.
    inference_cfg = deepcopy(cfg)
    inference_cfg["data"]["dataset_dir"] = str(dataset_dir)
    dataset = build_dataset(inference_cfg, None, normalization["global_scale"])

    if cfg["data"]["include_errors_in_input"] and not dataset.include_errors:
        raise ValueError(
            "The model was trained with uncertainties as an input channel, but "
            "this dataset has none. Prepare it with an error column."
        )

    model = build_model(cfg).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    print(f"\n  {len(dataset):,d} sources")
    run_final_eval(
        model=model, full_dataset=dataset, device=device, out_dir=out_dir,
        meta=dataset.meta, umap_cfg=cfg["monitoring"]["umap"],
        batch_size=batch_size or cfg["monitoring"]["eval_batch_size"],
    )

    summary = {"run": str(run_dir), "dataset": str(dataset_dir),
               "n_sources": len(dataset)}
    if column:
        summary["classification"] = classify(run_dir, out_dir, column, fit_on)
    save_json(out_dir / "inference.json", summary)

    print(f"\n{'=' * 70}")
    print(f"  Everything is in {shown(out_dir)}")
    print(f"\n  Explore the new latent space:")
    print(f"    python scripts/explore.py {shown(out_dir)}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Embed new light curves with a trained model.",
    )
    parser.add_argument("--run", required=True,
                        help="Training run directory holding model_best.pt.")
    parser.add_argument("--dataset", required=True,
                        help="Directory written by prepare_data.py.")
    parser.add_argument("--classify", metavar="COLUMN", default=None,
                        help="Predict this column with a classifier fitted on "
                             "the run's latent space.")
    parser.add_argument("--fit-on", choices=("all", "train"), default="all",
                        help="Fit the classifier on every labelled source of "
                             "the run (default), or only its training split.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Embedding batch size. Defaults to the run's "
                             "monitoring.eval_batch_size.")
    args = parser.parse_args()

    run_dir = Path(args.run).resolve()
    dataset_dir = Path(args.dataset).resolve()

    errors = check_inputs(run_dir, dataset_dir, args.classify)
    if errors:
        for message in errors:
            print(f"ERROR: {message}")
        sys.exit(1)

    import torch
    name = torch.load(run_dir / "model_best.pt", map_location="cpu",
                      weights_only=False)["config"]["experiment"]["name"]
    out_dir = new_run_dir(OUTPUT_ROOT, f"{name}__{dataset_dir.name}")

    with TeeLog(out_dir / "infer.log"):
        try:
            run(run_dir, dataset_dir, out_dir, args.classify, args.fit_on,
                args.batch_size)
        except Exception:
            traceback.print_exc()
            sys.exit(1)


if __name__ == "__main__":
    main()
