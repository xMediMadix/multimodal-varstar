"""
Evaluating a finished run.

Reads a run's latent_space.csv, evaluates it with the functions in metrics.py,
and writes the results beside it, one file per protocol: evaluation_cv.json
and evaluation_test.json. Separate files mean that evaluating on the test set
at the end never overwrites the cross-validation results written during
training. Used at the end of train.py and by evaluate.py on runs that already
exist, so both produce the same report.

Author: Mate Madarasz
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import run_evaluation
from src.utils.columns import classify_columns, describe_roles


def load_latent_space(run_dir):
    """The latent space table and its embedding columns, in numerical order."""
    path = Path(run_dir) / "latent_space.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. The run may not have finished its final "
            f"evaluation."
        )
    df = pd.read_csv(path)
    emb_cols = sorted((c for c in df.columns if c.startswith("emb_")),
                      key=lambda c: int(c.split("_")[1]))
    if not emb_cols:
        raise ValueError(f"{path} has no embedding columns (emb_*).")
    return df, emb_cols


def evaluate_run(run_dir, protocol="cv", overrides=None):
    """Evaluate one run directory and write one results file per protocol.

    Parameters
    ----------
    run_dir : str or Path
    protocol : str
        "cv", "test" or "both". See metrics.classify.
    overrides : dict or None
        Column role corrections from evaluation.columns in the config.

    Returns
    -------
    dict
        The full results, with classification keyed by protocol.
    """
    run_dir = Path(run_dir)
    df, emb_cols = load_latent_space(run_dir)

    roles = classify_columns(df, overrides)
    print(f"  {len(df):,d} sources, {len(emb_cols)} embedding dimensions")
    print(describe_roles(roles))

    results = run_evaluation(df, emb_cols, roles, protocol=protocol)

    # The correlations and probes do not depend on the protocol, so they are
    # written into each file, which keeps every file complete on its own.
    modes = ("cv", "test") if protocol == "both" else (protocol,)
    written = []
    for mode in modes:
        part = {
            "protocol": mode,
            "classification": {
                column: {mode: outcome[mode]}
                for column, outcome in results["classification"].items()
                if mode in outcome
            },
            "features": results["features"],
            "controls": results["controls"],
        }
        name = f"evaluation_{mode}.json"
        with open(run_dir / name, "w") as f:
            json.dump(_to_plain(part), f, indent=2)
        written.append(name)

    print(f"\n  Results written to {', '.join(written)}")
    return results


def headline(results):
    """The few numbers worth comparing across runs, flattened.

    Balanced accuracy for every categorical column, and the probe R2 for
    every numerical one. Used for the comparison table at the end of a batch.
    """
    summary = {}
    for column, outcome in results.get("classification", {}).items():
        for mode, entry in outcome.items():
            summary[f"{column} BAcc ({mode})"] = entry["balanced_accuracy"]
    for column, entry in results.get("features", {}).items():
        summary[f"{column} R2"] = entry["r2"]
    return summary


def _to_plain(obj):
    """Convert NumPy values to types the json module can write."""
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj
