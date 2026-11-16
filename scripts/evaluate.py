#!/usr/bin/env python3
"""
Evaluate runs that have already been trained.

    python scripts/evaluate.py output/demo/001_2026-09-22_13-42
    python scripts/evaluate.py output/demo/001_... output/demo/002_...
    python scripts/evaluate.py output/modality_comparison/001_2026-09-22_15-00
    python scripts/evaluate.py output/demo/001_... --protocol test

Each argument is a run directory, or a batch directory whose subdirectories
are runs, in which case every run inside it is evaluated. With more than one
run, a table comparing them is printed at the end.

The protocol and any column-role corrections are read from each run's own
config.json, so re-evaluating a run reproduces what training did. --protocol
overrides the protocol. The intended use is cross-validation throughout
development, and --protocol test once, at the very end, on the configuration
you have settled on.

Results go into each run directory as evaluation_<protocol>.json, with the
console output appended to evaluate.log.

Author: Mate Madarasz
"""

import argparse
import json
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.run_manager import TeeLog

PROTOCOLS = ("cv", "test", "both")


def shown(path):
    """A path as short as possible for printing, so commands can be pasted."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def collect_runs(paths):
    """Expand the arguments into run directories.

    A run directory holds latent_space.csv. Anything else is searched one
    level down, which is how a batch directory is handled.
    """
    runs, problems = [], []
    for path in map(Path, paths):
        if not path.is_dir():
            problems.append(f"{path} is not a directory")
        elif (path / "latent_space.csv").exists():
            runs.append(path)
        else:
            inside = sorted(p for p in path.iterdir()
                            if p.is_dir() and (p / "latent_space.csv").exists())
            if inside:
                runs.extend(inside)
            else:
                problems.append(
                    f"{path} holds no latent_space.csv, and neither do its subdirectories"
                )
    return runs, problems


def run_settings(run_dir, protocol_override):
    """Protocol and column overrides for one run, from its config.json."""
    config_path = run_dir / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            evaluation = json.load(f).get("evaluation", {})
        protocol = protocol_override or evaluation.get("protocol", "cv")
        overrides = evaluation.get("columns")
    else:
        print(f"  Note: no config.json in {shown(run_dir)}, using defaults.")
        protocol, overrides = protocol_override or "cv", None
    return protocol, overrides


def has_test_split(run_dir):
    """Whether the run's latent space holds any test sources."""
    import pandas as pd

    split = pd.read_csv(run_dir / "latent_space.csv", usecols=lambda c: c == "split")
    return "split" in split.columns and (split["split"] == "test").any()


def evaluate_one(run_dir, protocol_override):
    """Evaluate one run. Returns its headline numbers, or None on failure."""
    from src.evaluation.report import evaluate_run, headline

    protocol, overrides = run_settings(run_dir, protocol_override)

    print("=" * 70)
    print(f"  Run:      {shown(run_dir)}")
    print(f"  Protocol: {protocol}")
    print("=" * 70)

    if protocol in ("test", "both") and not has_test_split(run_dir):
        print(f"\n  ERROR: protocol '{protocol}' needs test sources, but this run's dataset has none. Use --protocol cv.")
        return None

    results = evaluate_run(run_dir, protocol=protocol, overrides=overrides)
    return headline(results)


def print_comparison(rows):
    """One table across every run evaluated."""
    import pandas as pd

    table = pd.DataFrame(rows)
    print(f"\n{'=' * 70}\n  Comparison\n{'=' * 70}")
    with pd.option_context("display.width", 200, "display.max_columns", 50,
                           "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained runs from their latent_space.csv.",
    )
    parser.add_argument("runs", nargs="+",
                        help="Run directories, or batch directories holding runs.")
    parser.add_argument("--protocol", choices=PROTOCOLS, default=None,
                        help="Override the protocol in each run's config: 'cv' "
                             "cross-validates on train and validation, 'test' "
                             "reports on the held-out test split, 'both' does each.")
    args = parser.parse_args()

    runs, problems = collect_runs(args.runs)
    for problem in problems:
        print(f"ERROR: {problem}")
    if not runs:
        sys.exit(1)

    rows, failed = [], []
    for run_dir in runs:
        with TeeLog(run_dir / "evaluate.log"):
            try:
                summary = evaluate_one(run_dir, args.protocol)
            except Exception:
                traceback.print_exc()
                summary = None
        if summary is None:
            failed.append(run_dir)
        else:
            rows.append({"run": shown(run_dir), **summary})
        print()

    if len(rows) > 1:
        print_comparison(rows)

    if failed:
        print(f"\n  Failed: {', '.join(shown(r) for r in failed)}")

    if rows:
        print("\n  Explore a latent space:")
        print(f"    python scripts/explore.py {rows[0]['run']}")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
