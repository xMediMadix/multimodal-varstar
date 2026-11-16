#!/usr/bin/env python3
"""
Preprocess light curves into the format the framework trains on.

Reads a source catalogue and one CSV per source, applies whichever
preprocessing steps the config enables, and writes one .npz per source plus a
metadata.csv describing the run.

    python scripts/prepare_data.py --config config/tutorial/preprocess_demo_training.yaml
    python scripts/prepare_data.py --config config/my.yaml --dry-run
    python scripts/prepare_data.py --config config/my.yaml --overwrite

An output directory that already holds files is never written into silently.

Output:
    <output_dir>/
      metadata.csv        one row per retained source, with the split assignment
      data/               one .npz per source (mjd, mag, and magerr if available)
      diagnostics/        summary figure and per-source example plots
      preprocessing.yaml  the config that produced this directory, so that
                          inference can check new data was prepared the same way

Author: Mate Madarasz
"""

import argparse
import os
import shutil
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.diagnostics import generate_diagnostics, removed_fraction
from src.data.preprocessing import process_one_source
from src.data.splits import apply_split
from src.utils.columns import classify_columns
from src.utils.config import (
    load_config,
    report,
    resolve_path,
    validate_preprocessing_config,
)

def print_header(cfg, config_path, paths):
    """One block describing what is about to run."""
    columns = cfg["input"]["columns"]
    agg = cfg.get("nightly_aggregation", {})
    clip = cfg.get("sigma_clipping", {})

    print("=" * 70)
    print("  Light curve preprocessing")
    print("=" * 70)
    print(f"  Config:       {config_path}")
    print(f"  Light curves: {paths['raw_lc_dir']}")
    print(f"  Catalogue:    {paths['catalogue']}")
    print(f"  Output:       {paths['output_dir']}")
    print(f"  Columns:      time={columns['time']!r}, mag={columns['mag']!r}, "
          f"error={columns.get('error')!r}, flags={columns.get('flags')!r}")

    if cfg.get("flag_filtering", {}).get("enabled"):
        flag_cfg = cfg["flag_filtering"]
        print(f"  Flags:        {flag_cfg['mode']} {flag_cfg['values']}")
    else:
        print("  Flags:        no filtering")

    if agg.get("enabled"):
        strategy = agg.get("strategy", "mag_grid")
        if strategy == "mag_grid":
            width = agg.get("mag_grid", {}).get("bin_width", 0.05)
            print(f"  Nightly agg:  {strategy} (bin width {width} mag)")
        else:
            print(f"  Nightly agg:  {strategy}")
    else:
        print("  Nightly agg:  disabled")

    if clip.get("enabled"):
        mode = clip.get("mode", "local")
        detail = (f"window {clip.get('local', {}).get('window_size', 40)}"
                  if mode == "local"
                  else f"{clip.get('global', {}).get('iterations', 3)} iterations")
        print(f"  Sigma clip:   {mode}, sigma {clip.get('sigma', 5.0)}, {detail}")
    else:
        print("  Sigma clip:   disabled")

    print(f"  Min points:   {cfg.get('min_points_final', 50)}")
    print("=" * 70)


def load_catalogue(catalogue_path, raw_lc_dir):
    """Read the source catalogue and check it against the light curve directory.

    Two failure modes are caught here rather than midway through processing:
    catalogue rows whose light curve file is absent, and rows whose file names
    collapse to the same .npz stem, which would silently overwrite each other.
    """
    cat = pd.read_csv(catalogue_path)

    required = ["file_name", "ra", "dec"]
    missing_cols = [c for c in required if c not in cat.columns]
    if missing_cols:
        print(f"\nERROR: the source catalogue is missing required column(s): "
              f"{missing_cols}\n  Found: {list(cat.columns)}")
        sys.exit(1)

    if cat["file_name"].duplicated().any():
        n = int(cat["file_name"].duplicated().sum())
        print(f"\nERROR: {n} duplicated file_name entries in the catalogue.")
        sys.exit(1)

    stems = cat["file_name"].apply(lambda p: Path(p).stem)
    if stems.duplicated().any():
        clashing = cat.loc[stems.duplicated(keep=False), "file_name"].head(4)
        print("\nERROR: different catalogue entries map to the same output "
              "file name, so they would overwrite each other:\n  "
              + "\n  ".join(clashing))
        sys.exit(1)

    present = cat["file_name"].apply(lambda fn: (raw_lc_dir / fn).exists())
    if not present.all():
        n_missing = int((~present).sum())
        print(f"  WARNING: {n_missing} light curve file(s) not found in "
              f"{raw_lc_dir}, skipping them. For example:")
        for fn in cat.loc[~present, "file_name"].head(3):
            print(f"    {fn}")
        cat = cat[present].reset_index(drop=True)

    if len(cat) == 0:
        print("\nERROR: no usable sources in the catalogue.")
        sys.exit(1)

    return cat


# What this script writes into the output directory. Only these are removed
# by --overwrite, so anything else a user keeps there survives.
OUTPUTS = ("metadata.csv", "preprocessing.yaml", "data", "diagnostics")


def check_output_dir(output_dir, overwrite):
    """Refuse a non-empty output directory unless overwriting was asked for.

    Returns the list of previous outputs to clear, empty when there are none.
    """
    if not output_dir.exists() or not any(output_dir.iterdir()):
        return []

    previous = [name for name in OUTPUTS if (output_dir / name).exists()]
    if not overwrite:
        what = ("a previous preprocessing run" if previous
                else "files that are not from this script")
        print(f"\nERROR: {output_dir} already exists and holds {what}.\n"
              f"  Either rerun with --overwrite to replace this script's "
              f"outputs there, or set paths.output_dir to a new directory.")
        sys.exit(1)
    return previous


def check_stratify_column(cfg, cat):
    """Verify the stratification column will exist once metadata is built."""
    stratify = cfg.get("data_split", {}).get("stratify")
    if stratify is None:
        return

    generated = {"n_raw", "n_final", "duration_days", "median_mag",
                 "std_mag", "amplitude", "median_magerr"}
    available = set(cat.columns) | generated
    if stratify not in available:
        print(f"\nERROR: data_split.stratify = '{stratify}' will not exist in "
              f"the metadata.\n  Catalogue columns: {sorted(cat.columns)}\n"
              f"  Generated columns: {sorted(generated)}")
        sys.exit(1)


def print_summary(meta_df, rejections, elapsed, n_attempted):
    """Report what was kept, what was dropped and why."""
    print(f"\n{'=' * 70}")
    print("  Summary")
    print("=" * 70)
    print(f"  Kept:      {len(meta_df):,d} of {n_attempted:,d} sources")
    print(f"  Rejected:  {sum(rejections.values()):,d}")
    for reason, count in rejections.most_common():
        print(f"               {count:6,d}  {reason}")
    print(f"  Runtime:   {elapsed:.0f}s "
          f"({1000 * elapsed / max(n_attempted, 1):.1f} ms/source)")

    if len(meta_df) == 0:
        return

    n_final = meta_df["n_final"]
    print(f"\n  Points per source: min {n_final.min()}, "
          f"median {n_final.median():.0f}, max {n_final.max()}")

    frac = removed_fraction(meta_df)
    if frac.max() > 0:
        print(f"  Removed per source: median {frac.median():.1%}, "
              f"max {frac.max():.1%}")
    else:
        print("  Removed per source: nothing, every step was disabled")

    roles = classify_columns(meta_df)
    for col in roles["categorical"]:
        counts = meta_df[col].value_counts().sort_index()
        print(f"\n  {col} ({int(counts.sum()):,d} of {len(meta_df):,d} labelled):")
        for label, count in counts.items():
            print(f"    {str(label):>12s}: {count:6,d} "
                  f"({100 * count / len(meta_df):5.1f}%)")

    if "split" in meta_df.columns:
        counts = meta_df["split"].value_counts()
        parts = [f"{name} {counts.get(name, 0):,d}"
                 for name in ("train", "val", "test") if counts.get(name, 0)]
        print(f"\n  Split: {', '.join(parts)}")


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess light curves into the framework's input format.",
    )
    parser.add_argument("--config", type=str, required=True,
                        help="Preprocessing config file. See "
                             "config/preprocessing_reference.yaml for every option.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate the config and the catalogue, then stop.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the outputs of a previous run in the "
                             "output directory.")
    args = parser.parse_args()

    # --- Config ---
    try:
        cfg = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)

    errors, warnings = validate_preprocessing_config(cfg, PROJECT_ROOT)
    if not report(errors, warnings, args.config):
        sys.exit(1)

    raw_lc_dir = resolve_path(cfg["paths"]["raw_lc_dir"], PROJECT_ROOT)
    catalogue_path = resolve_path(cfg["paths"]["source_catalogue"], PROJECT_ROOT)
    output_dir = resolve_path(cfg["paths"]["output_dir"], PROJECT_ROOT)
    data_dir = output_dir / "data"
    diag_dir = output_dir / "diagnostics"

    print_header(cfg, args.config, {
        "raw_lc_dir": raw_lc_dir,
        "catalogue": catalogue_path,
        "output_dir": output_dir,
    })

    # Checked before any work, and in a dry run too, since the real run would
    # stop here.
    to_clear = check_output_dir(output_dir, args.overwrite)

    # --- Catalogue ---
    print("\n[1/4] Reading the source catalogue...")
    cat = load_catalogue(catalogue_path, raw_lc_dir)
    check_stratify_column(cfg, cat)

    extra = [c for c in cat.columns if c not in ("file_name", "ra", "dec")]
    print(f"  {len(cat):,d} sources, carrying {len(extra)} extra column(s)"
          + (f": {', '.join(extra)}" if extra else ""))

    if args.dry_run:
        print("\n  Dry run: the config and catalogue are valid. Stopping here.")
        return

    if to_clear:
        for name in to_clear:
            path = output_dir / name
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        print(f"\n  Overwriting: removed the previous {', '.join(to_clear)}")

    data_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    # Kept with the data it produced, so that a model trained on this
    # directory can later check that new data was prepared the same way.
    shutil.copy2(args.config, output_dir / "preprocessing.yaml")

    # --- Process ---
    proc_cfg = cfg.get("processing", {})
    n_workers = proc_cfg.get("n_workers") or max(1, (os.cpu_count() or 2) // 2)
    show_progress = proc_cfg.get("progress_bar", True)

    paths = {"raw_lc_dir": str(raw_lc_dir), "data_dir": str(data_dir)}
    tasks = [(row, cfg, paths) for row in cat.to_dict("records")]

    print(f"\n[2/4] Preprocessing {len(tasks):,d} sources on {n_workers} workers...")
    t0 = time.time()

    metadata_rows, rejections = [], Counter()
    with Pool(processes=n_workers) as pool:
        results = pool.imap_unordered(process_one_source, tasks, chunksize=32)
        if show_progress:
            results = tqdm(results, total=len(tasks), desc="  processing",
                           unit="src")
        for meta, reason in results:
            if meta is not None:
                metadata_rows.append(meta)
            else:
                rejections[reason] += 1

    elapsed = time.time() - t0
    meta_df = pd.DataFrame(metadata_rows)

    if len(meta_df) == 0:
        print("\nERROR: every source was rejected:")
        for reason, count in rejections.most_common():
            print(f"    {count:6,d}  {reason}")
        sys.exit(1)

    # --- Split ---
    split_cfg = cfg.get("data_split")
    if split_cfg:
        val_frac = split_cfg.get("val_fraction", 0.15)
        test_frac = split_cfg.get("test_fraction", 0.0)
        stratify = split_cfg.get("stratify")
        shares = f"{1 - val_frac - test_frac:.0%}/{val_frac:.0%}"
        if test_frac > 0:
            shares += f"/{test_frac:.0%}"
        how = f"stratified on {stratify!r}" if stratify else "unstratified"
        print(f"\n[3/4] Splitting {shares}, {how}...")
        meta_df = apply_split(meta_df, cfg)
    else:
        print("\n[3/4] No data_split section, skipping the split.")
        meta_df = meta_df.sort_values("file_name").reset_index(drop=True)

    meta_path = output_dir / "metadata.csv"
    meta_df.to_csv(meta_path, index=False)

    print_summary(meta_df, rejections, elapsed, len(tasks))

    # --- Diagnostics ---
    n_examples = cfg.get("diagnostics", {}).get("n_examples", 50)
    if n_examples > 0:
        print(f"\n[4/4] Diagnostics (up to {n_examples} examples per set)...")
        generate_diagnostics(meta_df, cfg, paths, diag_dir, n_examples=n_examples)
    else:
        print("\n[4/4] Diagnostics disabled (diagnostics.n_examples is 0).")

    print(f"\n{'=' * 70}")
    print(f"  {output_dir}")
    print(f"    metadata.csv        {len(meta_df):,d} rows")
    print(f"    data/               {len(meta_df):,d} .npz files")
    print(f"    diagnostics/")
    print(f"    preprocessing.yaml")
    print("=" * 70)
    print("\n  Next: set data.dataset_dir in a training config to this "
          "directory, and run")
    print(f"    python scripts/train.py --config <your training config>")


if __name__ == "__main__":
    main()
