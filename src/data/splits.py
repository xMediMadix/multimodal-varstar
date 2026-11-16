"""
Train / validation / test splitting.

Assigns every source a 'split' label. Splitting is either fully random or
stratified on a column, and stratification is the default worth using: it
guarantees that every category, or every part of the observation-count range,
is represented in all three subsets in the same proportion.

Determinism matters here. Sources arrive from a multiprocessing pool in
completion order, which varies between runs, so the frame is sorted by
file_name before anything is shuffled. Without that, the same seed produces a
different partition every time and two runs over the same data are not comparable.

Author: Mate Madarasz
"""

import numpy as np
import pandas as pd


# Number of quantile bins used when stratifying on a continuous column.
N_QUANTILE_BINS = 10
MIN_PER_BIN = 20


def apply_split(meta_df, cfg):
    """Add a 'split' column holding 'train', 'val' or 'test'.

    A test set is created only when test_fraction is above zero, so a two-way
    train/val split is available by leaving it at zero.

    Parameters
    ----------
    meta_df : pd.DataFrame
        Processing metadata. Returned sorted by file_name, with 'split' added.
    cfg : dict
        Full config; the data_split section is used.

    Returns
    -------
    pd.DataFrame
        The frame, sorted deterministically, with the split column.
    """
    split_cfg = cfg.get("data_split", {})
    val_frac = split_cfg.get("val_fraction", 0.15)
    test_frac = split_cfg.get("test_fraction", 0.0)
    seed = split_cfg.get("seed", 42)
    stratify_col = split_cfg.get("stratify", None)

    if val_frac + test_frac >= 1.0:
        raise ValueError(
            f"val_fraction ({val_frac}) + test_fraction ({test_frac}) leaves "
            f"nothing for training."
        )

    if len(meta_df) == 0:
        meta_df["split"] = pd.Series(dtype=str)
        return meta_df

    # Deterministic starting order, independent of pool completion order.
    meta_df = meta_df.sort_values("file_name").reset_index(drop=True)
    meta_df["split"] = ""

    rng = np.random.RandomState(seed)
    three_way = test_frac > 0

    if stratify_col is None:
        _assign(meta_df, meta_df.index.values, val_frac, test_frac, rng)
        _print_totals(meta_df, three_way, "Random split")
        return _verify(meta_df)

    if stratify_col not in meta_df.columns:
        raise ValueError(
            f"data_split.stratify = '{stratify_col}' is not a column in the "
            f"metadata. Available: {sorted(meta_df.columns)}"
        )

    strat = meta_df[stratify_col]

    # A continuous column is binned into quantiles first, so that stratifying
    # on something like n_final spreads short and long light curves evenly
    # rather than creating one category per distinct value.
    if pd.api.types.is_numeric_dtype(strat) and strat.nunique() > N_QUANTILE_BINS * 2:
        n_bins = min(N_QUANTILE_BINS, len(meta_df) // MIN_PER_BIN)
        if n_bins < 2:
            print(f"  Too few sources to bin '{stratify_col}', "
                  f"falling back to a random split.")
            _assign(meta_df, meta_df.index.values, val_frac, test_frac, rng)
            _print_totals(meta_df, three_way, "Random split")
            return _verify(meta_df)

        strat = pd.qcut(strat, q=n_bins, labels=False, duplicates="drop")
        label = f"{stratify_col} (quantile bins)"
    else:
        label = stratify_col

    _stratified(meta_df, strat, label, val_frac, test_frac, rng)
    return _verify(meta_df)


def _assign(meta_df, indices, val_frac, test_frac, rng):
    """Shuffle `indices` and label them test, then val, then train.

    Returns the three counts. Rounding is absorbed by the training set, which
    is the largest, so the fractions are respected as closely as the group
    size allows.
    """
    indices = np.asarray(indices).copy()
    rng.shuffle(indices)

    n = len(indices)
    n_test = int(np.round(n * test_frac))
    n_val = int(np.round(n * val_frac))
    n_train = n - n_val - n_test

    pos = 0
    if n_test:
        meta_df.loc[indices[pos:pos + n_test], "split"] = "test"
        pos += n_test
    if n_val:
        meta_df.loc[indices[pos:pos + n_val], "split"] = "val"
        pos += n_val
    meta_df.loc[indices[pos:], "split"] = "train"

    return n_train, n_val, n_test


def _stratified(meta_df, strat, label, val_frac, test_frac, rng):
    """Split within each category of `strat`, reporting the per-category table.

    Sources with a missing value in the stratification column are split
    together as their own group, so a partially populated column still works.
    """
    three_way = test_frac > 0
    totals = [0, 0, 0]

    print(f"  Stratified split by '{label}':")
    header = f"    {'Category':>14s}  {'Total':>7s}  {'Train':>7s}  {'Val':>7s}"
    if three_way:
        header += f"  {'Test':>7s}"
    print(header)

    groups = [(cat, meta_df.index[strat == cat].values)
              for cat in sorted(strat.dropna().unique())]
    missing = meta_df.index[strat.isna()].values
    if len(missing):
        groups.append(("(missing)", missing))

    for cat, indices in groups:
        counts = _assign(meta_df, indices, val_frac, test_frac, rng)
        totals = [t + c for t, c in zip(totals, counts)]

        row = (f"    {str(cat):>14s}  {len(indices):7d}  "
               f"{counts[0]:7d}  {counts[1]:7d}")
        if three_way:
            row += f"  {counts[2]:7d}"
        print(row)

    row = (f"    {'TOTAL':>14s}  {sum(totals):7d}  "
           f"{totals[0]:7d}  {totals[1]:7d}")
    if three_way:
        row += f"  {totals[2]:7d}"
    print(row)


def _print_totals(meta_df, three_way, label):
    """Print the split sizes for a non-stratified split."""
    counts = meta_df["split"].value_counts()
    msg = (f"  {label}: {counts.get('train', 0)} train, "
           f"{counts.get('val', 0)} val")
    if three_way:
        msg += f", {counts.get('test', 0)} test"
    print(msg)


def _verify(meta_df):
    """Fail loudly if any source ended up without a split label."""
    unassigned = int((meta_df["split"] == "").sum())
    if unassigned:
        raise RuntimeError(
            f"{unassigned} sources were not assigned to a split. "
            f"This is a bug, please report it."
        )
    return meta_df
