"""
Preprocessing diagnostics.

Produces the figures written to <output_dir>/diagnostics: one summary panel
over the whole run, and sets of per-source example plots showing which
observations each preprocessing step removed and why.

Example sets are created only for steps that ran and actually removed
something. When every step is disabled, which is a legitimate configuration
and the one used for sparse surveys, a single set is still produced, spread
evenly over the observation count, so that the user can see what the pipeline
read rather than getting an empty folder.

Author: Mate Madarasz
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from src.data.preprocessing import (
    apply_flag_filter,
    global_sigma_clip,
    load_light_curve,
    local_sigma_clip,
    nightly_aggregate,
)


# =============================================================================
#  SUMMARY FIGURE
# =============================================================================

def plot_summary(meta_df, output_dir):
    """Three-panel overview of the whole run.

    The middle panel adapts: it shows how much each source lost when any
    preprocessing removed observations, and the baseline length distribution
    when nothing did.

    Parameters
    ----------
    meta_df : pd.DataFrame
        Processing metadata for every retained source.
    output_dir : Path
        Directory to write the figure into.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    n_final = meta_df["n_final"]

    ax = axes[0]
    ax.hist(n_final, bins=80, color="steelblue", alpha=0.7, edgecolor="none")
    ax.axvline(n_final.median(), color="black", ls="-", lw=1.5,
               label=f"median = {n_final.median():.0f}")
    ax.set_xlabel("N points (final)")
    ax.set_ylabel("Count")
    ax.set_title(f"Final point count (N = {len(meta_df)} sources)")
    ax.legend()
    ax.grid(True, alpha=0.15)

    ax = axes[1]
    frac_removed = removed_fraction(meta_df)
    if frac_removed.max() > 0:
        ax.hist(frac_removed * 100, bins=80, color="indianred",
                alpha=0.7, edgecolor="none")
        ax.set_xlabel("Points removed (%)")
        ax.set_title("Fraction of observations removed")
    else:
        ax.hist(meta_df["duration_days"], bins=80, color="seagreen",
                alpha=0.7, edgecolor="none")
        ax.set_xlabel("Baseline (days)")
        ax.set_title("Observing baseline (no observations removed)")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.15)

    ax = axes[2]
    ax.scatter(meta_df["median_mag"], n_final, s=1, alpha=0.08,
               c="steelblue", rasterized=True)
    ax.set_xlabel("Median magnitude")
    ax.set_ylabel("N points (final)")
    ax.set_title("Point count vs brightness")
    ax.grid(True, alpha=0.15)

    plt.tight_layout()
    fig.savefig(output_dir / "preprocessing_summary.png", dpi=150)
    plt.close(fig)


def removed_fraction(meta_df):
    """Fraction of observations lost between loading and the final light curve.

    Derived rather than stored, since it is fully determined by n_raw and
    n_final.
    """
    n_raw = meta_df["n_raw"].replace(0, np.nan)
    return (1.0 - meta_df["n_final"] / n_raw).fillna(0.0)


# =============================================================================
#  PER-SOURCE REPLAY
# =============================================================================

def replay_source(file_name, cfg, paths):
    """Re-run the preprocessing chain for one source, keeping every stage.

    The pipeline itself discards intermediate states, so the diagnostics
    replay them. This is why the example plots can show which specific
    observations each step removed.

    Parameters
    ----------
    file_name : str
        Light curve file, relative to raw_lc_dir.
    cfg : dict
        Full config.
    paths : dict
        Resolved paths, using raw_lc_dir.

    Returns
    -------
    dict or None
        Arrays for every stage, plus a boolean mask per step marking the
        observations that step removed. None if the source cannot be read.
    """
    raw_lc_dir = Path(paths["raw_lc_dir"])
    col_cfg = cfg["input"]["columns"]

    data, _ = load_light_curve(
        raw_lc_dir / file_name,
        col_time=col_cfg["time"],
        col_mag=col_cfg["mag"],
        col_error=col_cfg.get("error"),
        col_flags=col_cfg.get("flags"),
    )
    if data is None:
        return None
    mjd_raw, mag_raw, magerr_raw, flags_raw = data

    result = {"mjd_raw": mjd_raw, "mag_raw": mag_raw, "magerr_raw": magerr_raw}

    # --- Flag filtering ---
    flag_cfg = cfg.get("flag_filtering", {})
    if flags_raw is not None and flag_cfg.get("enabled", False):
        kept = apply_flag_filter(flags_raw, flag_cfg["mode"], flag_cfg["values"])
    else:
        kept = np.ones(len(mjd_raw), dtype=bool)
    result["flag_removed"] = ~kept

    mjd_f, mag_f = mjd_raw[kept], mag_raw[kept]
    magerr_f = magerr_raw[kept] if magerr_raw is not None else None
    result["mjd_after_flags"] = mjd_f
    result["mag_after_flags"] = mag_f

    # --- Nightly aggregation ---
    agg_cfg = cfg.get("nightly_aggregation", {})
    if agg_cfg.get("enabled", False) and len(mjd_f) > 0:
        strategy = agg_cfg.get("strategy", "mag_grid")
        mjd_a, mag_a, magerr_a = nightly_aggregate(
            mjd_f, mag_f, magerr_f, strategy=strategy,
            bin_width=agg_cfg.get("mag_grid", {}).get("bin_width", 0.05),
        )
        if strategy == "mag_grid" or strategy.startswith("select_"):
            # These strategies keep real observations, so surviving points can
            # be identified by their timestamps.
            kept = np.isin(mjd_f, mjd_a)
        else:
            # Averaging strategies synthesise new points, so every night with
            # more than one observation is marked as replaced.
            nights = np.floor(mjd_f - 0.5).astype(np.int64)
            ids, counts = np.unique(nights, return_counts=True)
            per_night = dict(zip(ids, counts))
            kept = np.array([per_night[n] == 1 for n in nights])
        result["agg_removed"] = ~kept
    else:
        mjd_a, mag_a, magerr_a = mjd_f, mag_f, magerr_f
        result["agg_removed"] = np.zeros(len(mjd_f), dtype=bool)

    result["mjd_after_agg"] = mjd_a
    result["mag_after_agg"] = mag_a

    # --- Sigma clipping ---
    clip_cfg = cfg.get("sigma_clipping", {})
    if clip_cfg.get("enabled", False) and len(mjd_a) > 0:
        floor = clip_cfg.get("robust_std_floor", 0.02)
        if clip_cfg.get("mode", "local") == "local":
            local_cfg = clip_cfg.get("local", {})
            kept = local_sigma_clip(
                mjd_a, mag_a, sigma=clip_cfg.get("sigma", 5.0),
                window_size=local_cfg.get("window_size", 40),
                min_neighbors=local_cfg.get("min_neighbors", 5),
                robust_std_floor=floor,
            )
        else:
            global_cfg = clip_cfg.get("global", {})
            kept = global_sigma_clip(
                mag_a, sigma=clip_cfg.get("sigma", 5.0),
                iterations=global_cfg.get("iterations", 3),
                robust_std_floor=floor,
            )
    else:
        kept = np.ones(len(mjd_a), dtype=bool)
    result["clip_removed"] = ~kept

    result["mjd_final"] = mjd_a[kept]
    result["mag_final"] = mag_a[kept]
    result["magerr_final"] = magerr_a[kept] if magerr_a is not None else None

    return result


# =============================================================================
#  EXAMPLE PLOTS
# =============================================================================

def plot_example(result, meta_row, plot_idx, n_total, save_path):
    """Plot one source with every removed observation marked by its step.

    Raw observations are drawn faintly underneath, removals are crossed out in
    a colour per step, and the surviving light curve is drawn on top.
    """
    fig, ax = plt.subplots(figsize=(16, 6))

    mjd_raw = result["mjd_raw"]
    mag_raw = result["mag_raw"]
    magerr_raw = result["magerr_raw"]
    has_errors = magerr_raw is not None

    if has_errors:
        ax.errorbar(mjd_raw, mag_raw, yerr=magerr_raw, fmt=".", ms=3,
                    color="black", ecolor="gray", elinewidth=0.5,
                    alpha=0.4, zorder=1)
    else:
        ax.plot(mjd_raw, mag_raw, ".", ms=3, color="black", alpha=0.4, zorder=1)

    layers = [
        ("flag_removed", "mjd_raw", "mag_raw", "#d32f2f", 3, "flag removed"),
        ("agg_removed", "mjd_after_flags", "mag_after_flags", "#f57c00", 4,
         "aggregation removed"),
        ("clip_removed", "mjd_after_agg", "mag_after_agg", "#7b1fa2", 5,
         "sigma clipped"),
    ]
    counts = {}
    for key, t_key, m_key, colour, z, label in layers:
        mask = result[key]
        counts[key] = int(mask.sum())
        if counts[key]:
            ax.plot(result[t_key][mask], result[m_key][mask], "x", ms=7, mew=1.3,
                    color=colour, alpha=0.85, zorder=z,
                    label=f"{label} ({counts[key]})")

    mjd_final = result["mjd_final"]
    mag_final = result["mag_final"]
    magerr_final = result["magerr_final"]
    n_final = len(mjd_final)

    if has_errors and magerr_final is not None:
        ax.errorbar(mjd_final, mag_final, yerr=magerr_final, fmt=".", ms=5,
                    color="black", ecolor="dimgray", elinewidth=0.6,
                    alpha=0.85, zorder=6, label=f"final ({n_final})")
    else:
        ax.plot(mjd_final, mag_final, ".", ms=5, color="black", alpha=0.85,
                zorder=6, label=f"final ({n_final})")

    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Magnitude", fontsize=11)
    ax.invert_yaxis()
    ax.legend(fontsize=9, loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.15)

    n_raw = len(mjd_raw)
    removed = (1.0 - n_final / n_raw) * 100 if n_raw else 0.0
    title = (f"[{plot_idx:03d}/{n_total}]  {Path(meta_row['file_name']).stem}  |  "
             f"{n_raw} -> {n_final} pts")
    if removed > 0:
        title += (f"  (removed {removed:.1f}%: flag={counts['flag_removed']}, "
                  f"agg={counts['agg_removed']}, clip={counts['clip_removed']})")
    ax.set_title(title, fontsize=11)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_example_set(meta_df, cfg, paths, output_dir, sort_column,
                     folder_name, n_examples, desc, require_nonzero=True):
    """Generate a set of examples spread evenly over `sort_column`.

    Parameters
    ----------
    require_nonzero : bool
        When True, only sources where the column is above zero are considered,
        which is what makes a per-step set show sources that step affected.
        When False, the whole sample is used, which is how the fallback set
        works when no step removed anything.

    Returns
    -------
    int
        Number of plots written.
    """
    if n_examples <= 0 or len(meta_df) == 0:
        return 0

    subset = meta_df[meta_df[sort_column] > 0] if require_nonzero else meta_df
    if len(subset) == 0:
        return 0

    target_dir = output_dir / "examples" / folder_name
    target_dir.mkdir(parents=True, exist_ok=True)

    ordered = subset.sort_values(sort_column).reset_index(drop=True)
    n_examples = min(n_examples, len(ordered))
    picks = np.linspace(0, len(ordered) - 1, n_examples, dtype=int)

    n_plotted = 0
    for plot_idx, row_idx in enumerate(tqdm(picks, desc=desc, unit="plot")):
        row = ordered.iloc[row_idx]
        result = replay_source(row["file_name"], cfg, paths)
        if result is None:
            continue

        value = row[sort_column]
        value_str = f"{value:.3f}" if isinstance(value, float) else str(value)
        save_path = target_dir / f"example_{plot_idx + 1:03d}_{sort_column}_{value_str}.png"
        plot_example(result, row, plot_idx + 1, n_examples, save_path)
        n_plotted += 1

    return n_plotted


def generate_diagnostics(meta_df, cfg, paths, diag_dir, n_examples=50):
    """Write the summary figure and every applicable example set.

    One set is produced per preprocessing step that ran and removed something,
    plus one over the total reduction. If nothing was removed at all, a single
    set spread over the observation count is produced instead, so the folder
    is never silently empty.
    """
    if len(meta_df) == 0:
        return

    plot_summary(meta_df, diag_dir)
    print(f"  Saved: {diag_dir / 'preprocessing_summary.png'}")

    if n_examples <= 0:
        return

    df = meta_df.copy()
    df["_total_removed"] = df["n_raw"] - df["n_final"]

    # Each step's removal count is the drop from the previous stage. The
    # previous stage is whichever earlier column exists, since the columns are
    # only written for steps that ran.
    previous = "n_raw"
    step_sets = []

    if "n_after_flags" in df.columns:
        df["_flag_removed"] = df[previous] - df["n_after_flags"]
        step_sets.append(("_flag_removed", "by_flag_removal", "Flag removal"))
        previous = "n_after_flags"

    if "n_after_aggregation" in df.columns:
        df["_agg_removed"] = df[previous] - df["n_after_aggregation"]
        step_sets.append(("_agg_removed", "by_aggregation", "Aggregation"))
        previous = "n_after_aggregation"

    if "n_after_clipping" in df.columns:
        df["_clip_removed"] = df[previous] - df["n_after_clipping"]
        step_sets.append(("_clip_removed", "by_sigma_clipping", "Sigma clipping"))

    if df["_total_removed"].max() > 0:
        sets = [("_total_removed", "by_total_reduction", "Total reduction", True)]
        sets += [(c, f, d, True) for c, f, d in step_sets]
    else:
        # Nothing was removed anywhere, so sort by length instead and say so.
        print("  No observations were removed by any step; "
              "examples are spread over the observation count instead.")
        sets = [("n_final", "by_observation_count", "Observation count", False)]

    for column, folder, desc, require_nonzero in sets:
        n = plot_example_set(
            df, cfg, paths, diag_dir, sort_column=column, folder_name=folder,
            n_examples=n_examples, desc=f"  {desc} examples",
            require_nonzero=require_nonzero,
        )
        if n > 0:
            print(f"  Saved: examples/{folder}/ ({n} plots)")
