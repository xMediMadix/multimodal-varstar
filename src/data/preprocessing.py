"""
Light curve preprocessing.

The algorithmic core of scripts/prepare_data.py: reading a survey light curve
from CSV, optionally filtering on quality flags, aggregating same-night
observations, clipping outliers, and writing the network-ready .npz file plus
one metadata row.

Every step after loading is optional and off unless the config enables it. The
published results used only magnitude-grid nightly aggregation; the remaining
strategies are provided for adapting the pipeline to other surveys.

Author: Mate Madarasz
"""

from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
#  LIGHT CURVE I/O
# =============================================================================

def load_light_curve(filepath, col_time, col_mag, col_error=None, col_flags=None):
    """Load one light curve from a CSV file.

    Reads only the configured columns, coerces them to numeric, and drops rows
    with a missing time or magnitude, or a non-positive uncertainty. Columns
    beyond those named in the config are ignored. Adapting it to a new survey
    is a matter of naming the right columns, not reformatting the data.

    Parameters
    ----------
    filepath : str or Path
        Path to the CSV file.
    col_time : str
        Column holding the timestamps. Any continuous time system works, as
        the values are only ever used as differences.
    col_mag : str
        Column holding the magnitudes.
    col_error : str or None
        Column holding the photometric uncertainties, or None if the survey
        does not provide them.
    col_flags : str or None
        Column holding quality flags, or None.

    Returns
    -------
    data : tuple or None
        (mjd, mag, magerr, flags), time-sorted, with magerr and flags None
        when the corresponding column was not configured. None on rejection.
    reason : str or None
        Why the source was rejected, or None on success.
    """
    try:
        df = pd.read_csv(filepath, engine="python", sep=",")
    except FileNotFoundError:
        return None, "file not found"
    except Exception as exc:
        return None, f"unreadable ({exc.__class__.__name__})"

    requested = [col_time, col_mag]
    if col_error:
        requested.append(col_error)
    if col_flags:
        requested.append(col_flags)

    for col in requested:
        if col not in df.columns:
            return None, f"missing column '{col}'"
        df[col] = pd.to_numeric(df[col], errors="coerce")

    mask = df[col_time].notna() & df[col_mag].notna()
    if col_error:
        mask &= df[col_error].notna() & (df[col_error] > 0)

    df = df[mask].sort_values(col_time).reset_index(drop=True)

    if len(df) < 3:
        return None, "fewer than 3 usable rows"

    mjd = df[col_time].values.astype(np.float64)
    mag = df[col_mag].values.astype(np.float64)
    magerr = df[col_error].values.astype(np.float64) if col_error else None
    flags = df[col_flags].values if col_flags else None

    return (mjd, mag, magerr, flags), None


# =============================================================================
#  FLAG FILTERING
# =============================================================================

def apply_flag_filter(flags, mode, values):
    """Boolean mask from a quality flag column.

    Parameters
    ----------
    flags : np.ndarray
        Flag value per observation.
    mode : str
        "keep" retains only observations whose flag is in `values`.
        "reject" removes them.
    values : list
        Flag values to keep or reject.

    Returns
    -------
    np.ndarray of bool
        True for observations that pass.
    """
    in_set = np.isin(flags, list(values))
    if mode == "keep":
        return in_set
    if mode == "reject":
        return ~in_set
    raise ValueError(
        f"Unknown flag filter mode: '{mode}'. Use 'keep' or 'reject'."
    )


# =============================================================================
#  NIGHTLY AGGREGATION
# =============================================================================

def nightly_aggregate(mjd, mag, magerr, strategy="mag_grid", bin_width=0.05):
    """Combine same-night observations into fewer points.

    Nights are delimited by floor(time - 0.5), which puts the boundary at noon
    UT, the usual convention for MJD-based surveys.

    The mag_grid strategy is magnitude-adaptive: same-night observations are
    binned by magnitude and one point is kept per occupied bin. A constant
    source collapses to a single point because its scatter fits in one bin,
    while a short-period variable with real intra-night amplitude occupies
    several bins and keeps its phase coverage. The other strategies collapse
    every night to exactly one point, or replace it with a synthetic average.

    Parameters
    ----------
    mjd : np.ndarray
        Timestamps, sorted.
    mag : np.ndarray
        Magnitudes.
    magerr : np.ndarray or None
        Uncertainties. Required for "weighted_average" and "select_best_snr".
    strategy : str
        One of mag_grid, weighted_average, simple_average, select_closest,
        select_best_snr, select_median.
    bin_width : float
        Magnitude bin width, used by mag_grid only. Should exceed the typical
        photometric noise so that noise does not open extra bins, while
        staying small enough to resolve genuine intra-night variability.

    Returns
    -------
    mjd_out, mag_out, magerr_out : np.ndarray
        Aggregated arrays. magerr_out is None when the input had no
        uncertainties and the strategy does not synthesise them.
    """
    night_ids = np.floor(mjd - 0.5).astype(np.int64)
    unique_nights = np.unique(night_ids)
    has_errors = magerr is not None

    out_t, out_m, out_e = [], [], []

    for nid in unique_nights:
        idx = np.where(night_ids == nid)[0]

        if len(idx) == 1:
            # A lone observation is kept as-is whatever the strategy.
            i = idx[0]
            out_t.append(mjd[i])
            out_m.append(mag[i])
            if has_errors:
                out_e.append(magerr[i])
            continue

        t_night = mjd[idx]
        m_night = mag[idx]
        e_night = magerr[idx] if has_errors else None

        if strategy == "mag_grid":
            mag_min = m_night.min()
            mag_range = m_night.max() - mag_min

            if mag_range < bin_width:
                # Everything fits in one bin: keep the single best point.
                if has_errors:
                    best = np.argmin(e_night)
                else:
                    best = np.argmin(np.abs(m_night - np.median(m_night)))
                out_t.append(t_night[best])
                out_m.append(m_night[best])
                if has_errors:
                    out_e.append(e_night[best])
            else:
                bin_indices = np.floor((m_night - mag_min) / bin_width).astype(int)
                for b in np.unique(bin_indices):
                    in_bin = np.where(bin_indices == b)[0]
                    if has_errors:
                        best = in_bin[np.argmin(e_night[in_bin])]
                    else:
                        bin_center = mag_min + (b + 0.5) * bin_width
                        best = in_bin[np.argmin(np.abs(m_night[in_bin] - bin_center))]
                    out_t.append(t_night[best])
                    out_m.append(m_night[best])
                    if has_errors:
                        out_e.append(e_night[best])

        elif strategy == "weighted_average":
            w = 1.0 / e_night ** 2
            out_t.append(np.average(t_night, weights=w))
            out_m.append(np.average(m_night, weights=w))
            out_e.append(1.0 / np.sqrt(np.sum(w)))

        elif strategy == "simple_average":
            out_t.append(np.mean(t_night))
            out_m.append(np.mean(m_night))
            if has_errors:
                out_e.append(np.sqrt(np.sum(e_night ** 2)) / len(e_night))
            else:
                # No uncertainties available, so use the nightly scatter.
                out_e.append(np.std(m_night))

        elif strategy == "select_closest":
            if has_errors:
                ref_mag = np.average(m_night, weights=1.0 / e_night ** 2)
            else:
                ref_mag = np.mean(m_night)
            best = np.argmin(np.abs(m_night - ref_mag))
            out_t.append(t_night[best])
            out_m.append(m_night[best])
            if has_errors:
                out_e.append(e_night[best])

        elif strategy == "select_best_snr":
            best = np.argmin(e_night)
            out_t.append(t_night[best])
            out_m.append(m_night[best])
            out_e.append(e_night[best])

        elif strategy == "select_median":
            best = np.argmin(np.abs(m_night - np.median(m_night)))
            out_t.append(t_night[best])
            out_m.append(m_night[best])
            if has_errors:
                out_e.append(e_night[best])

        else:
            raise ValueError(
                f"Unknown nightly aggregation strategy: '{strategy}'."
            )

    mjd_out = np.array(out_t, dtype=np.float64)
    mag_out = np.array(out_m, dtype=np.float64)

    if has_errors or strategy == "simple_average":
        magerr_out = np.array(out_e, dtype=np.float64)
    else:
        magerr_out = None

    # mag_grid emits points bin by bin within each night, so the result is not
    # necessarily time-ordered even though the nights are.
    order = np.argsort(mjd_out)
    mjd_out = mjd_out[order]
    mag_out = mag_out[order]
    if magerr_out is not None:
        magerr_out = magerr_out[order]

    return mjd_out, mag_out, magerr_out


# =============================================================================
#  SIGMA CLIPPING
# =============================================================================

def local_sigma_clip(mjd, mag, sigma, window_size, min_neighbors, robust_std_floor):
    """Flag outliers relative to their temporal neighbourhood.

    Each point is compared with the median and MAD-based robust scatter of its
    nearest neighbours in time. This suits non-periodic variables such as
    YSOs and AGN, where a global threshold would clip genuine state changes.

    Parameters
    ----------
    mjd : np.ndarray
        Timestamps, sorted.
    mag : np.ndarray
        Magnitudes.
    sigma : float
        Threshold in robust standard deviations.
    window_size : int
        Neighbourhood size, half on each side in time.
    min_neighbors : int
        Points with fewer neighbours than this are never clipped, which
        protects the ends of the light curve.
    robust_std_floor : float
        Lower bound on the robust scatter, so that a nearly constant source
        does not have its noise clipped away.

    Returns
    -------
    np.ndarray of bool
        True for observations that pass.
    """
    n = len(mjd)
    if n < min_neighbors:
        return np.ones(n, dtype=bool)

    order = np.argsort(mjd)
    m_sorted = mag[order]
    mask = np.ones(n, dtype=bool)
    half = window_size // 2

    for pos in range(n):
        lo = max(0, pos - half)
        hi = min(n, pos + half + 1)
        if hi - lo < min_neighbors:
            continue

        neighbourhood = m_sorted[lo:hi]
        med = np.median(neighbourhood)
        robust_std = max(
            1.4826 * np.median(np.abs(neighbourhood - med)), robust_std_floor
        )
        if np.abs(m_sorted[pos] - med) > sigma * robust_std:
            mask[order[pos]] = False

    return mask


def global_sigma_clip(mag, sigma, iterations, robust_std_floor):
    """Flag outliers relative to the whole light curve, iteratively.

    Appropriate for periodic variables such as pulsators. For sources with
    genuine large-amplitude excursions, prefer the local mode.

    Parameters
    ----------
    mag : np.ndarray
        Magnitudes.
    sigma : float
        Threshold in robust standard deviations.
    iterations : int
        Number of passes, each recomputing the statistics on survivors.
    robust_std_floor : float
        Lower bound on the robust scatter.

    Returns
    -------
    np.ndarray of bool
        True for observations that pass.
    """
    mask = np.ones(len(mag), dtype=bool)

    for _ in range(iterations):
        m_clean = mag[mask]
        if len(m_clean) < 5:
            break
        med = np.median(m_clean)
        robust_std = max(
            1.4826 * np.median(np.abs(m_clean - med)), robust_std_floor
        )
        mask &= np.abs(mag - med) <= sigma * robust_std

    return mask


# =============================================================================
#  SINGLE-SOURCE PROCESSING
# =============================================================================

def process_one_source(args):
    """Run the full chain for one source and write its .npz file.

    load -> flag filter -> nightly aggregation -> sigma clipping -> save.

    The metadata row records only the steps that actually ran. A run with
    every step disabled produces n_raw and n_final and nothing else. The
    columns present therefore describe which steps were applied.

    Parameters
    ----------
    args : tuple
        (source_row, cfg, paths), where source_row is the catalogue row as a
        dict, and paths holds pre-resolved raw_lc_dir and data_dir.

    Returns
    -------
    meta : dict or None
        Metadata row, or None if the source was rejected.
    reason : str or None
        Why it was rejected, or None on success.
    """
    source_row, cfg, paths = args

    raw_lc_dir = Path(paths["raw_lc_dir"])
    data_dir = Path(paths["data_dir"])
    col_cfg = cfg["input"]["columns"]

    file_name = source_row["file_name"]

    # --- Load ---
    data, reason = load_light_curve(
        raw_lc_dir / file_name,
        col_time=col_cfg["time"],
        col_mag=col_cfg["mag"],
        col_error=col_cfg.get("error"),
        col_flags=col_cfg.get("flags"),
    )
    if data is None:
        return None, reason
    mjd, mag, magerr, flags = data

    n_raw = len(mjd)
    counts = {"n_raw": n_raw}

    # --- Flag filtering ---
    if flags is not None and cfg.get("flag_filtering", {}).get("enabled", False):
        flag_cfg = cfg["flag_filtering"]
        keep = apply_flag_filter(flags, flag_cfg["mode"], flag_cfg["values"])
        mjd, mag = mjd[keep], mag[keep]
        if magerr is not None:
            magerr = magerr[keep]
        counts["n_after_flags"] = len(mjd)

        if len(mjd) < 3:
            return None, "fewer than 3 points after flag filtering"

    # --- Nightly aggregation ---
    agg_cfg = cfg.get("nightly_aggregation", {})
    if agg_cfg.get("enabled", False):
        mjd, mag, magerr = nightly_aggregate(
            mjd, mag, magerr,
            strategy=agg_cfg.get("strategy", "mag_grid"),
            bin_width=agg_cfg.get("mag_grid", {}).get("bin_width", 0.05),
        )
        counts["n_after_aggregation"] = len(mjd)

        if len(mjd) < 3:
            return None, "fewer than 3 points after aggregation"

    # --- Sigma clipping ---
    clip_cfg = cfg.get("sigma_clipping", {})
    if clip_cfg.get("enabled", False):
        mode = clip_cfg.get("mode", "local")
        floor = clip_cfg.get("robust_std_floor", 0.02)

        if mode == "local":
            local_cfg = clip_cfg.get("local", {})
            keep = local_sigma_clip(
                mjd, mag,
                sigma=clip_cfg.get("sigma", 5.0),
                window_size=local_cfg.get("window_size", 40),
                min_neighbors=local_cfg.get("min_neighbors", 5),
                robust_std_floor=floor,
            )
        else:
            global_cfg = clip_cfg.get("global", {})
            keep = global_sigma_clip(
                mag,
                sigma=clip_cfg.get("sigma", 5.0),
                iterations=global_cfg.get("iterations", 3),
                robust_std_floor=floor,
            )

        mjd, mag = mjd[keep], mag[keep]
        if magerr is not None:
            magerr = magerr[keep]
        counts["n_after_clipping"] = len(mjd)

    n_final = len(mjd)

    min_pts = cfg.get("min_points_final", 50)
    if n_final < min_pts:
        return None, f"fewer than min_points_final ({min_pts}) after preprocessing"

    # --- Save ---
    stem = Path(file_name).stem
    npz_path = data_dir / f"{stem}.npz"

    save_dict = {"mjd": mjd.astype(np.float64), "mag": mag.astype(np.float64)}
    if magerr is not None:
        save_dict["magerr"] = magerr.astype(np.float64)
    np.savez_compressed(npz_path, **save_dict)

    # --- Metadata row ---
    meta = {
        "file_name": file_name,
        "npz_file": f"{stem}.npz",
        "ra": source_row["ra"],
        "dec": source_row["dec"],
        **counts,
        "n_final": n_final,
        "duration_days": round(float(mjd[-1] - mjd[0]), 2),
        "median_mag": round(float(np.median(mag)), 4),
        "std_mag": round(float(np.std(mag)), 5),
        "amplitude": round(float(np.ptp(mag)), 4),
    }
    if magerr is not None:
        meta["median_magerr"] = round(float(np.median(magerr)), 5)

    # Everything else from the catalogue is carried through untouched, so that
    # any column the user supplies is available downstream for colouring and
    # evaluation.
    for key, val in source_row.items():
        if key not in meta:
            meta[key] = val

    return meta, None
