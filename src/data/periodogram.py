"""
Periodogram computation.

Turns an irregularly sampled light curve into the fixed-length frequency-domain
input the periodogram branch expects.

Two steps, and both matter:

A generalised Lomb-Scargle periodogram is evaluated on a dense linear-frequency
grid. Every peak has a width of roughly 1/T_baseline in frequency, so the grid
spacing has to be finer than that. Reaching short periods means covering a wide
frequency range, which is why the grid needs so many points.

That dense periodogram is then compressed into log-spaced period bins by taking
the maximum within each bin. Max-pooling rather than averaging keeps a peak at
the height of its highest sample instead of diluting it across the bin.

The result keeps the whole power spectrum, including harmonics, secondary
periods and the overall shape, rather than reducing the light curve to a single
peak period. For an aperiodic source, a flat noise-dominated spectrum is itself
an informative input.

Author: Mate Madarasz
"""

import os

# nifty-ls and the DataLoader would otherwise both try to use every core.
# Parallelism belongs to the DataLoader here, so each worker stays
# single-threaded.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

# Importing nifty-ls is what registers the "fastnifty" backend with astropy.
# It happens at module scope so that any process importing this module has the
# backend available, including DataLoader workers started with "spawn", which
# do not inherit the parent's imports.
try:
    import nifty_ls  # noqa: F401

    HAS_NIFTY_LS = True
except ImportError:
    HAS_NIFTY_LS = False

# Below this many observations no periodogram is computed and a flat array is
# returned instead, which becomes a constant -1 after median normalisation.
# The threshold is a pragmatic floor, not a hard limit of the method.
MIN_POINTS_PERIODOGRAM = 15

PERIODOGRAM_METHODS = ("fastnifty", "fast")


# =============================================================================
#  DETRENDING
# =============================================================================

def detrend_running_median(mjd, mag, window_days=180):
    """Subtract a running median trend, preserving the magnitude scale.

    Each point is compared with the median of everything within a time window
    centred on it. Non-parametric and robust to outliers, so it removes slow
    drifts without being pulled around by individual bursts or dips.

    The window must be much shorter than the baseline and much longer than the
    variability of interest, and it needs enough points inside it to form a
    median. On sparsely sampled data a window may hold only a handful of
    observations, in which case this removes real signal rather than a trend.

    Parameters
    ----------
    mjd : np.ndarray
        Timestamps, sorted.
    mag : np.ndarray
        Magnitudes.
    window_days : float
        Full window width in days.

    Returns
    -------
    np.ndarray
        Detrended magnitudes, same length as the input.
    """
    trend = np.zeros_like(mag)
    half_w = window_days / 2.0
    global_med = np.median(mag)
    for i in range(len(mjd)):
        mask = np.abs(mjd - mjd[i]) < half_w
        trend[i] = np.median(mag[mask]) if mask.sum() >= 5 else global_med
    return mag - trend + global_med


def detrend_polynomial(mjd, mag, order=2):
    """Subtract a low-order polynomial fit, preserving the magnitude scale.

    Cheaper than the running median and appropriate when the trend really is
    smooth over the whole baseline. A high order will start absorbing the
    variability itself.

    Parameters
    ----------
    mjd : np.ndarray
        Timestamps.
    mag : np.ndarray
        Magnitudes.
    order : int
        Polynomial order: 1 linear, 2 quadratic, 3 cubic.

    Returns
    -------
    np.ndarray
        Detrended magnitudes.
    """
    if len(mjd) < order + 1:
        return mag.copy()
    # Centring the time axis keeps the fit numerically stable, since raw MJD
    # values are large and their powers overflow the conditioning of polyfit.
    t_center = mjd - np.mean(mjd)
    coeffs = np.polyfit(t_center, mag, order)
    trend = np.polyval(coeffs, t_center)
    return mag - trend + np.median(mag)


def detrend(mjd, mag, method="running_median", **kwargs):
    """Detrend a light curve before computing its periodogram.

    Parameters
    ----------
    mjd, mag : np.ndarray
        Timestamps and magnitudes.
    method : str
        "running_median" or "polynomial".
    **kwargs
        window_days for running_median, polynomial_order for polynomial.

    Returns
    -------
    np.ndarray
        Detrended magnitudes.
    """
    if method == "running_median":
        return detrend_running_median(
            mjd, mag, window_days=kwargs.get("window_days", 180),
        )
    if method == "polynomial":
        return detrend_polynomial(
            mjd, mag, order=kwargs.get("polynomial_order", 2),
        )
    raise ValueError(
        f"Unknown detrend method: '{method}'. "
        f"Use 'running_median' or 'polynomial'."
    )


# =============================================================================
#  PERIODOGRAM
# =============================================================================

def compute_periodogram(mjd, mag, magerr=None, p_min=0.5, p_max=1500.0,
                        n_bins=1000, n_dense=10000,
                        detrend_cfg=None, method="fastnifty"):
    """GLS periodogram, densely sampled then max-pooled into log-spaced bins.

    Computed on raw magnitudes rather than normalised ones, because the GLS
    formalism works in physical units and can use the uncertainties for
    inverse-variance weighting.

    The search is capped at half the observing baseline, so that every period
    searched completes at least two cycles within the data. The output bins
    still span p_min to p_max, so bins above the cap stay empty, and setting
    p_max far above half the baseline wastes part of the CNN input.

    At long periods the log-spaced bins also become narrower than the spacing
    of the dense grid, so some of them receive no sample and stay empty. These
    gaps are bins that no grid point falls into, not values that were
    discarded, and peaks are sampled equally densely at every period, since
    both the grid spacing and the peak width are constant in frequency.

    Parameters
    ----------
    mjd, mag : np.ndarray
        Timestamps and magnitudes, raw and sorted.
    magerr : np.ndarray or None
        Uncertainties for inverse-variance weighting. Uniform weights if None.
    p_min, p_max : float
        Period search range in days.
    n_bins : int
        Output bins, the length of the vector the CNN receives.
    n_dense : int
        Points in the dense linear-frequency grid. A peak of width
        1/T_baseline is sampled by about n_dense * p_min / T_baseline points,
        the same number at every period. The published ZTF model uses about
        three.
    detrend_cfg : dict or None
        Detrending settings, applied only when enabled is true.
    method : str
        "fastnifty" is NUFFT-accelerated and much faster than astropy's own
        implementation, which matters because this runs twice per source per
        epoch during training. "fast" is astropy's own implementation and
        needs no extra package, but slow.

    Returns
    -------
    power : np.ndarray (float32, n_bins)
        Max-pooled power per log-spaced period bin, zero in bins that receive
        no sample. All zeros when there are fewer than MIN_POINTS_PERIODOGRAM
        observations, or when half the baseline is shorter than twice p_min.
    periods : np.ndarray (float64, n_bins)
        The log-spaced period grid, identical for every source.
    """
    from astropy.timeseries import LombScargle

    if method not in PERIODOGRAM_METHODS:
        raise ValueError(
            f"Unknown periodogram method: '{method}'. "
            f"Use one of {list(PERIODOGRAM_METHODS)}."
        )
    if method == "fastnifty" and not HAS_NIFTY_LS:
        raise ImportError(
            "periodogram.method is 'fastnifty' but nifty-ls is not installed. "
            "Install it with `pip install nifty-ls`, or set method to 'fast' "
            "to use astropy's implementation instead."
        )

    periods = np.logspace(np.log10(p_min), np.log10(p_max), n_bins)
    power = np.zeros(n_bins, dtype=np.float32)

    if len(mjd) < MIN_POINTS_PERIODOGRAM:
        return power, periods

    if detrend_cfg and detrend_cfg.get("enabled", False):
        mag_used = detrend(
            mjd, mag,
            method=detrend_cfg.get("method", "running_median"),
            window_days=detrend_cfg.get("window_days", 180),
            polynomial_order=detrend_cfg.get("polynomial_order", 2),
        )
    else:
        mag_used = mag

    duration = mjd[-1] - mjd[0]
    max_p = min(duration * 0.5, p_max)
    if max_p < p_min * 2:
        return power, periods

    freq_dense = np.linspace(1.0 / max_p, 1.0 / p_min, n_dense)
    power_dense = LombScargle(mjd, mag_used, magerr).power(freq_dense, method=method)
    power_dense = np.nan_to_num(power_dense, nan=0.0, posinf=0.0, neginf=0.0)

    # Max-pool the dense grid into the log-spaced output bins. Bin edges sit
    # midway between neighbouring bin centres in log-period space. When the
    # search reaches p_max, its longest-period sample lies exactly on the
    # upper edge and is excluded, one sample out of n_dense.
    log_periods_dense = np.log10(1.0 / freq_dense)
    log_centres = np.log10(periods)
    log_edges = 0.5 * (log_centres[:-1] + log_centres[1:])
    bin_edges = np.concatenate([[np.log10(p_min)], log_edges, [np.log10(p_max)]])

    bin_indices = np.digitize(log_periods_dense, bin_edges) - 1
    valid = (bin_indices >= 0) & (bin_indices < n_bins)
    np.maximum.at(power, bin_indices[valid], power_dense[valid].astype(np.float32))

    return power, periods


def normalize_periodogram(power, mode="median"):
    """Rescale a periodogram so that the data from different sources compare.

    In "median" mode the median power is subtracted and divided out, putting
    the noise floor near zero and leaving peaks as positive spikes. Sources
    with different baselines and cadences then produce directly comparable
    inputs, and the CNN sees the peaks rather than a common pedestal.

    Parameters
    ----------
    power : np.ndarray
        Raw GLS power.
    mode : str
        "median" or "none".

    Returns
    -------
    np.ndarray (float32)
    """
    if mode == "none":
        return power.astype(np.float32)
    if mode == "median":
        med = max(float(np.median(power)), 1e-8)
        return ((power - med) / med).astype(np.float32)
    raise ValueError(
        f"Unknown periodogram normalization: '{mode}'. Use 'median' or 'none'."
    )
