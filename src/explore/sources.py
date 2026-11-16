"""
What the explorer shows, computed.

Opens a training run or an inference output, and for each source it is asked
about produces the light curve, the two views training would draw from it,
and their periodograms. Everything that has a counterpart in the pipeline is
taken from it rather than reimplemented: the views come from the dataset's own
augmentation, and the binned periodogram is exactly the one the CNN receives.

Author: Mate Madarasz
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dataset import SplitHalfDataset
from src.data.periodogram import (
    HAS_NIFTY_LS,
    MIN_POINTS_PERIODOGRAM,
    compute_periodogram,
    detrend,
)
from src.utils.config import dataset_paths

# Phase-folded waveform overlay: the folded curve is medianed into bins, then
# smoothed with a Savitzky-Golay filter that wraps around at phase 1.
N_PHASE_BINS = 50
SAVGOL_WINDOW = 19
SAVGOL_POLYORD = 2


# =============================================================================
#  DIRECTORIES
# =============================================================================

def open_directory(path):
    """Everything the explorer needs from a training run or inference output.

    A training run holds config.json. An inference output holds inference.json,
    which names the dataset it embedded and the run whose model it used, and
    the periodogram settings then come from that run.

    Returns
    -------
    dict
        path, kind, cfg, latent (the latent space table), data_dir, meta_path.
    """
    path = Path(path).resolve()
    latent_path = path / "latent_space.csv"
    if not latent_path.exists():
        raise FileNotFoundError(
            f"{path} has no latent_space.csv. Point the explorer at a training "
            f"run or an inference output directory."
        )

    if (path / "config.json").exists():
        with open(path / "config.json") as f:
            cfg = json.load(f)
        data_dir, meta_path = dataset_paths(cfg)
        kind = "training run"

    elif (path / "inference.json").exists():
        with open(path / "inference.json") as f:
            info = json.load(f)
        run_config = Path(info["run"]) / "config.json"
        if not run_config.exists():
            raise FileNotFoundError(
                f"This inference output was made with the model in {info['run']}, "
                f"whose config.json is needed for the periodogram settings but "
                f"no longer exists there."
            )
        with open(run_config) as f:
            cfg = json.load(f)
        dataset = Path(info["dataset"])
        data_dir, meta_path = dataset / "data", dataset / "metadata.csv"
        kind = "inference"

    else:
        raise FileNotFoundError(
            f"{path} holds neither config.json nor inference.json, so it is "
            f"neither a training run nor an inference output."
        )

    return {
        "path": path,
        "kind": kind,
        "cfg": cfg,
        "latent": pd.read_csv(latent_path),
        "data_dir": Path(data_dir),
        "meta_path": Path(meta_path),
    }


# =============================================================================
#  PER-SOURCE COMPUTATION
# =============================================================================

def _reduce_for_display(periods, power, n_points):
    """Keep the highest point of each consecutive chunk."""
    if len(power) <= n_points:
        return periods, power
    chunks = np.array_split(np.arange(len(power)), n_points)
    keep = np.array([chunk[np.argmax(power[chunk])] for chunk in chunks])
    return periods[keep], power[keep]


def waveform(mjd, mag, period):
    """A smoothed mean waveform for the phase-folded light curve.

    Returns phase and magnitude over two cycles, or (None, None) when the
    period is unusable or the fold too sparse to smooth.
    """
    from scipy.signal import savgol_filter

    if period is None or period <= 0 or len(mjd) < MIN_POINTS_PERIODOGRAM:
        return None, None
    if period > (mjd[-1] - mjd[0]) * 0.5:
        return None, None

    phase = ((mjd - mjd[0]) / period) % 1.0
    edges = np.linspace(0, 1, N_PHASE_BINS + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    binned = np.full(N_PHASE_BINS, np.nan)
    for i in range(N_PHASE_BINS):
        inside = (phase >= edges[i]) & (phase < edges[i + 1])
        if inside.any():
            binned[i] = np.median(mag[inside])

    valid = np.isfinite(binned)
    if valid.sum() < 5:
        return None, None
    if not valid.all():
        # Fill empty bins by periodic interpolation, so the filter can wrap.
        x = np.concatenate([centres[valid] - 1, centres[valid], centres[valid] + 1])
        y = np.tile(binned[valid], 3)
        binned[~valid] = np.interp(centres[~valid], x, y)

    window = min(SAVGOL_WINDOW, N_PHASE_BINS)
    if window % 2 == 0:               # the filter needs an odd window
        window -= 1
    if window <= SAVGOL_POLYORD:
        return None, None
    smooth = savgol_filter(binned, window, SAVGOL_POLYORD, mode="wrap")
    return np.concatenate([centres, centres + 1]), np.concatenate([smooth, smooth])


class SourceViewer:
    """Loads sources and computes their views and periodograms on request.

    Parameters
    ----------
    cfg : dict
        The training config of the model, as saved in its config.json.
    data_dir, meta_path : Path
        The preprocessed light curves and their metadata.
    """

    def __init__(self, cfg, data_dir, meta_path):
        self.cfg = cfg
        self.data_dir = Path(data_dir)
        self.pg_enabled = cfg["model"]["pg_encoder"]["enabled"]
        self.pg = cfg["periodogram"]

        # The explorer is for looking, so a missing nifty-ls should not stop
        # it: the slower astropy method gives the same periodogram.
        self.method = self.pg["method"]
        self.method_note = None
        if self.method == "fastnifty" and not HAS_NIFTY_LS:
            self.method = "fast"
            self.method_note = ("nifty-ls is not installed, so periodograms "
                                "are computed with astropy's 'fast' method")

        # Built only for its augmentation, so that the views shown are exactly
        # the ones training draws, whatever the config says.
        self.available = self.data_dir.exists() and Path(meta_path).exists()
        self.dataset = (SplitHalfDataset(self.data_dir, meta_path, cfg)
                        if self.available else None)

    def load(self, npz_file):
        """Raw time, magnitude and uncertainty arrays of one source."""
        data = np.load(self.data_dir / npz_file)
        magerr = data["magerr"].astype(float) if "magerr" in data.files else None
        return data["mjd"].astype(float), data["mag"].astype(float), magerr

    def views(self, n):
        """Index sets of a fresh pair of training views."""
        idx_a, idx_b = self.dataset.sample_views(n)
        return np.asarray(idx_a), np.asarray(idx_b)

    def periodograms(self, mjd, mag, magerr):
        """The dense GLS, the binned model input, and the peak period.

        The dense curve is reduced which keeps every peak but drops the points
        between them.

        Both are raw GLS power, before the median normalisation the CNN input
        also receives, so the two share one scale and peaks compare directly.
        The peak comes from the dense grid.

        Returns None when the periodogram branch is disabled or the light
        curve cannot be searched, following the same rules as the pipeline.
        """
        from astropy.timeseries import LombScargle

        pg = self.pg
        if not self.pg_enabled or len(mjd) < MIN_POINTS_PERIODOGRAM:
            return None
        max_p = min((mjd[-1] - mjd[0]) * 0.5, pg["p_max"])
        if max_p < pg["p_min"] * 2:
            return None

        binned, bin_periods = compute_periodogram(
            mjd, mag, magerr, p_min=pg["p_min"], p_max=pg["p_max"],
            n_bins=pg["n_bins"], n_dense=pg["n_dense"],
            detrend_cfg=pg["detrend"], method=self.method,
        )

        # The dense grid, built exactly as compute_periodogram builds it.
        det = pg["detrend"]
        mag_used = (detrend(mjd, mag, method=det["method"],
                            window_days=det["window_days"],
                            polynomial_order=det["polynomial_order"])
                    if det["enabled"] else mag)
        freq = np.linspace(1.0 / max_p, 1.0 / pg["p_min"], pg["n_dense"])
        with np.errstate(divide="ignore", invalid="ignore"), \
                warnings.catch_warnings():
            # A light curve with no variance gives 0/0 at every frequency.
            warnings.simplefilter("ignore", RuntimeWarning)
            power = LombScargle(mjd, mag_used, magerr).power(freq, method=self.method)
        power = np.nan_to_num(power, nan=0.0, posinf=0.0, neginf=0.0)

        n_display = int(np.ceil((freq[-1] - freq[0]) * (mjd[-1] - mjd[0])))
        dense_periods, dense_power = _reduce_for_display(1.0 / freq, power,
                                                         n_display)
        return {
            "dense_period": dense_periods,
            "dense_power": dense_power,
            "binned_period": bin_periods,
            "binned_power": binned,
            "best_period": float(1.0 / freq[np.argmax(power)]),
        }


def to_store(obj):
    """Convert arrays for a dcc.Store, which holds only JSON."""
    if isinstance(obj, dict):
        return {k: to_store(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj
