"""
Light curve normalisation.

Neural networks train most stably when their inputs occupy a comparable range
centred near zero, so both axes of a light curve are rescaled before the model
sees them.

Time is always mapped to [0, 1], which makes the model learn from the relative
spacing of observations rather than from absolute calendar dates.

Magnitude has three modes, and the choice is a scientific one rather than a
technical detail, because it decides whether variability amplitude reaches the
model at all:

  per_sample_mad   every source is scaled to unit spread, so amplitude is
                   removed and only the shape of the variability remains.
                   Appropriate when the properties of interest are themselves
                   scale-invariant.
  global           a single scale, fitted once on the training set, is applied
                   to every source, so relative amplitudes are preserved: a
                   2-mag eclipsing binary keeps a signal about twenty times
                   larger than a 0.1-mag rotational variable. Appropriate when
                   amplitude is a discriminative property.
  log_amplitude    sign-preserving log compression, which keeps amplitude
                   information while pulling in extreme outliers.

Every mode subtracts the per-source median first, which removes apparent
brightness.

Author: Mate Madarasz
"""

from pathlib import Path

import numpy as np


def normalize_time(mjd):
    """Map timestamps onto [0, 1].

    Parameters
    ----------
    mjd : np.ndarray
        Timestamps in any continuous system.

    Returns
    -------
    t_norm : np.ndarray (float32)
    t_min, t_span : float
        The original offset and span, kept so the transform can be inverted.
    """
    t_min = float(mjd.min())
    t_span = float(mjd.max() - t_min)
    if t_span < 1e-6:
        t_span = 1.0
    return ((mjd - t_min) / t_span).astype(np.float32), t_min, t_span


def _robust_scale(mag):
    """Median absolute deviation, with fallbacks for degenerate light curves.

    A source with almost no scatter would otherwise divide by nearly zero and
    blow its own noise up to the scale of real variability.
    """
    med = float(np.median(mag))
    scale = float(np.median(np.abs(mag - med)))
    if scale < 1e-6:
        scale = float(np.std(mag))
    if scale < 1e-6:
        scale = 1.0
    return med, scale


def normalize_mag_mad(mag):
    """Zero median, unit MAD. Removes brightness and amplitude alike."""
    med, mad = _robust_scale(mag)
    return ((mag - med) / mad).astype(np.float32), {
        "mag_median": med, "mag_mad": mad,
    }


def normalize_mag_global(mag, global_scale):
    """Zero median, shared scale. Removes brightness but keeps amplitude.

    Parameters
    ----------
    mag : np.ndarray
    global_scale : float
        The shared factor from compute_global_scale(). It is fitted on data
        rather than chosen, so it belongs with the trained model: inference
        must reuse the same value the model was trained with.
    """
    med = float(np.median(mag))
    return ((mag - med) / global_scale).astype(np.float32), {
        "mag_median": med, "global_scale": global_scale,
    }


def normalize_mag_log(mag, log_scale=0.1):
    """Zero median, then sign-preserving log compression.

    sign(d) * log(1 + |d| / scale). With scale = 0.1, a 2-mag dip becomes
    about 3.0 and a 0.2-mag dip about 0.7, so large and small events stay
    distinguishable without the large ones dominating.
    """
    med = float(np.median(mag))
    delta = mag - med
    return (np.sign(delta) * np.log1p(np.abs(delta) / log_scale)).astype(np.float32), {
        "mag_median": med, "log_scale": log_scale,
    }


def normalize(mjd, mag, mode="per_sample_mad", **kwargs):
    """Normalise one light curve in time and magnitude.

    Parameters
    ----------
    mjd, mag : np.ndarray
    mode : str
        "per_sample_mad", "global" or "log_amplitude".
    **kwargs
        global_scale (required for "global"), log_scale (optional for
        "log_amplitude").

    Returns
    -------
    t_norm, mag_norm : np.ndarray (float32)
    params : dict
        Everything needed to invert the transform, for plotting or debugging.
    """
    t_norm, t_min, t_span = normalize_time(mjd)

    if mode == "per_sample_mad":
        mag_norm, mag_params = normalize_mag_mad(mag)
    elif mode == "global":
        if "global_scale" not in kwargs:
            raise ValueError(
                "mag_normalization 'global' needs a global_scale. It is fitted "
                "on the training split by compute_global_scale() and passed to "
                "the dataset with set_global_scale()."
            )
        mag_norm, mag_params = normalize_mag_global(mag, kwargs["global_scale"])
    elif mode == "log_amplitude":
        mag_norm, mag_params = normalize_mag_log(
            mag, kwargs.get("log_scale", 0.1),
        )
    else:
        raise ValueError(
            f"Unknown mag_normalization: '{mode}'. Use 'per_sample_mad', "
            f"'global' or 'log_amplitude'."
        )

    return t_norm, mag_norm, {"t_min": t_min, "t_span": t_span, **mag_params}


def compute_global_scale(data_dir, metadata_path, split="train", percentile=99,
                         progress=True):
    """Fit the shared amplitude scale used by mag_normalization "global".

    Pools the median-subtracted deviations of every training source and takes
    a high percentile of them. A percentile rather than the maximum, so that a
    handful of extreme outliers cannot set the scale for the whole dataset.

    Fitted on the training split alone, since using validation or test sources
    would leak information about data the model is meant not to have seen.

    Parameters
    ----------
    data_dir : str or Path
        Directory of .npz files.
    metadata_path : str or Path
        metadata.csv, needing npz_file and, to filter, split.
    split : str or None
        Which split to fit on. None uses every source.
    percentile : float
        Percentile of |mag - median| taken as the scale.
    progress : bool
        Show a progress bar, since this reads every training file.

    Returns
    -------
    float
    """
    import pandas as pd
    from tqdm import tqdm

    data_dir = Path(data_dir)
    meta = pd.read_csv(metadata_path)
    if split is not None and "split" in meta.columns:
        meta = meta[meta["split"] == split]

    if len(meta) == 0:
        raise ValueError(
            f"No sources in {metadata_path}"
            + (f" for split '{split}'." if split else ".")
        )

    files = meta["npz_file"].values
    if progress:
        files = tqdm(files, desc="  fitting global scale", unit="src",
                     leave=False)

    deviations = []
    for npz_file in files:
        mag = np.load(data_dir / npz_file)["mag"]
        deviations.append(np.abs(mag - np.median(mag)))

    all_dev = np.concatenate(deviations)
    global_scale = float(np.percentile(all_dev, percentile))
    if global_scale < 1e-6:
        global_scale = 1.0

    print(f"  Global scale (p{percentile:g} of |mag - median|, {split}): "
          f"{global_scale:.4f} mag, from {len(meta):,d} sources")
    return global_scale
